"""Peças genéricas dos modelos: interface ModelProvider, divisão dos dados,
montagem do Pipeline e salvar/carregar execuções."""

from __future__ import annotations

import json
import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import yaml
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.load import resolve_path

logger = logging.getLogger(__name__)

ModelConfig = dict[str, Any]
AppConfig = dict[str, Any]

DEFAULT_MANIFEST_FILENAME = "manifest.json"
CONFIG_FILENAME = "model-config.yaml"


class ModelProvider(ABC):
    """Interface comum dos modelos. predict_proba devolve a probabilidade
    da classe positiva como vetor 1-D (não a matriz [n, 2] do sklearn)."""

    def __init__(self) -> None:
        self.threshold: float = 0.5

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None) -> "ModelProvider":
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        ...

    def set_threshold(self, threshold: float) -> None:
        self.threshold = threshold

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


def split_dataset(
    df: pd.DataFrame,
    y: pd.Series,
    model_config: ModelConfig,
    random_seed: int,
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Divide a saída de preprocess() em treino/validação/teste e devolve
    os índices (aplicar depois em X/y/ids com .loc).

    random: estratificada pelo alvo, mantendo a taxa de churn em cada parte
    (validation: 0 dispensa o conjunto de validação).
    time_based: ordena por time_based.cutoff_column e corta em sequência
    (exige coluna de data; o Telco não tem, então use random)."""
    ratios = model_config["train_test_split"]
    strategy = model_config.get("split_strategy", "random")

    cutoff_column = model_config.get("time_based", {}).get("cutoff_column")
    if cutoff_column and cutoff_column not in df.columns:
        raise ValueError(
            f"split_dataset(): "
            f"'{cutoff_column}' (model_config['time_based']['cutoff_column']) is missing from "
            f"the given dataframe's columns ({list(df.columns)[:5]}...)."
        )
    if len(df) != len(y):
        raise ValueError(
            f"split_dataset(): df has {len(df)} rows but y has {len(y)} rows; they must be "
            f"row-aligned (both derived from the same preprocess() output)."
        )

    if strategy == "random":
        train_val_denominator = ratios["train"] + ratios["validation"]
        if train_val_denominator == 0:
            raise ValueError(
                f"train_test_split: train ({ratios['train']}) + validation ({ratios['validation']}) "
                f"must be > 0 to compute the validation split's relative size."
            )

        train_val_idx, test_idx = train_test_split(
            df.index,
            test_size=ratios["test"],
            stratify=y.loc[df.index],
            random_state=random_seed,
        )
        if ratios["validation"] > 0:
            val_relative_size = ratios["validation"] / train_val_denominator
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=val_relative_size,
                stratify=y.loc[train_val_idx],
                random_state=random_seed,
            )
        else:  # sem validação: tudo que não é teste vai para treino
            train_idx, val_idx = train_val_idx, []
    elif strategy == "time_based":
        cutoff_column = model_config["time_based"]["cutoff_column"]
        ordered = df.sort_values(cutoff_column).index
        n = len(ordered)
        n_train = int(round(n * ratios["train"]))
        n_val = int(round(n * ratios["validation"]))
        train_idx = ordered[:n_train]
        val_idx = ordered[n_train : n_train + n_val]
        test_idx = ordered[n_train + n_val :]
    else:
        raise ValueError(f"Unknown split_strategy '{strategy}' (expected 'random' or 'time_based').")

    train_idx, val_idx, test_idx = pd.Index(train_idx), pd.Index(val_idx), pd.Index(test_idx)
    logger.info(
        "Split dataset (%s): train=%d, val=%d, test=%d.", strategy, len(train_idx), len(val_idx), len(test_idx)
    )
    return train_idx, val_idx, test_idx


def prefix_param_grid(param_grid: dict | list[dict], step_name: str = "classifier") -> dict | list[dict]:
    """Prefixa os hiperparâmetros com "{step_name}__" para a busca em grade
    no Pipeline (usado em tune.py)."""
    def _prefix(d: dict) -> dict:
        return {f"{step_name}__{key}": values for key, values in d.items()}

    return [_prefix(d) for d in param_grid] if isinstance(param_grid, list) else _prefix(param_grid)


def count_param_combinations(param_grid: dict | list[dict]) -> int:
    """Número de combinações de um param_grid (dict ou lista de dicts)."""
    def _count(d: dict) -> int:
        n = 1
        for values in d.values():
            n *= len(values)
        return n

    return sum(_count(d) for d in param_grid) if isinstance(param_grid, list) else _count(param_grid)


def build_pipeline(column_transformer: ColumnTransformer, classifier: BaseEstimator, needs_scaling: bool) -> Pipeline:
    """Monta encoder + StandardScaler (opcional) + classificador num único
    Pipeline, ajustado só no treino (sem vazamento). Clona o encoder para
    cada modelo e força saída densa, exigida pelo StandardScaler."""
    encoder = clone(column_transformer)
    encoder.set_params(sparse_threshold=0)

    steps: list[tuple[str, BaseEstimator]] = [("encode", encoder)]
    if needs_scaling:
        steps.append(("scale", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def resolve_run_dir(run_name: str, app_config: AppConfig, version: str = "latest") -> Path:
    """Pasta de uma execução salva: "latest" -> models/{run_name}/current/;
    outro valor (timestamp ou nome completo) -> models/{run_name}/olders/."""
    registry = app_config["model_registry"]
    models_dir = Path(resolve_path(app_config["paths"]["models_dir"]))
    run_dir_root = models_dir / run_name

    if version == "latest":
        return run_dir_root / registry["current_dir_name"]

    folder_name = version if version.startswith(f"{run_name}_") else f"{run_name}_{version}"
    return run_dir_root / registry["archive_dir_name"] / folder_name


@dataclass
class RunManifest:
    run_name: str
    timestamp: str
    config_file: str
    metrics: dict[str, Any]
    thresholds: dict[str, float]
    artifacts: dict[str, str]


def save_run(
    run_name: str,
    providers: dict[str, ModelProvider],
    metrics: dict[str, Any],
    config_used: ModelConfig,
    app_config: AppConfig,
) -> Path:
    """Salva todos os modelos de uma execução juntos (o CPI precisa de todos)
    em models/{run_name}/current/, com um manifest.json. Substitui a execução
    corrente; cópias salvas em olders/ são feitas por models/registry.py."""
    registry = app_config["model_registry"]
    models_dir = Path(resolve_path(app_config["paths"]["models_dir"]))
    current_dir = models_dir / run_name / registry["current_dir_name"]
    manifest_filename = registry.get("manifest_filename", DEFAULT_MANIFEST_FILENAME)

    if current_dir.exists():
        shutil.rmtree(current_dir)
    current_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    artifacts: dict[str, str] = {}
    thresholds: dict[str, float] = {}
    for name, provider in providers.items():
        artifact_path = current_dir / f"{name}.joblib"
        joblib.dump(provider, artifact_path)
        artifacts[name] = artifact_path.name
        thresholds[name] = provider.threshold

    manifest = RunManifest(
        run_name=run_name,
        timestamp=timestamp,
        config_file=CONFIG_FILENAME,
        metrics=metrics,
        thresholds=thresholds,
        artifacts=artifacts,
    )
    # A config fica só no model-config.yaml da pasta; o manifest aponta para ele.
    with open(current_dir / CONFIG_FILENAME, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_used, f, allow_unicode=True, sort_keys=False)
    with open(current_dir / manifest_filename, "w") as f:
        json.dump(manifest.__dict__, f, indent=2, default=str)

    logger.info("Saved run '%s' to '%s'.", run_name, current_dir)
    return current_dir


def load_run(run_dir: str | Path, manifest_filename: str = DEFAULT_MANIFEST_FILENAME) -> tuple[dict[str, ModelProvider], dict[str, Any]]:
    """Carrega os modelos e o manifest salvos por save_run em run_dir."""
    run_dir = Path(run_dir)
    with open(run_dir / manifest_filename) as f:
        manifest = json.load(f)

    providers = {name: joblib.load(run_dir / filename) for name, filename in manifest["artifacts"].items()}
    return providers, manifest


def resolve_id_row(ids: pd.Series, row_id: str) -> pd.Series:
    """Máscara da linha com o id informado (ex.: um customerID). Gera erro
    se nenhuma ou mais de uma linha corresponder."""
    mask = ids == row_id
    match_count = int(mask.sum())

    if match_count == 0:
        raise ValueError(f"row_id '{row_id}' not found in the dataset.")
    if match_count > 1:
        raise ValueError(
            f"row_id '{row_id}' matches {match_count} rows, not 1; expected unique identifiers."
        )

    return mask
