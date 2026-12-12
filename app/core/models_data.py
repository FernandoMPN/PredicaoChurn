"""Acesso aos configs, aos dados e aos modelos treinados (models/train.py)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from core.paths import PROJECT_ROOT

# Os pacotes data/ e models/ ficam na raiz do projeto.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.load import DEFAULT_APP_CONFIG_PATH, load_and_validate, load_app_config, load_data_config, resolve_path  # noqa: E402
from data.preprocess import preprocess, split_features_target  # noqa: E402
from models.common import load_run, resolve_run_dir  # noqa: E402
from models.cpi import cpi_table  # noqa: E402
from models.registry import read_config, read_metadata  # noqa: E402

TRAIN_COMMAND = "python -m models.train"


@dataclass
class Configs:
    app: dict
    data: dict
    model: dict


@dataclass
class Run:
    providers: dict
    manifest: dict
    test: pd.DataFrame
    importances: pd.DataFrame | None
    run_dir: Path

    @property
    def config(self) -> dict:
        """model-config usado no treino desta execução."""
        return read_config(self.run_dir)

    @property
    def metadata(self) -> dict:
        """Nome, descrição e data da execução (metadata.json)."""
        return read_metadata(self.run_dir)

    @property
    def labels(self) -> dict[str, str]:
        return {n: m["label"] for n, m in self.manifest["metrics"]["models"].items()}


def load_configs() -> Configs:
    app = load_app_config(DEFAULT_APP_CONFIG_PATH)
    data = load_data_config(resolve_path(app["paths"]["data_config"]))
    with open(resolve_path(app["paths"]["model_config"])) as f:
        model = yaml.safe_load(f)
    return Configs(app, data, model)


def run_dir(configs: Configs) -> Path:
    return resolve_run_dir(configs.model["run_name"], configs.app)


def load_saved_run(configs: Configs) -> Run | None:
    path = run_dir(configs)
    if not (path / "manifest.json").exists():
        return None
    providers, manifest = load_run(path)
    imp_path = path / "feature_importances.csv"
    return Run(
        providers=providers,
        manifest=manifest,
        test=pd.read_csv(path / "test_predictions.csv"),
        importances=pd.read_csv(imp_path) if imp_path.exists() else None,
        run_dir=path,
    )


def load_raw_base_table(configs: Configs) -> pd.DataFrame:
    tables = load_and_validate(DEFAULT_APP_CONFIG_PATH)
    return tables[configs.data["base_table"]]


def score_rows(raw_rows: pd.DataFrame, configs: Configs, run: Run) -> pd.DataFrame:
    """Aplica o mesmo pré-processamento do treino em linhas brutas e devolve
    probabilidade, voto de cada modelo e o CPI."""
    target = configs.data["target"]
    rows = raw_rows.copy()
    if target["column"] not in rows:
        rows[target["column"]] = target["negative_values"][0]  # alvo fictício, só para o pré-processamento
    processed = preprocess({configs.data["base_table"]: rows}, configs.data)
    X, _, _ = split_features_target(processed, configs.data)
    return cpi_table(run.providers, X)
