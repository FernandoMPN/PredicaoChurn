"""
Treina os modelos do model-config.yaml, avalia no conjunto de teste, calcula
o CPI e salva tudo em models/<run_name>/current/ (a execução exibida no app).
O app chama train() com hiperparâmetros escolhidos pelo usuário.

Rodar a partir da raiz do projeto:

    python -m models.train
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate

from data.load import DEFAULT_APP_CONFIG_PATH, load_and_validate, load_app_config, load_data_config, resolve_path
from data.preprocess import build_column_transformer, preprocess, split_features_target

from .common import save_run, split_dataset
from .cpi import cpi_decisions, cpi_table
from .evaluate import classification_metrics
from .providers import SklearnProvider
from .registry import values_only, write_metadata

logger = logging.getLogger(__name__)


def load_model_config(app_config: dict) -> dict:
    with open(resolve_path(app_config["paths"]["model_config"])) as f:
        return yaml.safe_load(f)


# Métricas da validação cruzada no treino (o artigo reporta acurácia com CV).
CV_SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def cv_splitter(model_config: dict, seed: int) -> StratifiedKFold:
    folds = model_config.get("tuning", {}).get("cv_folds", 5)
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)


def prepare_data(app_config_path: str, model_config: dict | None = None) -> dict:
    """Configs, dados pré-processados e a divisão treino/teste. Com a mesma
    fração e semente, o teste é o mesmo entre execuções."""
    app_config = load_app_config(app_config_path)
    data_config = load_data_config(resolve_path(app_config["paths"]["data_config"]))
    model_config = model_config or load_model_config(app_config)
    seed = app_config.get("random_seed")
    df = preprocess(load_and_validate(app_config_path), data_config)
    X, y, ids = split_features_target(df, data_config)
    train_idx, _, test_idx = split_dataset(df, y, model_config, seed)
    return {
        "app_config": app_config, "data_config": data_config, "model_config": model_config, "seed": seed,
        "X": X, "y": y, "ids": ids, "train_idx": train_idx, "test_idx": test_idx,
    }


def train(
    app_config_path: str = DEFAULT_APP_CONFIG_PATH,
    model_config: dict | None = None,
    name: str = "Configuração do arquivo",
    description: str = "Hiperparâmetros de configs/model-config.yaml.",
    metadata_extra: dict | None = None,
    progress=None,
):
    """Treina e salva em current/. model_config substitui o arquivo, se informado.
    Calcula também a validação cruzada no treino; o teste é usado uma única vez.
    progress(fração, texto), se informado, recebe o andamento (usado pelo app)."""
    progress = progress or (lambda fraction, text: None)
    run_title = name  # `name` é reaproveitado no laço dos modelos
    d = prepare_data(app_config_path, model_config)
    app_config, data_config, model_config, seed = d["app_config"], d["data_config"], d["model_config"], d["seed"]
    X, y, ids, train_idx, test_idx = d["X"], d["y"], d["ids"], d["train_idx"], d["test_idx"]
    X_train, y_train = X.loc[train_idx], y.loc[train_idx]
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    column_transformer = build_column_transformer(data_config)
    providers: dict[str, SklearnProvider] = {}
    metrics: dict = {"models": {}, "cpi": {}, "cv": {}}
    importances = []

    n_steps = len(model_config["models"]) + 1
    for step, (name, spec) in enumerate(model_config["models"].items()):
        progress(step / n_steps, f"Validação cruzada e treino: {spec.get('label', name)} ({step + 1} de {n_steps - 1})")
        provider = SklearnProvider(
            name=name,
            label=spec.get("label", name),
            estimator_path=spec["estimator"],
            column_transformer=column_transformer,
            scale=spec.get("scale", False),
            params=spec.get("params"),
            random_seed=seed,
        )
        provider.set_threshold(model_config.get("threshold", 0.5))
        cv = cross_validate(clone(provider.pipeline), X_train, y_train, cv=cv_splitter(model_config, seed),
                            scoring=CV_SCORING, n_jobs=-1)
        metrics["cv"][name] = {
            k: {"mean": float(cv[f"test_{k}"].mean()), "std": float(cv[f"test_{k}"].std())} for k in CV_SCORING
        }
        provider.fit(X_train, y_train)
        providers[name] = provider

        proba = provider.predict_proba(X_test)
        m = classification_metrics(y_test, provider.predict(X_test), proba)
        metrics["models"][name] = {"label": provider.label, **m}
        logger.info("%s: F1=%.3f ROC AUC=%.3f", provider.label, m["f1"], m["roc_auc"])

        imp = provider.feature_importance()
        if imp is not None:
            importances.append(imp.assign(modelo=name))

    progress((n_steps - 1) / n_steps, "Avaliando no teste, calculando o CPI e salvando")
    # CPI no conjunto de teste
    table = cpi_table(providers, X_test)
    majority = model_config.get("cpi", {}).get("majority", 0.5)
    decisions = cpi_decisions(table["cpi"], majority)
    metrics["cpi"] = {
        "majority": classification_metrics(y_test, decisions["majority"], table["cpi"]),
        "unanimity": classification_metrics(y_test, decisions["unanimity"]),
        "proba_mean": classification_metrics(
            y_test, (table["cpi_proba"] >= model_config.get("threshold", 0.5)).astype(int), table["cpi_proba"]
        ),
    }
    metrics["split"] = {
        "strategy": model_config.get("split_strategy", "random"), "ratios": model_config["train_test_split"],
        "seed": seed, "train": len(train_idx), "test": len(test_idx),
        "train_positive_rate": float(y_train.mean()), "test_positive_rate": float(y_test.mean()),
    }
    for key, m in metrics["cpi"].items():
        logger.info("CPI %s: precision=%.3f recall=%.3f F1=%.3f", key, m["precision"], m["recall"], m["f1"])

    run_dir = save_run(model_config["run_name"], providers, metrics, values_only(model_config), app_config)

    # Predições do teste e importâncias, para o app
    test_out = pd.concat([ids.loc[test_idx], X_test, y_test, table], axis=1)
    test_out.to_csv(run_dir / "test_predictions.csv", index=False)
    if importances:
        pd.concat(importances).to_csv(run_dir / "feature_importances.csv", index=False)
    write_metadata(run_dir, run_title, description, has_results=True, **(metadata_extra or {}))
    progress(1.0, "Concluído")
    logger.info("Run saved to '%s'.", run_dir)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina os modelos e calcula o CPI.")
    parser.add_argument("--app-config", default=DEFAULT_APP_CONFIG_PATH, help="Caminho do app-config.yaml.")
    args = parser.parse_args()
    train(args.app_config)
