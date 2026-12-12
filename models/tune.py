"""
Ajuste de hiperparâmetros seguindo o procedimento do artigo de referência:
mesma divisão 80/20, busca em grade com validação cruzada estratificada só
no treino (critério em tuning.scoring) e o teste usado uma única vez.

Gera duas execuções salvas em models/<run_name>/olders/, para comparação:
"Padrão (baseline)" e "Ajustado (grid search CV)". No fim, current/ fica com
a execução ajustada.

Rodar a partir da raiz do projeto:

    python -m models.tune
"""

from __future__ import annotations

import argparse
import copy
import logging
import time

from sklearn.model_selection import GridSearchCV

from data.load import DEFAULT_APP_CONFIG_PATH
from data.preprocess import build_column_transformer

from .common import count_param_combinations, prefix_param_grid
from .providers import SklearnProvider
from .registry import save_current
from .train import CV_SCORING, cv_splitter, prepare_data, train

logger = logging.getLogger(__name__)

BASELINE_NAME = "Padrão (baseline)"
TUNED_NAME = "Ajustado (grid search CV)"


def no_progress(fraction: float, text: str) -> None:
    pass


def grid_search(app_config_path: str = DEFAULT_APP_CONFIG_PATH, progress=no_progress) -> tuple[dict, dict]:
    """Busca em grade por modelo só no treino. Devolve o model-config com os
    melhores parâmetros e um resumo da busca por modelo."""
    d = prepare_data(app_config_path)
    model_config, seed = d["model_config"], d["seed"]
    X_train, y_train = d["X"].loc[d["train_idx"]], d["y"].loc[d["train_idx"]]
    scoring = model_config.get("tuning", {}).get("scoring", "accuracy")
    column_transformer = build_column_transformer(d["data_config"])

    tuned = copy.deepcopy(model_config)
    summary = {}
    n_models = len(model_config["models"])
    for i, (name, spec) in enumerate(model_config["models"].items()):
        grid = spec.get("grid") or {}
        progress(i / n_models, f"Busca em grade: {spec.get('label', name)} "
                               f"({count_param_combinations(grid) if grid else 0} combinações, {i + 1} de {n_models})")
        if not grid:
            continue
        provider = SklearnProvider(
            name=name, label=spec.get("label", name), estimator_path=spec["estimator"],
            column_transformer=column_transformer, scale=spec.get("scale", False),
            params=spec.get("params"), random_seed=seed,
        )
        start = time.perf_counter()
        search = GridSearchCV(
            provider.pipeline, prefix_param_grid(grid), scoring=CV_SCORING, refit=scoring,
            cv=cv_splitter(model_config, seed), n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best = {k.split("__", 1)[1]: v for k, v in search.best_params_.items()}
        tuned["models"][name]["params"] = {**(spec.get("params") or {}), **best}
        summary[name] = {
            "best_params": best,
            "best_cv_score": float(search.best_score_),
            "scoring": scoring,
            "combinations": count_param_combinations(grid),
            "grid": grid,
            "seconds": round(time.perf_counter() - start, 1),
        }
        logger.info("%s: %s=%.4f com %s (%d combinações)", spec.get("label", name), scoring,
                    search.best_score_, best, summary[name]["combinations"])
    return tuned, summary


def scaled(progress, start: float, width: float):
    """Repassa o andamento de uma etapa para a faixa [start, start + width]."""
    return lambda fraction, text: progress(start + fraction * width, text)


def main(app_config_path: str = DEFAULT_APP_CONFIG_PATH, progress=no_progress) -> None:
    """Busca em grade, treino padrão e treino ajustado, nesta ordem, para que
    a execução atual termine com os parâmetros ajustados. Pesos aproximados
    do tempo de cada etapa: busca 70%, cada treino 15%."""
    d = prepare_data(app_config_path)
    run_name, app_config = d["model_config"]["run_name"], d["app_config"]
    folds = d["model_config"].get("tuning", {}).get("cv_folds", 5)
    scoring = d["model_config"].get("tuning", {}).get("scoring", "accuracy")

    tuned_config, summary = grid_search(app_config_path, scaled(progress, 0.0, 0.7))

    desc = "Hiperparâmetros padrão das bibliotecas (configs/model-config.yaml), mesma divisão e mesmo teste."
    train(app_config_path, name=BASELINE_NAME, description=desc, metadata_extra={"kind": "baseline"},
          progress=scaled(progress, 0.7, 0.15))
    save_current(run_name, app_config, BASELINE_NAME, desc, kind="baseline")

    # Por último o ajustado, que fica como execução atual.
    desc = (f"Busca em grade com validação cruzada estratificada de {folds} folds no treino, "
            f"escolhendo pela métrica {scoring}. Teste usado só na avaliação final.")
    train(app_config_path, tuned_config, TUNED_NAME, desc, metadata_extra={"kind": "tuned", "tuning": summary},
          progress=scaled(progress, 0.85, 0.15))
    save_current(run_name, app_config, TUNED_NAME, desc, kind="tuned", tuning=summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ajusta os hiperparâmetros e salva padrão e ajustado.")
    parser.add_argument("--app-config", default=DEFAULT_APP_CONFIG_PATH, help="Caminho do app-config.yaml.")
    main(parser.parse_args().app_config)
