"""Modelo genérico: qualquer classificador com API do scikit-learn dentro de
um Pipeline (encoder + escala opcional + classificador)."""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from .common import ModelProvider, build_pipeline


def load_estimator_class(path: str):
    """Importa uma classe a partir do caminho, ex.: sklearn.tree.DecisionTreeClassifier."""
    module_name, class_name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


class SklearnProvider(ModelProvider):
    def __init__(
        self,
        name: str,
        label: str,
        estimator_path: str,
        column_transformer: ColumnTransformer,
        scale: bool = False,
        params: dict | None = None,
        random_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.label = label
        params = dict(params or {})
        cls = load_estimator_class(estimator_path)
        if random_seed is not None and "random_state" in inspect.signature(cls).parameters:
            params.setdefault("random_state", random_seed)
        self.pipeline = build_pipeline(column_transformer, cls(**params), needs_scaling=scale)

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None) -> "SklearnProvider":
        fit_params = {"classifier__sample_weight": sample_weight} if sample_weight is not None else {}
        self.pipeline.fit(X, y, **fit_params)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def feature_importance(self) -> pd.DataFrame | None:
        """Importância por variável (após one-hot): coeficientes para modelos
        lineares, feature_importances_ para árvores. None se não existir (kNN)."""
        clf = self.pipeline.named_steps["classifier"]
        names = self.pipeline.named_steps["encode"].get_feature_names_out()
        if hasattr(clf, "coef_"):
            values, kind = np.ravel(clf.coef_), "coeficiente"
        elif hasattr(clf, "feature_importances_"):
            values, kind = clf.feature_importances_, "importância"
        else:
            return None
        return pd.DataFrame({"variável": names, "valor": values, "tipo": kind})
