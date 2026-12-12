"""Dados para os gráficos da página de EDA, lidos com a mesma configuração
do scripts/eda.py (arquivo, column_types, alvo e regra de outlier)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_NUMERIC_TYPES = {"float", "int"}


@dataclass
class EdaData:
    df: pd.DataFrame
    target: str            # coluna com o rótulo legível do alvo ("Churn" / "Não churn")
    numeric: list[str]
    categorical: list[str]
    id_columns: list[str]
    iqr_multiplier: float


def load_eda_data(config_path: Path, data_dir: Path) -> EdaData:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    target_cfg = config["target"]
    table_cfg = config["tables"][target_cfg["table"]]

    df = pd.read_csv(data_dir / table_cfg["file"])
    for col, typ in table_cfg.get("column_types", {}).items():
        if str(typ).lower() in _NUMERIC_TYPES:
            text = df[col].astype("string").str.strip().replace("", pd.NA)
            df[col] = pd.to_numeric(text, errors="coerce")
        else:
            df[col] = df[col].astype(str)

    id_columns = list(table_cfg.get("expected_keys", []))
    target = "Classe"
    is_pos = df[target_cfg["column"]].isin(target_cfg["positive_values"])
    df[target] = np.where(is_pos, "Churn", "Não churn")

    skip = set(id_columns) | {target_cfg["column"], target}
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c not in skip]
    categorical = [c for c in df.columns if c not in numeric and c not in skip]

    return EdaData(
        df=df,
        target=target,
        numeric=numeric,
        categorical=categorical,
        id_columns=id_columns,
        iqr_multiplier=config.get("outlier", {}).get("iqr_multiplier", 1.5),
    )


def iqr_bounds(series: pd.Series, multiplier: float) -> tuple[float, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - multiplier * iqr, q3 + multiplier * iqr
