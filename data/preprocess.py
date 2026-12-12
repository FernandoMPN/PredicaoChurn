"""
Pré-processamento guiado pelas seções `preprocessing`, `target` e
`features` do configs/data-config.yaml (nenhuma coluna fixa no código).

Etapas, nesta ordem:
  1. fill_values         preenchimento explícito de NaN por coluna
  2. value_replacements  troca de rótulos redundantes
  3. binary_columns      colunas de dois valores -> 0/1
  4. derived_features    variáveis derivadas (count_equal, isin)
  5. target              alvo -> 1/0
  6. drop_columns        remoção de colunas
  7. validação           sem NaN e com todas as features declaradas

One-hot e escala não são feitos aqui: precisam ser ajustados só no treino,
então ficam no Pipeline do modelo (ver build_column_transformer).
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

if __package__ in (None, ""):
    # Executado como script (python data/preprocess.py).
    from load import (
        DEFAULT_APP_CONFIG_PATH,
        load_and_validate,
        load_app_config,
        load_data_config,
        load_raw_tables,
        resolve_path,
        validate_tables,
    )
else:
    # Importado como parte do pacote `data`.
    from .load import (
        DEFAULT_APP_CONFIG_PATH,
        load_and_validate,
        load_app_config,
        load_data_config,
        load_raw_tables,
        resolve_path,
        validate_tables,
    )

logger = logging.getLogger(__name__)

DataConfig = dict[str, Any]


def _require_columns(df: pd.DataFrame, columns, where: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{where}: column(s) {missing} not found in the data.")


def apply_fill_values(df: pd.DataFrame, fill_values: dict[str, Any]) -> pd.DataFrame:
    """Preenche NaN com o valor definido por coluna. Cada regra deve ter
    justificativa nos dados (ex.: TotalCharges vazio só quando tenure = 0)."""
    _require_columns(df, fill_values, "preprocessing.fill_values")
    for col, value in fill_values.items():
        n_missing = int(df[col].isna().sum())
        df[col] = df[col].fillna(value)
        logger.info("Filled %d NaN in '%s' with %r.", n_missing, col, value)
    return df


def apply_value_replacements(df: pd.DataFrame, replacements: dict[str, dict]) -> pd.DataFrame:
    """Troca rótulos de categorias (ex.: unir um rótulo redundante)."""
    _require_columns(df, replacements, "preprocessing.value_replacements")
    for col, mapping in replacements.items():
        n_changed = int(df[col].isin(mapping.keys()).sum())
        df[col] = df[col].replace(mapping)
        logger.info("Replaced %d value(s) in '%s': %s.", n_changed, col, mapping)
    return df


def apply_binary_columns(df: pd.DataFrame, binary_columns: dict[str, Any]) -> pd.DataFrame:
    """Converte colunas de dois valores em 0/1 (o valor configurado vira 1).
    Gera erro se houver um terceiro valor, em vez de jogá-lo em 0. Aceita um
    valor só (ex.: uma linha na simulação)."""
    _require_columns(df, binary_columns, "preprocessing.binary_columns")
    for col, positive in binary_columns.items():
        values = set(df[col].dropna().unique())
        if len(values) > 2 or (len(values) == 2 and positive not in values):
            raise ValueError(
                f"preprocessing.binary_columns: '{col}' must have exactly two values including "
                f"{positive!r}; found {sorted(map(str, values))}."
            )
        df[col] = (df[col] == positive).astype(int)
    logger.info("Mapped %d binary column(s) to 0/1.", len(binary_columns))
    return df


def add_derived_features(df: pd.DataFrame, derived: dict[str, dict]) -> pd.DataFrame:
    """Cria as variáveis derivadas do config:
      count_equal  quantas de `columns` são iguais a `value`
      isin         1 se `column` está em `values`, senão 0"""
    for name, spec in derived.items():
        kind = spec["type"]
        if kind == "count_equal":
            _require_columns(df, spec["columns"], f"derived_features.{name}")
            df[name] = (df[spec["columns"]] == spec["value"]).sum(axis=1).astype(int)
        elif kind == "isin":
            _require_columns(df, [spec["column"]], f"derived_features.{name}")
            df[name] = df[spec["column"]].isin(spec["values"]).astype(int)
        else:
            raise ValueError(
                f"derived_features.{name}: unknown type '{kind}' (expected 'count_equal' or 'isin')."
            )
        logger.info("Derived feature '%s' (%s).", name, kind)
    return df


def encode_target(df: pd.DataFrame, target_config: DataConfig) -> pd.DataFrame:
    """Alvo: positive_values -> 1, negative_values -> 0. Gera erro se alguma
    linha não se encaixar em nenhum dos dois."""
    col = target_config["column"]
    _require_columns(df, [col], "target.column")
    is_pos = df[col].isin(target_config["positive_values"])
    is_neg = df[col].isin(target_config["negative_values"])
    unlabeled = int((~is_pos & ~is_neg).sum())
    if unlabeled:
        raise ValueError(
            f"target: {unlabeled} row(s) of '{col}' match neither positive_values "
            f"{target_config['positive_values']} nor negative_values {target_config['negative_values']}."
        )
    df[col] = is_pos.astype(int)
    logger.info("Encoded target '%s': positive rate %.2f%%.", col, 100 * df[col].mean())
    return df


def validate_processed(df: pd.DataFrame, data_config: DataConfig) -> None:
    """Garante que não sobrou NaN e que todas as features declaradas existem."""
    null_counts = df.isna().sum()
    with_nulls = null_counts[null_counts > 0]
    if not with_nulls.empty:
        raise ValueError(
            f"preprocess() left null values in {with_nulls.to_dict()}. Add a "
            f"preprocessing.fill_values rule for them."
        )
    _require_columns(df, feature_columns(data_config), "features")


def preprocess(dfs: dict[str, pd.DataFrame], data_config: DataConfig) -> pd.DataFrame:
    """Executa todas as etapas na tabela base e devolve um único DataFrame:
    colunas de id + features + alvo 0/1 (com o mesmo nome do alvo bruto)."""
    base = data_config["base_table"]
    extra = [name for name in dfs if name != base]
    if extra:
        logger.warning("Only the base table '%s' is preprocessed; ignoring %s.", base, extra)

    cfg = data_config.get("preprocessing", {})
    df = dfs[base].copy()

    df = apply_fill_values(df, cfg.get("fill_values", {}))
    df = apply_value_replacements(df, cfg.get("value_replacements", {}))
    df = apply_binary_columns(df, cfg.get("binary_columns", {}))
    df = add_derived_features(df, cfg.get("derived_features", {}))
    df = encode_target(df, data_config["target"])

    drop = cfg.get("drop_columns", [])
    if drop:
        _require_columns(df, drop, "preprocessing.drop_columns")
        df = df.drop(columns=drop)
        logger.info("Dropped columns %s.", drop)

    keep = cfg.get("id_columns", []) + feature_columns(data_config) + [data_config["target"]["column"]]
    _require_columns(df, keep, "preprocess output")
    df = df[keep]

    validate_processed(df, data_config)
    logger.info("Preprocessing complete: %d rows, %d columns.", *df.shape)
    return df


# ============================================================================
# Funções usadas pelos modelos
# ============================================================================
def feature_columns(data_config: DataConfig) -> list[str]:
    """Todas as features, na ordem numéricas -> binárias -> categóricas."""
    groups = data_config.get("features", {})
    return groups.get("numeric", []) + groups.get("binary", []) + groups.get("categorical", [])


def split_features_target(
    df: pd.DataFrame, data_config: DataConfig
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Separa a saída de preprocess() em X (features), y (alvo 0/1) e ids,
    todos alinhados pelo mesmo índice."""
    id_cols = data_config.get("preprocessing", {}).get("id_columns", [])
    target_col = data_config["target"]["column"]
    return df[feature_columns(data_config)], df[target_col], df[id_cols]


def build_column_transformer(data_config: DataConfig) -> ColumnTransformer:
    """ColumnTransformer não ajustado: numéricas e binárias passam direto,
    categóricas recebem one-hot (categorias novas na predição são ignoradas).
    Usado por models.common.build_pipeline."""
    groups = data_config.get("features", {})
    transformers = []
    passthrough = groups.get("numeric", []) + groups.get("binary", [])
    if passthrough:
        transformers.append(("passthrough", "passthrough", passthrough))
    if groups.get("categorical"):
        transformers.append((
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            groups["categorical"],
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Carrega, valida e pré-processa os dados brutos.")
    parser.add_argument("--app-config", default=None, help="Caminho do app-config.yaml.")
    parser.add_argument("--source", help="Pasta dos dados brutos (alternativa ao --app-config).")
    parser.add_argument("--data-config", help="Caminho do data-config.yaml (obrigatório com --source).")
    parser.add_argument("--output", help="CSV de saída (padrão: paths.processed_data do app-config.yaml).")
    args = parser.parse_args()

    if args.source or args.data_config:
        if not (args.source and args.data_config):
            parser.error("--source e --data-config devem ser usados juntos.")
        logging.basicConfig(level="INFO")
        data_config = load_data_config(args.data_config)
        tables = load_raw_tables(data_config, args.source)
        validate_tables(tables, data_config)
        output = args.output
    else:
        app_config_path = args.app_config or DEFAULT_APP_CONFIG_PATH
        app_config = load_app_config(app_config_path)
        tables = load_and_validate(app_config_path)
        data_config = load_data_config(resolve_path(app_config["paths"]["data_config"]))
        output = args.output or resolve_path(app_config["paths"]["processed_data"])

    processed = preprocess(tables, data_config)

    if output:
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        processed.to_csv(output, index=False)
        logger.info("Wrote processed DataFrame to '%s'.", output)
