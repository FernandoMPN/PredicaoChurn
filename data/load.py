"""
Carregamento dos dados brutos, guiado por configs/data-config.yaml.

Lê cada tabela declarada no config e a valida (lista todos os problemas
de uma vez): colunas referenciadas existem, expected_keys são únicas e
allowed_values/documented_ranges são respeitados. Não altera valores além
das opções de leitura em `na_handling`; o tratamento fica em preprocess.py.
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

DataConfig = dict[str, Any]

# Raiz do projeto (este arquivo fica em data/).
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

DEFAULT_APP_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "app-config.yaml")


def resolve_path(path: str, base: str = REPO_ROOT) -> str:
    """Resolve caminhos relativos a partir da raiz do projeto, para não
    depender do diretório de onde o comando foi executado."""
    return path if os.path.isabs(path) else os.path.join(base, path)


class DataValidationError(Exception):
    """Dados em desacordo com o data-config.yaml. Reúne todos os problemas
    encontrados, não só o primeiro."""


def load_app_config(path: str = DEFAULT_APP_CONFIG_PATH) -> DataConfig:
    with open(path) as f:
        return yaml.safe_load(f)


def load_data_config(path: str) -> DataConfig:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_date_columns(table_config: DataConfig) -> set[str]:
    """Colunas a ler como data: date_column e as colunas de date_sequences."""
    columns: set[str] = set()
    if "date_column" in table_config:
        columns.add(table_config["date_column"])
    for earlier, later, _reason in table_config.get("date_sequences", []):
        columns.add(earlier)
        columns.add(later)
    return columns


def _referenced_columns(table_config: DataConfig) -> set[str]:
    """Todas as colunas citadas na seção da tabela no config."""
    columns: set[str] = set()
    if "date_column" in table_config:
        columns.add(table_config["date_column"])
    columns.update(table_config.get("expected_keys", []))
    columns.update(table_config.get("allowed_values", {}).keys())
    columns.update(table_config.get("documented_ranges", {}).keys())
    columns.update(table_config.get("metric_columns", []))
    for earlier, later, _reason in table_config.get("date_sequences", []):
        columns.add(earlier)
        columns.add(later)
    return columns


def load_raw_tables(data_config: DataConfig, raw_data_dir: str) -> dict[str, pd.DataFrame]:
    """Lê cada tabela do config. Gera erro se algum CSV não existir."""
    dfs: dict[str, pd.DataFrame] = {}
    for name, table_config in data_config["tables"].items():
        path = os.path.join(raw_data_dir, table_config["file"])
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Table '{name}' is configured with file '{table_config['file']}' "
                f"but no such file exists at '{path}'."
            )
        parse_dates = sorted(resolve_date_columns(table_config))
        na_handling = table_config.get("na_handling", {})
        dfs[name] = pd.read_csv(path, parse_dates=parse_dates, **na_handling)
        logger.info("Loaded table '%s' from '%s': %d rows, %d columns", name, path, *dfs[name].shape)
    return dfs


def validate_tables(dfs: dict[str, pd.DataFrame], data_config: DataConfig) -> None:
    """Valida todas as tabelas e só então gera erro, listando todos os
    problemas de uma vez."""
    issues: list[str] = []

    for name, table_config in data_config["tables"].items():
        if name not in dfs:
            issues.append(f"Table '{name}' is declared in config but was not loaded.")
            continue

        df = dfs[name]

        missing_columns = _referenced_columns(table_config) - set(df.columns)
        if missing_columns:
            issues.append(
                f"Table '{name}': column(s) {sorted(missing_columns)} are referenced in "
                f"config but missing from the data."
            )

        expected_keys = table_config.get("expected_keys", [])
        missing_keys = [k for k in expected_keys if k not in df.columns]
        if missing_keys:
            issues.append(
                f"Table '{name}': expected_keys column(s) {missing_keys} not found in the data."
            )
        elif expected_keys:
            dup_count = int(df.duplicated(subset=expected_keys).sum())
            if dup_count:
                issues.append(
                    f"Table '{name}': expected_keys {expected_keys} are not unique "
                    f"({dup_count} duplicate row(s))."
                )

        for col, allowed in table_config.get("allowed_values", {}).items():
            if col not in df.columns:
                continue  # já reportada como coluna ausente
            unexpected = sorted(set(df[col].dropna().astype(str)) - set(map(str, allowed)))
            if unexpected:
                issues.append(
                    f"Table '{name}': column '{col}' has value(s) {unexpected} outside "
                    f"its allowed_values {allowed}."
                )

        for col, (low, high) in table_config.get("documented_ranges", {}).items():
            if col not in df.columns:
                continue
            out_of_range = int(((df[col] < low) | (df[col] > high)).sum())
            if out_of_range:
                issues.append(
                    f"Table '{name}': {out_of_range} value(s) of '{col}' fall outside "
                    f"its documented range [{low}, {high}]."
                )

    if issues:
        for issue in issues:
            logger.error(issue)
        raise DataValidationError("\n".join(issues))

    logger.info("Validation passed for %d table(s).", len(dfs))


def load_and_validate(app_config_path: str = DEFAULT_APP_CONFIG_PATH) -> dict[str, pd.DataFrame]:
    """Ponto de entrada para os outros módulos: lê os configs, carrega e
    valida todas as tabelas."""
    app_config = load_app_config(app_config_path)
    logging.basicConfig(level=app_config.get("logging", {}).get("level", "INFO"))

    data_config = load_data_config(resolve_path(app_config["paths"]["data_config"]))
    dfs = load_raw_tables(data_config, resolve_path(app_config["paths"]["raw_data_dir"]))
    validate_tables(dfs, data_config)
    return dfs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Carrega e valida as tabelas brutas.")
    parser.add_argument(
        "--app-config",
        default=DEFAULT_APP_CONFIG_PATH,
        help="Caminho do app-config.yaml (padrão: %(default)s)",
    )
    parser.add_argument(
        "--source",
        help="Pasta dos dados brutos (alternativa ao --app-config).",
    )
    parser.add_argument(
        "--data-config",
        help="Caminho do data-config.yaml (obrigatório com --source).",
    )
    args = parser.parse_args()

    if args.source or args.data_config:
        if not (args.source and args.data_config):
            parser.error("--source e --data-config devem ser usados juntos.")

        logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

        data_config = load_data_config(args.data_config)
        tables = load_raw_tables(data_config, args.source)
        validate_tables(tables, data_config)
    else:
        tables = load_and_validate(args.app_config)

    for table_name, table_df in tables.items():
        logger.info("Table '%s': shape=%s", table_name, table_df.shape)
        logger.info("Table '%s': dtypes=\n%s", table_name, table_df.dtypes)
