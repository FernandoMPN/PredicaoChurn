"""
Análise exploratória (EDA) genérica, guiada por um arquivo YAML.

Nada sobre quais colunas existem, seus nomes, quantas tabelas há ou como é
o alvo fica fixo no código: tudo vem do config. Listas de colunas, tipos,
chaves primárias e granularidade das tabelas são detectados nos dados.

Os tipos são inferidos pelo pandas, mas cada tabela pode forçá-los com
`column_types` no config, por exemplo:

    tables:
      minha_tabela:
        file: dados.csv
        column_types:
          TotalCharges: float      # texto com espaços em branco -> numérico
          SeniorCitizen: category  # flag 0/1 -> categórica

Tipos aceitos: float, int, category, str, bool, datetime.
"""

import argparse
import contextlib
import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")  # headless: only ever writing PNGs to disk, never opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from scipy import stats
from sklearn.metrics import roc_auc_score

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

# Com DEBUG_MODE = True a saída vai para o terminal e o eda_report.txt não
# é gravado (os gráficos continuam sendo salvos).
DEBUG_MODE = False

# Barra de progresso no stderr, separada do stdout que vai para o relatório.
_progress_console = Console(stderr=True)

def load_config(path):
    """Lê o config YAML com tabelas, chaves, alvo e regras de negócio."""
    with open(path) as f:
        return yaml.safe_load(f)


def categorical_columns(df):
    """Colunas que não são numéricas nem de data."""
    numeric_or_datetime = df.select_dtypes(include=[np.number, "datetime", "datetimetz"]).columns
    return [c for c in df.columns if c not in numeric_or_datetime]


def header(title, level=1):
    bar = "=" if level == 1 else "-"
    print("\n" + bar * 90)
    print(title)
    print(bar * 90)


def save_fig(fig, output_dir, filename, run_name, title):
    """Salva o gráfico em output_dir com o nome da execução no título e
    registra o caminho no relatório."""
    fig.suptitle(f"{run_name} — {title}", fontsize=11, wrap=True)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(output_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [chart] {out_path}")
    return out_path


# ============================================================================
# CARREGAMENTO DOS DADOS
# ============================================================================
def load_tables(config, base_path):
    """Lê cada tabela duas vezes: com o tratamento padrão de NA do pandas e
    como texto puro (keep_default_na=False). O passo 2a compara as duas para
    achar textos como 'NA' ou 'null' que o pandas transforma em NaN."""
    dfs, dfs_raw = {}, {}
    for name, spec in config["tables"].items():
        path = base_path + "/" + spec["file"]
        try:
            dfs[name] = pd.read_csv(path)
            dfs_raw[name] = pd.read_csv(path, keep_default_na=False, dtype=str)
        except FileNotFoundError:
            print(f"[WARN] Could not find '{path}' for table '{name}'; skipping.")
            continue
        apply_column_types(dfs[name], spec.get("column_types", {}), name)
    return dfs, dfs_raw


# Tipos aceitos em `column_types`.
_NUMERIC_TYPES = {"float": "float64", "int": "Int64"}
_SUPPORTED_TYPES = sorted(set(_NUMERIC_TYPES) | {"category", "str", "bool", "datetime"})


def apply_column_types(df, column_types, table_name):
    """Força o tipo das colunas listadas em `column_types`, no lugar da
    inferência do pandas. Valores que não convertem viram NaN e são contados
    no relatório. Sem `column_types`, a tabela fica como o pandas leu."""
    if not column_types:
        return
    header(f"Forced column types — {table_name}", 2)
    for col, typ in column_types.items():
        if col not in df.columns:
            print(f"  [WARN] {col}: column not found; skipping.")
            continue
        typ = str(typ).lower()
        before_na = df[col].isna().sum()
        original_dtype = df[col].dtype
        if typ in _NUMERIC_TYPES:
            text = df[col].astype("string").str.strip().replace("", pd.NA)
            df[col] = pd.to_numeric(text, errors="coerce").astype(_NUMERIC_TYPES[typ])
        elif typ == "category":
            df[col] = df[col].astype("category")
        elif typ == "str":
            df[col] = df[col].astype("string")
        elif typ == "bool":
            df[col] = df[col].astype("boolean")
        elif typ == "datetime":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            print(f"  [WARN] {col}: unsupported type '{typ}' "
                  f"(supported: {', '.join(_SUPPORTED_TYPES)}); left as {original_dtype}.")
            continue
        coerced = df[col].isna().sum() - before_na
        msg = f"  {col}: {original_dtype} -> {df[col].dtype}"
        if coerced:
            msg += f"  [FLAG] {coerced:,} value(s) could not be converted and became NaN"
        print(msg)


def round_metric_columns(dfs, config):
    """Arredonda as colunas em `metric_columns` para 1 casa decimal, para
    que ruído de ponto flutuante não infle a cardinalidade."""
    header("Metric column rounding", 2)
    for name, df in dfs.items():
        cols = [c for c in config["tables"][name].get("metric_columns", []) if c in df.columns]
        if not cols:
            continue
        print(f"Table: {name} — rounding to 1 decimal place: {cols}")
        for col in cols:
            df[col] = df[col].round(1)


# ============================================================================
# PASSO 1: VISÃO ESTRUTURAL
# ============================================================================
def find_candidate_keys(df, max_combo_size=2, max_columns_to_combo=12):
    """Candidata a chave primária: coluna (ou par de colunas) sem nulos e
    com tantos valores distintos quanto linhas."""
    n = len(df)
    candidates = [(c,) for c in df.columns
                  if df[c].notna().all() and df[c].nunique(dropna=False) == n]
    if not candidates:
        # Nenhuma coluna sozinha serve: tenta chaves compostas pequenas.
        cols = list(df.columns)[:max_columns_to_combo]
        for size in range(2, max_combo_size + 1):
            for combo in combinations(cols, size):
                sub = df[list(combo)]
                if sub.notna().all(axis=None) and sub.drop_duplicates().shape[0] == n:
                    candidates.append(combo)
    return candidates


def structural_overview(dfs, config, output_dir, run_name):
    header("STEP 1: STRUCTURAL OVERVIEW", 1)
    for name, df in dfs.items():
        header(f"Table: {name}", 2)
        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
        print("Dtypes:")
        print(df.dtypes.to_string())

        keys = find_candidate_keys(df)
        print("\nCandidate primary key(s) (uniqueness == row count, no nulls):")
        print("  " + (", ".join(" + ".join(k) for k in keys) if keys else "none found"))
        expected = config["tables"][name].get("expected_keys")
        if expected:
            matches = any(set(k) == set(expected) for k in keys)
            print(f"  Configured expected key {expected}: "
                  f"{'confirmed' if matches else 'NOT confirmed by data'}")

        # Cardinalidade: perto de 1 = identificador; perto de 0 = categórica/flag.
        print("\nCardinality (nunique / row_count), descending:")
        card = (df.nunique(dropna=False) / max(len(df), 1)).sort_values(ascending=False)
        print(card.to_string())

        fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(card))))
        card.sort_values().plot.barh(ax=ax, color="#4C72B0")
        ax.set_xlabel("nunique / row_count")
        ax.set_xlim(0, 1)
        save_fig(fig, output_dir, f"step1_structural_overview_{name}.png",
                 run_name, f"Step 1 — column cardinality — {name}")


def detect_granularity(dfs, config):
    """Define 1:1 ou 1:N conforme a chave se repete na tabela filha."""
    header("Table Granularity Detection (relative to base entity)", 2)
    base = config["base_table"]
    for rel in config["relationships"]:
        child_df, parent_df = dfs.get(rel["child"]), dfs.get(rel["parent"])
        if child_df is None or parent_df is None:
            continue
        key = rel["child_key"]
        if key not in child_df.columns:
            print(f"{rel['child']}: key column '{key}' not found, skipping.")
            continue
        n_unique = child_df[key].nunique()
        granularity = "1:1" if n_unique == len(child_df) else "1:N"
        ratio = len(child_df) / max(len(parent_df), 1)
        print(f"{rel['child']} relative to {base} via '{key}': {granularity} "
              f"({n_unique:,} unique keys / {len(child_df):,} rows; "
              f"{ratio:.2f} child rows per parent row overall)")


# ============================================================================
# PASSO 2: QUALIDADE DOS DADOS
# ============================================================================
def null_pct_discrepancy_check(dfs, dfs_raw):
    """Compara o % de nulos da leitura padrão com o da leitura em texto
    puro; divergência indica texto-sentinela (ex.: 'NA', 'null') virando NaN
    ou valores que não converteram em column_types."""
    header("STEP 2a: Null-handling discrepancy check", 2)
    for name, df in dfs.items():
        raw = dfs_raw.get(name)
        if raw is None:
            continue
        print(f"\nTable: {name}")
        default_null_pct = df.isna().mean() * 100
        raw_null_pct = (raw == "").mean() * 100
        shared = [c for c in df.columns if c in raw.columns]
        diffs = [(c, default_null_pct[c], raw_null_pct[c]) for c in shared
                 if abs(default_null_pct[c] - raw_null_pct[c]) > 0.01]
        if diffs:
            print("  Columns where default-NA parsing disagrees with raw empty-string "
                  "count (likely NA-like sentinel text silently converted to NaN):")
            for c, d, r in diffs:
                print(f"    {c}: default null%={d:.2f}  raw-empty null%={r:.2f}  diff={d - r:+.2f}")
        else:
            print("  No discrepancies detected.")


def duplicate_checks(dfs, config):
    header("STEP 2b: Duplicate checks", 2)
    for name, df in dfs.items():
        print(f"\nTable: {name}")
        print(f"  Full-row duplicates: {df.duplicated().sum():,}")
        expected = config["tables"][name].get("expected_keys")
        if expected and all(c in df.columns for c in expected):
            print(f"  Primary-key ({'+'.join(expected)}) duplicates: "
                  f"{df.duplicated(subset=expected).sum():,}")


def categorical_checks(dfs, config, output_dir, run_name):
    """Contagem de valores de todas as colunas categóricas, conferindo
    allowed_values quando definido no config."""
    header("STEP 2c: Categorical / object column checks", 2)
    for name, df in dfs.items():
        allowed = config["tables"][name].get("allowed_values", {})
        cat_cols = categorical_columns(df)
        print(f"\nTable: {name}")
        if not cat_cols:
            continue

        ncols = min(len(cat_cols), 3)
        nrows = -(-len(cat_cols) // ncols)  # ceil
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.5 * nrows), squeeze=False)

        for i, col in enumerate(cat_cols):
            vc = df[col].value_counts(dropna=False)
            print(f"\n  {col} (n_unique={df[col].nunique(dropna=True)}):")
            print("    " + vc.head(10).to_string().replace("\n", "\n    "))
            if col in allowed:
                unexpected = set(df[col].dropna().unique()) - set(allowed[col])
                if unexpected:
                    unexpected_counts = (
                        df[col][df[col].isin(unexpected)]
                        .value_counts()
                        .sort_values(ascending=False)
                    )
                    total_unexpected = unexpected_counts.sum()
                    print(f"    [FLAG] {len(unexpected)} unexpected value(s) "
                          f"not in documented allowed list {allowed[col]} "
                          f"({total_unexpected} row(s) affected):")
                    print("      " + unexpected_counts.to_string().replace("\n", "\n      "))

            ax = axes[i // ncols][i % ncols]
            top = vc.head(8).sort_values()
            colors = ["#C44E52" if (col in allowed and str(v) not in set(map(str, allowed[col])))
                      else "#4C72B0" for v in top.index]
            top.plot.barh(ax=ax, color=colors)
            ax.set_title(col, fontsize=10)
            ax.set_xlabel("count")
        for i in range(len(cat_cols), nrows * ncols):
            axes[i // ncols][i % ncols].axis("off")
        save_fig(fig, output_dir, f"step2c_categorical_checks_{name}.png",
                 run_name, f"Step 2c — categorical value counts — {name}")


def numeric_checks(dfs, config, output_dir, run_name):
    """Estatísticas e outliers (IQR ou z-score, conforme o config) de todas
    as colunas numéricas, com histogramas mostrando os limites calculados e
    a faixa documentada, se houver."""
    header("STEP 2d: Numeric column checks", 2)
    method = config["outlier"]["method"]
    for name, df in dfs.items():
        documented = config["tables"][name].get("documented_ranges", {})
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        print(f"\nTable: {name}")

        plottable_cols = []
        bounds = {}
        for col in num_cols:
            series = df[col].dropna()
            if series.empty or series.nunique() < 2:
                continue
            desc = series.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
            print(f"\n  {col}:")
            print("    " + desc.to_string().replace("\n", "\n    "))

            if method == "iqr":
                q1, q3 = series.quantile(.25), series.quantile(.75)
                iqr = q3 - q1
                mult = config["outlier"]["iqr_multiplier"]
                lo, hi = q1 - mult * iqr, q3 + mult * iqr
                outliers = series[(series < lo) | (series > hi)]
            else:
                z = np.abs(stats.zscore(series))
                outliers = series[z > config["outlier"]["zscore_threshold"]]
                lo, hi = None, None

            print(f"    Statistical outliers ({method}): {len(outliers):,} "
                  f"({100 * len(outliers) / len(series):.2f}%)")

            if col in documented:
                lo_doc, hi_doc = documented[col]
                out_of_range = series[(series < lo_doc) | (series > hi_doc)]
                if len(out_of_range):
                    print(f"    [FLAG] {len(out_of_range)} value(s) fall outside the "
                          f"documented range {documented[col]} for this field.")

            plottable_cols.append(col)
            bounds[col] = (lo, hi, documented.get(col))

        if not plottable_cols:
            continue

        ncols = min(len(plottable_cols), 3)
        nrows = -(-len(plottable_cols) // ncols)  # ceil
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
        for i, col in enumerate(plottable_cols):
            ax = axes[i // ncols][i % ncols]
            series = df[col].dropna()
            ax.hist(series, bins=30, color="#4C72B0", edgecolor="white")
            lo, hi, doc_range = bounds[col]
            if lo is not None:
                ax.axvline(lo, color="#C44E52", linestyle="--", linewidth=1, label="outlier bound")
                ax.axvline(hi, color="#C44E52", linestyle="--", linewidth=1)
            if doc_range is not None:
                ax.axvline(doc_range[0], color="#55A868", linestyle=":", linewidth=1, label="documented range")
                ax.axvline(doc_range[1], color="#55A868", linestyle=":", linewidth=1)
            ax.set_title(col, fontsize=10)
            ax.set_xlabel(col)
            ax.set_ylabel("count")
            ax.legend(fontsize=7)
        for i in range(len(plottable_cols), nrows * ncols):
            axes[i // ncols][i % ncols].axis("off")
        save_fig(fig, output_dir, f"step2d_numeric_checks_{name}.png",
                 run_name, f"Step 2d — numeric distributions & outlier bounds — {name}")


def date_sequence_checks(dfs, config):
    """Confere cada par (antes, depois) de datas declarado em date_sequences."""
    header("STEP 2e: Date/timestamp logical consistency checks", 2)
    for name, df in dfs.items():
        seqs = config["tables"][name].get("date_sequences", [])
        if not seqs:
            continue
        print(f"\nTable: {name}")
        for before, after, why in seqs:
            if before not in df.columns or after not in df.columns:
                print(f"  [SKIP] {before} -> {after}: column(s) not present")
                continue
            b = pd.to_datetime(df[before], errors="coerce")
            a = pd.to_datetime(df[after], errors="coerce")
            both_present = b.notna() & a.notna()
            violations = (a < b) & both_present
            n_both = both_present.sum()
            print(f"  {before} should precede {after} ({why}):")
            print(f"    Violations: {violations.sum():,} of {n_both:,} rows with both "
                  f"dates present ({100 * violations.sum() / max(n_both, 1):.2f}%)")


# ============================================================================
# PASSO 3: ANÁLISE UNIVARIADA
# ============================================================================
def univariate_analysis(dfs):
    header("STEP 3: UNIVARIATE ANALYSIS", 1)
    for name, df in dfs.items():
        header(f"Table: {name}", 2)
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = categorical_columns(df)

        if len(num_cols):
            print("Numeric distribution summary:")
            print(df[num_cols].describe().T.to_string())
        if len(cat_cols):
            print("\nCategorical distribution summary:")
            for col in cat_cols:
                vc = df[col].value_counts(dropna=False)
                top_val, top_n = (vc.index[0], vc.iloc[0]) if len(vc) else (None, 0)
                print(f"  {col}: {df[col].nunique(dropna=True)} distinct values, "
                      f"most common = {top_val!r} ({top_n:,} rows, {100 * top_n / len(df):.1f}%)")


# ============================================================================
# PASSO 4: VARIÁVEL ALVO
# ============================================================================
def resolve_target(dfs, config):
    """Alvo 0/1 a partir de positive_values/negative_values do config."""
    t = config["target"]
    df = dfs.get(t["table"])
    if df is None or t["column"] not in df.columns:
        return None
    col = df[t["column"]]
    y = pd.Series(
        np.where(col.isin(t["positive_values"]), 1,
                 np.where(col.isin(t["negative_values"]), 0, np.nan)),
        index=df.index, name="__target__",
    )
    return y


def target_analysis(dfs, config, output_dir, run_name):
    header("STEP 4: TARGET VARIABLE ANALYSIS", 1)
    y = resolve_target(dfs, config)
    t = config["target"]
    if y is None:
        print(f"Target could not be resolved from config ({t['table']}.{t['column']}); "
              f"check the 'target' section.")
        return
    print(f"Target: {t['table']}.{t['column']}")
    print(f"  Positive values -> 1: {t['positive_values']}")
    print(f"  Negative values -> 0: {t['negative_values']}")
    n_total, n_labeled = len(y), y.notna().sum()
    n_pos, n_neg = (y == 1).sum(), (y == 0).sum()
    n_unlabeled = n_total - n_labeled
    print(f"\n  Rows: {n_total:,} total, {n_labeled:,} labeled "
          f"({n_unlabeled:,} fall outside configured pos/neg values)")
    if n_labeled:
        print(f"  Positive rate: {n_pos:,} / {n_labeled:,} = {100 * n_pos / n_labeled:.2f}%")
        print(f"  Negative rate: {n_neg:,} / {n_labeled:,} = {100 * n_neg / n_labeled:.2f}%")

    counts = pd.Series({"positive": n_pos, "negative": n_neg, "unlabeled": n_unlabeled})
    counts = counts[counts > 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot.bar(ax=ax, color=["#C44E52", "#4C72B0", "#8172B2"][:len(counts)])
    ax.set_ylabel("rows")
    for i, v in enumerate(counts):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    save_fig(fig, output_dir, "step4_target_analysis.png",
             run_name, f"Step 4 — target class balance — {t['table']}.{t['column']}")


# ============================================================================
# PASSO 5: RELAÇÃO VARIÁVEL x ALVO E DETECÇÃO DE VAZAMENTO
# ============================================================================
def build_feature_table(dfs, config):
    """Agrega as tabelas filhas (1:N) no nível da tabela do alvo: numéricas
    -> mean/std/max, categóricas -> nunique, mais a contagem de linhas."""
    base_name = config["target"]["table"]
    feature_df = dfs[base_name].copy()

    for rel in config["relationships"]:
        child = dfs.get(rel["child"])
        if child is None or rel["child_key"] not in child.columns:
            continue
        key = rel["child_key"]
        grouped = child.groupby(key)
        agg_frames = []

        num_cols = [c for c in child.select_dtypes(include=[np.number]).columns if c != key]
        if num_cols:
            num_agg = grouped[num_cols].agg(["mean", "std", "max"])
            num_agg.columns = [f"{rel['child']}__{c}_{stat}" for c, stat in num_agg.columns]
            agg_frames.append(num_agg)

        cat_cols = [c for c in categorical_columns(child) if c != key]
        for c in cat_cols:
            agg_frames.append(grouped[c].nunique().rename(f"{rel['child']}__{c}_nunique").to_frame())

        agg_frames.append(grouped.size().rename(f"{rel['child']}__row_count").to_frame())

        child_features = pd.concat(agg_frames, axis=1)
        feature_df = feature_df.merge(
            child_features, how="left", left_on=rel["parent_key"], right_index=True
        )
    return feature_df


def compute_separation_scores(feature_df, y):
    """Quanto cada coluna separa as classes do alvo, de 0 a 1:
      - numérica   -> |AUC - 0,5| * 2
      - categórica -> V de Cramér"""
    mask = y.notna()
    y_valid = y[mask]
    scores = {}
    for col in feature_df.columns:
        series = feature_df.loc[mask, col]
        if pd.api.types.is_numeric_dtype(series):
            valid = series.notna()
            if valid.sum() < 10 or series[valid].nunique() < 2 or y_valid[valid].nunique() < 2:
                continue
            try:
                auc = roc_auc_score(y_valid[valid], series[valid])
                scores[col] = abs(auc - 0.5) * 2
            except ValueError:
                continue
        else:
            if series.nunique(dropna=True) < 2:
                continue
            try:
                ct = pd.crosstab(series, y_valid)
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                chi2, _, _, _ = stats.chi2_contingency(ct)
                n = ct.values.sum()
                r, k = ct.shape
                cramers_v = np.sqrt((chi2 / n) / min(k - 1, r - 1))
                scores[col] = cramers_v
            except (ValueError, ZeroDivisionError):
                continue
    return pd.Series(scores, dtype=float).sort_values(ascending=False)


def flag_leakage_candidates(scores, config):
    """Marca como suspeita de vazamento a variável cuja pontuação é outlier
    em relação às demais (z-score robusto por mediana/MAD)."""
    if len(scores) < 3:
        return pd.Series(dtype=float)
    median = scores.median()
    mad = stats.median_abs_deviation(scores, scale="normal")
    z = pd.Series(0.0, index=scores.index) if mad == 0 else (scores - median) / mad
    return scores[z > config["leakage_zscore_threshold"]]


def feature_target_relationship(dfs, config, output_dir, run_name):
    header("STEP 5: FEATURE VS TARGET RELATIONSHIP & LEAKAGE DETECTION", 1)
    y = resolve_target(dfs, config)
    if y is None:
        print("Target not resolved; skipping.")
        return None

    feature_df = build_feature_table(dfs, config)
    y = y.reindex(feature_df.index)

    # A coluna de origem do alvo não é variável.
    target_source_col = config["target"]["column"]
    # Identificadores (chaves candidatas) separam perfeitamente por construção.
    base_keys = {c for k in find_candidate_keys(feature_df) for c in k}
    exclude_cols = base_keys | {target_source_col}
    scorable = feature_df.drop(columns=[c for c in exclude_cols if c in feature_df.columns])

    scores = compute_separation_scores(scorable, y)
    if scores.empty:
        print("No features could be scored.")
        return feature_df

    print(f"(Excluded from scoring as non-features: identifier column(s) "
          f"{sorted(base_keys) or 'none'} and the target's own source column "
          f"'{target_source_col}'.)\n")
    print("Feature separation strength, ranked (numeric: rescaled |AUC-0.5|; "
          "categorical: Cramer's V) — higher means the feature more strongly "
          "distinguishes the two target classes:\n")
    print(scores.to_string())

    leaks = flag_leakage_candidates(scores, config)
    header("Potential leakage candidates (statistical outliers in separation score)", 2)
    if leaks.empty:
        print("None flagged.")
    else:
        for col, score in leaks.items():
            print(f"  {col}  (score={score:.3f})")
        print("\n  These features separate the target unusually well relative to the rest "
              "of the feature set. That pattern typically means the field is only populated, "
              "or only takes its observed value, as a *consequence* of the outcome already "
              "having happened (e.g. a status-change date, a cancellation reason, or a "
              "retention-offer outcome) — not because it was a genuine predictor available "
              "before the outcome occurred. Confirm each flagged field is actually knowable "
              "at prediction time before using it in a model.")

    top = scores.head(25).sort_values()
    fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(top))))
    colors = ["#C44E52" if col in leaks.index else "#4C72B0" for col in top.index]
    top.plot.barh(ax=ax, color=colors)
    ax.set_xlabel("separation score", fontsize=9)
    if not leaks.empty:
        ax.text(0.99, 0.02, "red = flagged leakage candidate", transform=ax.transAxes,
                ha="right", fontsize=8, color="#C44E52")
    save_fig(fig, output_dir, "step5_feature_target_relationship.png",
             run_name, "Step 5 — feature separation strength (top 25)")
    return feature_df


# ============================================================================
# PASSO 6: ANÁLISE MULTIVARIADA
# ============================================================================
def multivariate_analysis(feature_df, config, output_dir, run_name):
    header("STEP 6: MULTIVARIATE ANALYSIS (CORRELATION)", 1)
    num_df = feature_df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        print("Not enough numeric columns for a correlation matrix.")
        return
    corr = num_df.corr()
    threshold = config["correlation_threshold"]
    pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .rename("correlation")
        .reset_index()
    )
    pairs.columns = ["feature_a", "feature_b", "correlation"]
    strong = pairs[pairs["correlation"].abs() >= threshold].sort_values(
        "correlation", key=lambda s: s.abs(), ascending=False
    )
    print(f"Feature pairs with |correlation| >= {threshold} "
          f"(only strong pairs are shown to keep this readable):\n")
    print("None found." if strong.empty else strong.to_string(index=False))

    # Tamanho da figura proporcional ao número de colunas.
    n = corr.shape[0]
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * n), max(5, 0.35 * n)))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
    ax.set_yticklabels(corr.columns, fontsize=6)
    fig.colorbar(im, ax=ax, label="correlation", shrink=0.8)
    save_fig(fig, output_dir, "step6_multivariate_analysis.png",
             run_name, f"Step 6 — correlation matrix (|r| >= {threshold} flagged)")


# ============================================================================
# PASSO 7: INTEGRIDADE DOS JOINS
# ============================================================================
def join_integrity_checks(dfs, config, output_dir, run_name):
    header("STEP 7: JOIN INTEGRITY CHECKS", 1)
    rel_labels, match_rates, orphan_counts, unmatched_counts = [], [], [], []
    for rel in config["relationships"]:
        child, parent = dfs.get(rel["child"]), dfs.get(rel["parent"])
        if child is None or parent is None:
            continue
        ck, pk = rel["child_key"], rel["parent_key"]
        header(f"{rel['child']}.{ck}  ->  {rel['parent']}.{pk}", 2)

        child_keys = set(child[ck].dropna())
        parent_keys = set(parent[pk].dropna())
        orphaned_children = child_keys - parent_keys
        unmatched_parents = parent_keys - child_keys

        print(f"  Child rows: {len(child):,} | distinct child keys: {len(child_keys):,}")
        print(f"  Parent rows: {len(parent):,} | distinct parent keys: {len(parent_keys):,}")
        print(f"  Orphaned foreign keys (in child, missing from parent): {len(orphaned_children):,}")
        print(f"  Parent keys with no matching child row: {len(unmatched_parents):,}")
        match_rate = 100 * (len(child_keys) - len(orphaned_children)) / max(len(child_keys), 1)
        print(f"  Child-side match rate: {match_rate:.2f}%")

        # Simula o join para detectar duplicação de linhas (chave pai não única).
        merged = parent.merge(child, how="inner", left_on=pk, right_on=ck, suffixes=("_parent", "_child"))
        print(f"  Simulated inner-join row count: {len(merged):,} (child table alone has {len(child):,} rows)")
        if len(merged) > len(child):
            print(f"  [FLAG] Join produced more rows than the child table alone — indicates "
                  f"unexpected fan-out (duplicate keys on the parent side).")

        rel_labels.append(f"{rel['child']}\n->{rel['parent']}")
        match_rates.append(match_rate)
        orphan_counts.append(len(orphaned_children))
        unmatched_counts.append(len(unmatched_parents))

    if not rel_labels:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5 * len(rel_labels) + 2, 4))
    ax1.bar(rel_labels, match_rates, color="#4C72B0")
    ax1.set_ylabel("child-side match rate (%)")
    ax1.set_ylim(0, 100)
    for i, v in enumerate(match_rates):
        ax1.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    x = np.arange(len(rel_labels))
    width = 0.35
    ax2.bar(x - width / 2, orphan_counts, width, label="orphaned child keys", color="#C44E52")
    ax2.bar(x + width / 2, unmatched_counts, width, label="unmatched parent keys", color="#8172B2")
    ax2.set_xticks(x)
    ax2.set_xticklabels(rel_labels)
    ax2.set_ylabel("count")
    ax2.legend(fontsize=8)

    save_fig(fig, output_dir, "step7_join_integrity.png",
             run_name, "Step 7 — join match rate & key mismatches")


# ============================================================================
# EXECUÇÃO PRINCIPAL
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Análise exploratória genérica guiada por YAML")
    parser.add_argument("config", help="Arquivo YAML de configuração")
    parser.add_argument("--source", default="./",
                         help="Pasta onde estão os CSVs")
    parser.add_argument("--name", default="eda_output",
                         help="Nome da execução e pasta de saída "
                              "(<name>/eda_report.txt e os gráficos).")
    args = parser.parse_args()

    config = load_config(args.config)
    base_path = args.source
    run_name = args.name

    output_dir = run_name
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "eda_report.txt")

    step_labels = [
        "Load data", "Round metric columns", "Structural overview",
        "Granularity detection", "Data quality checks",
        "Univariate analysis", "Target analysis", "Feature vs. target relationship",
        "Multivariate analysis", "Join integrity checks",
    ]

    real_stdout = sys.stdout
    with contextlib.ExitStack() as stack:
        if DEBUG_MODE:
            # Saída direto no terminal, sem barra de progresso.
            progress = None
        else:
            # print() vai para o relatório; o terminal mostra só a barra de progresso.
            report_file = stack.enter_context(open(report_path, "w"))
            sys.stdout = report_file
            stack.callback(lambda: setattr(sys, "stdout", real_stdout))

            progress = stack.enter_context(Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                console=_progress_console,
                # Sem isso o rich captura o stdout e o relatório sai vazio.
                redirect_stdout=False,
                redirect_stderr=False,
            ))
            task = progress.add_task("EDA", total=len(step_labels))

        def advance(label):
            if progress is not None:
                progress.update(task, description=label)
                progress.advance(task)
            elif DEBUG_MODE:
                print(f"[step done] {label}")

        header(f"EDA REPORT — {run_name}", 1)

        header("LOADING DATA", 1)
        dfs, dfs_raw = load_tables(config, base_path)
        if not dfs:
            print("No tables could be loaded. Check the 'file' values under 'tables' in the YAML config.")
            sys.exit(1)
        for name, df in dfs.items():
            print(f"Loaded {name}: {df.shape[0]:,} rows x {df.shape[1]} cols "
                  f"from {config['tables'][name]['file']}")
        advance("Load data")

        round_metric_columns(dfs, config)
        advance("Round metric columns")

        structural_overview(dfs, config, output_dir, run_name)
        advance("Structural overview")

        detect_granularity(dfs, config)
        advance("Granularity detection")

        header("STEP 2: DATA QUALITY CHECKS", 1)
        null_pct_discrepancy_check(dfs, dfs_raw)
        duplicate_checks(dfs, config)
        categorical_checks(dfs, config, output_dir, run_name)
        numeric_checks(dfs, config, output_dir, run_name)
        date_sequence_checks(dfs, config)
        advance("Data quality checks")

        univariate_analysis(dfs)
        advance("Univariate analysis")

        target_analysis(dfs, config, output_dir, run_name)
        advance("Target analysis")

        feature_df = feature_target_relationship(dfs, config, output_dir, run_name)
        advance("Feature vs. target relationship")

        if feature_df is not None:
            multivariate_analysis(feature_df, config, output_dir, run_name)
        advance("Multivariate analysis")

        join_integrity_checks(dfs, config, output_dir, run_name)
        advance("Join integrity checks")

        header("EDA COMPLETE", 1)

    if DEBUG_MODE:
        print(f"\nDEBUG_MODE is on — skipped the report file and the rich progress bar. "
              f"Charts (if any) were still written to {output_dir}/.")
    else:
        _progress_console.print(f"\n[bold green]Done.[/bold green] Report written to {report_path}")


if __name__ == "__main__":
    main()
