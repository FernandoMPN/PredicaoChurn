"""Simulação: o usuário descreve um cliente e vê o voto de cada modelo e o CPI.
O formulário é montado a partir das colunas da base bruta (sem nomes fixos)."""

import altair as alt
import pandas as pd
import streamlit as st

from core.charts import CHURN_RED, NO_CHURN_BLUE
from core.format import fmt_num, fmt_pct
from core.models_data import (
    TRAIN_COMMAND,
    load_configs,
    load_raw_base_table,
    load_saved_run,
    run_dir,
    score_rows,
)

MAX_CHOICES = 10  # numéricas com até 10 valores distintos viram lista de opções


@st.cache_resource
def get_run(mtime):
    return load_saved_run(load_configs())


@st.cache_data
def get_raw_table():
    return load_raw_base_table(load_configs())


configs = load_configs()
manifest_path = run_dir(configs) / "manifest.json"

st.title("🧪 Simulação de cliente")

if not manifest_path.exists():
    st.error("Nenhum modelo treinado encontrado. Treine a partir da raiz do projeto:")
    st.code(TRAIN_COMMAND, language="bash")
    st.stop()

run = get_run(manifest_path.stat().st_mtime)
raw = get_raw_table()
id_cols = configs.data.get("preprocessing", {}).get("id_columns", [])
target_col = configs.data["target"]["column"]
# Colunas calculadas (ex.: TotalCharges = tenure × MonthlyCharges) não entram no formulário.
computed = configs.data.get("simulation", {}).get("computed_columns", {})
fields = [c for c in raw.columns if c not in id_cols and c != target_col and c not in computed]
n_models = len(run.labels)
majority = run.config.get("cpi", {}).get("majority", 0.5)

st.caption(
    "Preencha as características do cliente ou carregue um cliente do conjunto de teste. "
    "O cliente passa pelo mesmo pré-processamento do treino e cada modelo dá o seu voto."
    + "".join(f" {col} é calculado como {' × '.join(parts)}." for col, parts in computed.items())
)


def is_choice(col: str) -> bool:
    s = raw[col]
    return not pd.api.types.is_numeric_dtype(s) or s.nunique() <= MAX_CHOICES


def choices(col: str) -> list:
    return sorted(raw[col].dropna().unique().tolist(), key=str)


def is_int(col: str) -> bool:
    return pd.api.types.is_integer_dtype(raw[col])


def as_input(col: str, value):
    """Valor no tipo do campo: int para colunas inteiras, float para as demais."""
    value = 0 if pd.isna(value) else value
    return int(round(value)) if is_int(col) else float(value)


def default_value(col: str):
    s = raw[col]
    return s.mode().iloc[0] if is_choice(col) else as_input(col, s.median())


for col in fields:
    st.session_state.setdefault(f"field_{col}", default_value(col))


def fill_from_customer():
    customer = st.session_state.get("customer")
    if not customer:
        return
    row = raw.loc[raw[id_cols[0]] == customer].iloc[0]
    for col in fields:
        value = row[col]
        st.session_state[f"field_{col}"] = value if is_choice(col) else as_input(col, value)


if id_cols:
    test_ids = run.test[id_cols[0]].tolist()
    real = dict(zip(run.test[id_cols[0]], run.test[target_col]))
    st.selectbox(
        "Carregar cliente do conjunto de teste (opcional)",
        [""] + test_ids,
        format_func=lambda c: "Escolha um cliente" if not c else f"{c} (real: {'churn' if real[c] else 'não churn'})",
        key="customer",
        on_change=fill_from_customer,
    )

with st.form("cliente"):
    cols = st.columns(3)
    for i, col in enumerate(fields):
        with cols[i % 3]:
            key = f"field_{col}"
            if is_choice(col):
                st.selectbox(col, choices(col), key=key)
            else:
                top = as_input(col, raw[col].max() * 2)
                st.number_input(col, min_value=as_input(col, 0), max_value=top, step=as_input(col, 1), key=key)
    submitted = st.form_submit_button("Calcular CPI", type="primary")

if submitted or "last_result" in st.session_state:
    if submitted:
        row = pd.DataFrame([{col: st.session_state[f"field_{col}"] for col in fields}])
        for col, parts in computed.items():
            row[col] = row[parts].prod(axis=1)
        for col in id_cols:
            row[col] = "simulado"
        st.session_state["last_result"] = score_rows(row, configs, run).iloc[0]
    result = st.session_state["last_result"]

    cpi = result["cpi"]
    votes = int(round(cpi * n_models))
    if cpi >= 1:
        verdict, show = "Risco alto: todos os modelos preveem churn.", st.error
    elif cpi >= majority:
        verdict, show = f"Risco moderado: a maioria ({votes} de {n_models}) prevê churn.", st.warning
    elif cpi > 0:
        verdict, show = f"Risco baixo: só {votes} de {n_models} modelos preveem churn.", st.info
    else:
        verdict, show = "Sem risco aparente: nenhum modelo prevê churn.", st.success

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("CPI", fmt_num(cpi, 2), help="Fração dos modelos que votam churn.")
    c2.metric("Votos de churn", f"{votes} de {n_models}")
    c3.metric("Média das probabilidades", fmt_pct(100 * result["cpi_proba"]))
    show(verdict)

    votes_df = pd.DataFrame([
        {
            "Modelo": label,
            "probabilidade": result[f"proba_{name}"],
            "Voto": "Churn" if result[f"vote_{name}"] else "Não churn",
        }
        for name, label in run.labels.items()
    ])
    threshold = run.config.get("threshold", 0.5)
    bars = alt.Chart(votes_df).mark_bar().encode(
        x=alt.X("probabilidade:Q", title="Probabilidade de churn", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("Modelo:N", title=None, sort="-x"),
        color=alt.Color("Voto:N", scale=alt.Scale(domain=["Não churn", "Churn"], range=[NO_CHURN_BLUE, CHURN_RED]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Modelo", alt.Tooltip("probabilidade:Q", format=".1%"), "Voto"],
    )
    rule = alt.Chart(pd.DataFrame({"limiar": [threshold]})).mark_rule(strokeDash=[4, 4], color="gray").encode(
        x="limiar:Q"
    )
    st.caption(f"Probabilidade de cada modelo. A linha tracejada é o limiar de voto ({fmt_pct(100 * threshold, 0)}).")
    st.altair_chart((bars + rule).properties(height=260), width="stretch")
