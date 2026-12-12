"""Página de EDA: indicadores e ranking vêm do relatório do scripts/eda.py;
os gráficos são desenhados a partir dos dados, com a mesma configuração."""

import altair as alt
import pandas as pd
import streamlit as st

from core.eda_data import iqr_bounds, load_eda_data
from core.eda_report import parse_report
from core.charts import CHURN_RED, CLASS_COLORS, LABEL_STYLE, NO_CHURN_BLUE
from core.format import fmt_int, fmt_pct
from core.paths import CONTENT_DIR, DATA_DIR, EDA_CONFIG_FILE, EDA_REPORT_FILE, PROJECT_ROOT


st.title("📊 Análise exploratória dos dados")
st.caption(
    "Dataset IBM Telco Customer Churn. Resultados gerados por `scripts/eda.py` "
    "com a configuração `scripts/telco.yaml`."
)

if not EDA_REPORT_FILE.exists():
    st.error(
        f"Relatório de EDA não encontrado em `{EDA_REPORT_FILE.relative_to(PROJECT_ROOT)}`. "
        "Gere o relatório a partir da pasta `scripts/`:"
    )
    st.code("python eda.py telco.yaml --source ../data --name eda_report", language="bash")
    st.stop()


@st.cache_data
def load_summary(path, mtime):  # mtime renova o cache quando o relatório é regerado
    return parse_report(path)


@st.cache_data
def load_data(config_path, data_dir, mtime):
    return load_eda_data(config_path, data_dir)


summary = load_summary(EDA_REPORT_FILE, EDA_REPORT_FILE.stat().st_mtime)
data = load_data(EDA_CONFIG_FILE, DATA_DIR, EDA_CONFIG_FILE.stat().st_mtime)
df, target = data.df, data.target

# --- Indicadores -------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Clientes", fmt_int(summary.n_rows) if summary.n_rows else "n/d")
c2.metric("Colunas", summary.n_cols or "n/d")
c3.metric(
    "Taxa de churn",
    fmt_pct(summary.positive_rate) if summary.positive_rate is not None else "n/d",
    help=f"{fmt_int(summary.n_positive)} clientes cancelaram" if summary.n_positive else None,
)
c4.metric(
    "Valores nulos",
    sum(summary.coerced_nulls.values()),
    help=", ".join(f"{k}: {v}" for k, v in summary.coerced_nulls.items()) or None,
)
c5.metric("Suspeitas de vazamento", len(summary.leakage_candidates))

st.caption(f"Relatório gerado em {summary.generated_at:%d/%m/%Y %H:%M}.")

tab_insights, tab_charts, tab_ranking, tab_report = st.tabs(
    ["Principais achados", "Gráficos", "Variáveis × churn", "Relatório completo"]
)

with tab_insights:
    st.markdown((CONTENT_DIR / "eda_insights.md").read_text(encoding="utf-8"))

with tab_charts:
    # Alvo e força de separação
    left, right = st.columns(2)
    with left:
        st.subheader("Balanceamento do alvo")
        st.caption("Clientes que cancelaram e que ficaram.")
        balance = df[target].value_counts().rename_axis("classe").reset_index(name="clientes")
        balance["percentual"] = balance["clientes"] / balance["clientes"].sum()
        balance["rótulo"] = (100 * balance["percentual"]).map(fmt_pct)
        bars = alt.Chart(balance).mark_bar().encode(
            x=alt.X("classe:N", title=None, sort=["Não churn", "Churn"], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("clientes:Q", title="Clientes"),
            color=alt.Color("classe:N", scale=CLASS_COLORS, legend=None),
            tooltip=["classe", "clientes", alt.Tooltip("percentual:Q", format=".1%")],
        )
        labels = bars.mark_text(dy=-8, **LABEL_STYLE).encode(text="rótulo:N", color=alt.value(LABEL_STYLE["color"]))
        st.altair_chart((bars + labels).properties(height=440), width="stretch")

    with right:
        st.subheader("Força de separação das variáveis")
        st.caption("Quanto cada variável distingue churn de não churn (0 a 1).")
        if summary.separation.empty:
            st.info("Ranking não encontrado no relatório.")
        else:
            sep = summary.separation.copy()
            sep["suspeita"] = sep["variável"].isin(summary.leakage_candidates)
            chart = alt.Chart(sep).mark_bar().encode(
                x=alt.X("separação:Q", title="Separação"),
                y=alt.Y("variável:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                color=alt.condition("datum.suspeita", alt.value(CHURN_RED), alt.value(NO_CHURN_BLUE)),
                tooltip=["variável", alt.Tooltip("separação:Q", format=".3f")],
            )
            st.altair_chart(chart.properties(height=440), width="stretch")

    st.divider()

    # Categóricas
    st.subheader("Variáveis categóricas")
    default_cat = data.categorical.index("Contract") if "Contract" in data.categorical else 0
    cat = st.selectbox("Variável", data.categorical, index=default_cat, key="cat_var")
    counts = df.groupby([cat, target]).size().reset_index(name="clientes")
    rates = (
        df.groupby(cat)[target].apply(lambda s: (s == "Churn").mean()).reset_index(name="taxa de churn")
    )
    overall = (df[target] == "Churn").mean()
    left, right = st.columns(2)
    with left:
        st.caption("Contagem de clientes por categoria.")
        chart = alt.Chart(counts).mark_bar().encode(
            x=alt.X("clientes:Q", title="Clientes", stack=True),
            y=alt.Y(f"{cat}:N", title=None, sort="-x"),
            color=alt.Color(f"{target}:N", scale=CLASS_COLORS, title=None,
                            legend=alt.Legend(orient="bottom")),
            tooltip=[cat, target, "clientes"],
        )
        st.altair_chart(chart.properties(height=300), width="stretch")
    with right:
        st.caption(f"Taxa de churn por categoria. A linha marca a média geral ({fmt_pct(100 * overall)}).")
        bars = alt.Chart(rates).mark_bar(color=CHURN_RED).encode(
            x=alt.X("taxa de churn:Q", title="Taxa de churn", axis=alt.Axis(format="%")),
            y=alt.Y(f"{cat}:N", title=None, sort="-x"),
            tooltip=[cat, alt.Tooltip("taxa de churn:Q", format=".1%")],
        )
        rule = alt.Chart(pd.DataFrame({"média": [overall]})).mark_rule(
            strokeDash=[4, 4], color="gray"
        ).encode(x="média:Q")
        st.altair_chart((bars + rule).properties(height=300), width="stretch")

    st.divider()

    # Numéricas
    st.subheader("Variáveis numéricas")
    num = st.selectbox("Variável", data.numeric, key="num_var")
    values = df[[num, target]].dropna()
    lo, hi = iqr_bounds(values[num], data.iqr_multiplier)
    n_out = int(((values[num] < lo) | (values[num] > hi)).sum())
    st.caption(
        f"Distribuição por classe. Linhas tracejadas: limites de outlier pelo IQR "
        f"({fmt_int(n_out)} valores fora dos limites)."
    )
    hist = alt.Chart(values).mark_bar(opacity=0.85).encode(
        x=alt.X(f"{num}:Q", bin=alt.Bin(maxbins=30), title=num),
        y=alt.Y("count():Q", title="Clientes", stack=True),
        color=alt.Color(f"{target}:N", scale=CLASS_COLORS, title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=[target, "count():Q"],
    )
    bounds = pd.DataFrame({"limite": [b for b in (lo, hi) if values[num].min() <= b <= values[num].max()]})
    layers = hist
    if not bounds.empty:
        layers = hist + alt.Chart(bounds).mark_rule(strokeDash=[4, 4], color="gray").encode(x="limite:Q")
    st.altair_chart(layers.properties(height=320), width="stretch")

    st.divider()

    # Correlação e cardinalidade
    left, right = st.columns(2)
    with left:
        st.subheader("Correlação entre numéricas")
        st.caption("Correlação de Pearson.")
        corr = df[data.numeric].corr().reset_index().melt("index", var_name="var_b", value_name="r")
        corr = corr.rename(columns={"index": "var_a"})
        base = alt.Chart(corr).encode(
            x=alt.X("var_a:N", title=None, axis=alt.Axis(labelAngle=-30, labelOverlap=False)),
            y=alt.Y("var_b:N", title=None),
        )
        heat = base.mark_rect().encode(
            color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
                            title="r"),
            tooltip=["var_a", "var_b", alt.Tooltip("r:Q", format=".2f")],
        )
        text = base.mark_text().encode(
            text=alt.Text("r:Q", format=".2f"),
            color=alt.condition("abs(datum.r) > 0.6", alt.value("white"), alt.value("black")),
        )
        st.altair_chart((heat + text).properties(height=440), width="stretch")
    with right:
        st.subheader("Cardinalidade das colunas")
        st.caption("Valores distintos ÷ linhas. Perto de 1 indica identificador.")
        raw_cols = [c for c in df.columns if c != target]
        card = (df[raw_cols].nunique() / len(df)).reset_index(name="cardinalidade")
        card = card.rename(columns={"index": "coluna"})
        chart = alt.Chart(card).mark_bar(color=NO_CHURN_BLUE).encode(
            x=alt.X("cardinalidade:Q", title="Cardinalidade", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("coluna:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=["coluna", alt.Tooltip("cardinalidade:Q", format=".4f")],
        )
        st.altair_chart(chart.properties(height=440), width="stretch")

with tab_ranking:
    st.markdown(
        "Força com que cada variável separa clientes que cancelaram dos que ficaram "
        "(0 = nenhuma, 1 = perfeita). Numéricas: |AUC − 0,5| × 2; categóricas: V de Cramér."
    )
    if summary.separation.empty:
        st.info("Ranking não encontrado no relatório.")
    else:
        st.dataframe(
            summary.separation,
            hide_index=True,
            width="stretch",
            column_config={"separação": st.column_config.NumberColumn(format="%.3f")},
        )
    st.subheader("Correlações fortes entre variáveis numéricas")
    if summary.strong_correlations.empty:
        st.write("Nenhum par acima do limiar configurado.")
    else:
        st.dataframe(summary.strong_correlations, hide_index=True)
    if summary.leakage_candidates:
        st.warning("Suspeitas de vazamento: " + ", ".join(summary.leakage_candidates))
    else:
        st.success("Nenhuma variável foi marcada como suspeita de vazamento.")

with tab_report:
    report_text = EDA_REPORT_FILE.read_text(encoding="utf-8")
    st.download_button("Baixar relatório (.txt)", report_text, file_name="eda_report.txt")
    st.code(report_text, language=None)
