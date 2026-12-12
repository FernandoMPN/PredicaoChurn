"""Resultados de cada modelo no conjunto de teste."""

import altair as alt
import pandas as pd
import streamlit as st

from core.charts import CHURN_RED, LABEL_STYLE, NO_CHURN_BLUE, confusion_chart, roc_chart
from core.format import METRIC_LABELS, fmt_int, fmt_num, fmt_pct
from core.models_data import TRAIN_COMMAND, load_configs, load_saved_run, run_dir


@st.cache_resource
def get_run(mtime):  # mtime recarrega quando os modelos são treinados de novo
    return load_saved_run(load_configs())


configs = load_configs()
manifest_path = run_dir(configs) / "manifest.json"

st.title("🤖 Resultados dos modelos")

if not manifest_path.exists():
    st.error("Nenhum modelo treinado encontrado. Treine a partir da raiz do projeto:")
    st.code(TRAIN_COMMAND, language="bash")
    st.stop()

run = get_run(manifest_path.stat().st_mtime)
metrics = run.manifest["metrics"]
split = metrics["split"]
target_col = configs.data["target"]["column"]
y_test = run.test[target_col]

st.caption(
    f"Execução atual: **{run.metadata['name']}**. {len(run.labels)} algoritmos avaliados em {fmt_int(split['test'])} clientes de teste "
    f"({fmt_pct(100 * split['test_positive_rate'])} de churn), separados de forma estratificada. "
    f"Treino com {fmt_int(split['train'])} clientes. Limiar de decisão: "
    f"{fmt_num(run.config.get('threshold', 0.5), 1)}."
)

# --- Comparação geral --------------------------------------------------------
st.subheader("Comparação entre os modelos")
rows = []
for name, m in metrics["models"].items():
    rows.append({"Modelo": m["label"], **{METRIC_LABELS[k]: m[k] for k in METRIC_LABELS}})
table = pd.DataFrame(rows)
st.dataframe(
    table.style.highlight_max(subset=list(METRIC_LABELS.values()), color="#2E7D3240").format(
        {v: "{:.3f}" for v in METRIC_LABELS.values()}, decimal=","
    ),
    hide_index=True,
    width="stretch",
)
st.caption("Em destaque, o melhor valor de cada métrica.")

left, right = st.columns(2)
with left:
    metric_key = st.selectbox(
        "Métrica", list(METRIC_LABELS), index=3, format_func=METRIC_LABELS.get, key="cmp_metric"
    )
    long = table[["Modelo", METRIC_LABELS[metric_key]]].rename(columns={METRIC_LABELS[metric_key]: "valor"})
    bars = alt.Chart(long).mark_bar(color=NO_CHURN_BLUE).encode(
        x=alt.X("valor:Q", title=METRIC_LABELS[metric_key], scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Modelo:N", sort="-x", title=None),
        tooltip=["Modelo", alt.Tooltip("valor:Q", format=".3f")],
    )
    text = bars.mark_text(align="left", dx=4, **LABEL_STYLE).encode(text=alt.Text("valor:Q", format=".3f"))
    st.altair_chart((bars + text).properties(height=300), width="stretch")
with right:
    st.markdown("**Curvas ROC**")
    scores = {run.labels[n]: run.test[f"proba_{n}"] for n in run.labels}
    st.altair_chart(roc_chart(y_test, scores, height=420), width="stretch")

st.divider()

# --- Detalhe por modelo ------------------------------------------------------
st.subheader("Detalhe por modelo")
name = st.selectbox("Modelo", list(run.labels), format_func=run.labels.get, key="detail_model")
m = metrics["models"][name]

cols = st.columns(3)
for i, (key, label) in enumerate(METRIC_LABELS.items()):
    cols[i % 3].metric(label, fmt_num(m[key]))

left, right = st.columns(2)
with left:
    st.markdown("**Matriz de confusão**")
    cm = m["confusion_matrix"]
    st.altair_chart(confusion_chart(cm), width="stretch")
    st.caption(
        f"Dos {fmt_int(cm['tp'] + cm['fn'])} clientes que cancelaram, o modelo identificou "
        f"{fmt_int(cm['tp'])}. Dos {fmt_int(cm['tp'] + cm['fp'])} alertas de churn, "
        f"{fmt_int(cm['tp'])} estavam certos."
    )
with right:
    imp = None if run.importances is None else run.importances[run.importances["modelo"] == name]
    if imp is None or imp.empty:
        st.markdown("**Importância das variáveis**")
        st.info("Este modelo não fornece importância de variáveis (o kNN decide pelos vizinhos mais próximos).")
    else:
        kind = imp["tipo"].iloc[0]
        top = imp.assign(magnitude=imp["valor"].abs()).nlargest(15, "magnitude")
        if kind == "coeficiente":
            st.markdown("**Coeficientes (15 maiores em módulo)**")
            st.caption("Com variáveis padronizadas. Positivo aumenta a chance de churn; negativo diminui.")
            color = alt.condition("datum.valor > 0", alt.value(CHURN_RED), alt.value(NO_CHURN_BLUE))
        else:
            st.markdown("**Importância das variáveis (15 maiores)**")
            st.caption("Quanto cada variável contribui para as divisões das árvores.")
            color = alt.value(NO_CHURN_BLUE)
        chart = alt.Chart(top).mark_bar().encode(
            x=alt.X("valor:Q", title=kind.capitalize()),
            y=alt.Y("variável:N", sort=alt.EncodingSortField("magnitude", order="descending"), title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=260)),
            color=color,
            tooltip=["variável", alt.Tooltip("valor:Q", format=".3f")],
        )
        st.altair_chart(chart.properties(height=360), width="stretch")
