"""CPI: combinação dos votos dos modelos, comparada com os modelos individuais."""

import math

import altair as alt
import pandas as pd
import streamlit as st

from core.charts import CHURN_RED, CLASS_COLORS, LABEL_STYLE, NO_CHURN_BLUE, roc_chart
from core.format import fmt_metric, METRIC_LABELS, fmt_int, fmt_num, fmt_pct
from core.models_data import TRAIN_COMMAND, load_configs, load_saved_run, run_dir


@st.cache_resource
def get_run(mtime):
    return load_saved_run(load_configs())


configs = load_configs()
manifest_path = run_dir(configs) / "manifest.json"

st.title("🗳️ CPI: votação entre os modelos")

if not manifest_path.exists():
    st.error("Nenhum modelo treinado encontrado. Treine a partir da raiz do projeto:")
    st.code(TRAIN_COMMAND, language="bash")
    st.stop()

run = get_run(manifest_path.stat().st_mtime)
metrics = run.manifest["metrics"]
test = run.test
target_col = configs.data["target"]["column"]
n_models = len(run.labels)
majority = run.config.get("cpi", {}).get("majority", 0.5)

st.markdown(
    "O CPI (Churn Probability Index) vem do algoritmo proposto por **Sanches, Possebom e "
    "Aylon (2025)**, em *Churn prediction for SaaS company with machine learning*. No artigo, "
    "os votos de vários modelos de bom desempenho são combinados com o mesmo peso para "
    "destacar os clientes de maior risco. Aqui a ideia é adaptada ao dataset Telco, com "
    f"{n_models} modelos. Execução atual: **{run.metadata['name']}**."
)
st.markdown(
    f"O **CPI** é a fração dos {n_models} modelos que votam churn para o cliente: "
    f"CPI = (1/{n_models}) × soma dos votos. Vai de 0 (nenhum modelo prevê churn) a 1 "
    "(todos preveem). O objetivo não é superar o melhor modelo, e sim **destacar os "
    "clientes em que modelos diferentes concordam**, onde a previsão é mais confiável. "
    "São usados dois critérios:"
)
st.markdown(
    f"- **Maioria**: churn quando CPI ≥ {fmt_num(majority, 1)} (pelo menos "
    f"{math.ceil(majority * n_models)} de {n_models} votos).\n"
    f"- **Unanimidade**: churn de alta confiança quando todos os {n_models} modelos votam churn (CPI = 1).\n"
    "- Como variante, a **média das probabilidades** dos modelos com limiar de 0,5."
)

cpi_m = metrics["cpi"]
best_name = max(metrics["models"], key=lambda n: metrics["models"][n]["f1"])
best = metrics["models"][best_name]

c1, c2, c3, c4 = st.columns(4)
c1.metric("F1 (maioria)", fmt_num(cpi_m["majority"]["f1"]),
          help=f"Melhor modelo individual: {best['label']} ({fmt_num(best['f1'])})")
c2.metric("Precisão (unanimidade)", fmt_pct(100 * cpi_m["unanimity"]["precision"]),
          help="Dos clientes em que todos votaram churn, quantos realmente cancelaram.")
c3.metric("Unanimidades", fmt_int(cpi_m["unanimity"]["positive_predictions"]),
          help=f"De {fmt_int(len(test))} clientes de teste.")
c4.metric("Churn com CPI = 0",
          fmt_pct(100 * test.loc[test["cpi"] == 0, target_col].mean()),
          help="Taxa de churn entre os clientes em que nenhum modelo votou churn (CPI = 0).")

st.divider()

# --- Comparação --------------------------------------------------------------
st.subheader("CPI x modelos individuais")
rows = [{"Método": m["label"], **{METRIC_LABELS[k]: m[k] for k in METRIC_LABELS},
         "Alertas de churn": m["positive_predictions"]} for m in metrics["models"].values()]
names = {"majority": "CPI (maioria)", "unanimity": "CPI (unanimidade)", "proba_mean": "CPI (média das probabilidades)"}
rows += [{"Método": names[k], **{METRIC_LABELS[mk]: m[mk] for mk in METRIC_LABELS},
          "Alertas de churn": m["positive_predictions"]} for k, m in cpi_m.items()]
table = pd.DataFrame(rows)
metric_cols = list(METRIC_LABELS.values())
# Texto já formatado: o st.dataframe mostra "None" em células vazias.
numeric = table[metric_cols].astype(float)
table[metric_cols] = numeric.map(fmt_metric)
is_best = numeric.eq(numeric.max())
st.dataframe(
    table.style.apply(lambda col: ["background-color: #2E7D3240" if b else "" for b in is_best[col.name]],
                      subset=metric_cols),
    hide_index=True,
    width="stretch",
)
st.caption(
    "Na unanimidade, ROC AUC e PR AUC não se aplicam (é só um corte). Os escores do CPI "
    "por maioria são os próprios níveis de CPI. Alertas de churn: quantos clientes de teste "
    "o método marca como churn."
)

st.divider()

# --- Níveis de CPI -----------------------------------------------------------
st.subheader("O que acontece em cada nível de CPI")
test = test.assign(classe=test[target_col].map({1: "Churn", 0: "Não churn"}))
levels = test.groupby(["cpi", "classe"]).size().reset_index(name="clientes")
levels["votos"] = (levels["cpi"] * n_models).round().astype(int).astype(str) + f" de {n_models}"
rate = test.groupby("cpi")[target_col].agg(["mean", "size"]).reset_index()
rate["votos"] = (rate["cpi"] * n_models).round().astype(int).astype(str) + f" de {n_models}"
order = [f"{i} de {n_models}" for i in range(n_models + 1)]

left, right = st.columns(2)
with left:
    st.caption("Clientes de teste por número de votos de churn, separados pela classe real.")
    chart = alt.Chart(levels).mark_bar().encode(
        x=alt.X("votos:N", sort=order, title="Votos de churn", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("clientes:Q", title="Clientes", stack=True),
        color=alt.Color("classe:N", scale=CLASS_COLORS, title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["votos", "classe", "clientes"],
    )
    st.altair_chart(chart.properties(height=340), width="stretch")
with right:
    st.caption("Taxa real de churn em cada nível. Quanto mais modelos concordam, maior a taxa.")
    rate["rótulo"] = (100 * rate["mean"]).map(fmt_pct)
    bars = alt.Chart(rate).mark_bar(color=CHURN_RED).encode(
        x=alt.X("votos:N", sort=order, title="Votos de churn", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mean:Q", title="Taxa real de churn", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["votos", alt.Tooltip("mean:Q", title="taxa de churn", format=".1%"),
                 alt.Tooltip("size:Q", title="clientes")],
    )
    labels = bars.mark_text(dy=-8, **LABEL_STYLE).encode(text="rótulo:N")
    st.altair_chart((bars + labels).properties(height=340), width="stretch")

left, right = st.columns(2)
with left:
    st.caption("Precisão e recall ao exigir um número mínimo de votos para considerar churn.")
    rows = []
    for k in range(1, n_models + 1):
        flagged = test["cpi"] >= k / n_models - 1e-9
        tp = (flagged & (test[target_col] == 1)).sum()
        rows += [
            {"mínimo de votos": str(k), "métrica": "Precisão", "valor": tp / max(flagged.sum(), 1)},
            {"mínimo de votos": str(k), "métrica": "Recall", "valor": tp / max((test[target_col] == 1).sum(), 1)},
        ]
    pr = pd.DataFrame(rows)
    chart = alt.Chart(pr).mark_line(point=True).encode(
        x=alt.X("mínimo de votos:N", title="Mínimo de votos de churn", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("valor:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("métrica:N", scale=alt.Scale(range=[CHURN_RED, NO_CHURN_BLUE]), title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=["mínimo de votos", "métrica", alt.Tooltip("valor:Q", format=".1%")],
    )
    st.altair_chart(chart.properties(height=320), width="stretch")
with right:
    st.caption(f"Curvas ROC do CPI e do melhor modelo individual por F1 ({best['label']}).")
    scores = {
        "CPI (votos)": test["cpi"],
        "CPI (média das probabilidades)": test["cpi_proba"],
        best["label"]: test[f"proba_{best_name}"],
    }
    st.altair_chart(roc_chart(test[target_col], scores, height=320), width="stretch")
