"""Comparação entre duas execuções salvas (ex.: padrão x ajustado)."""

import json

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from core.format import METRIC_LABELS, fmt_metric
from core.models_data import load_configs
from models import registry

configs = load_configs()
run_name = configs.model["run_name"]
app = configs.app

CPI_NAMES = {"majority": "CPI (maioria)", "unanimity": "CPI (unanimidade)", "proba_mean": "CPI (média das probabilidades)"}
MAIN_METRICS = ["accuracy", "f1", "roc_auc"]

st.title("⚖️ Comparação de execuções")
st.caption(
    "Compara duas execuções salvas pelas métricas no conjunto de teste."
)

saved = [s for s in registry.list_saved(run_name, app) if s.get("has_results")]
if len(saved) < 2:
    st.info("São necessárias pelo menos duas execuções salvas com resultados. Rode a busca em grade "
            "na página de configuração (ou `python -m models.tune` no terminal).")
    st.page_link("views/model_config.py", label="Ir para a Configuração dos modelos", icon="⚙️")
    st.stop()

by_folder = {s["folder"].name: s for s in saved}
folders = list(by_folder)


def default_index(kind: str, fallback: int) -> int:
    return next((i for i, f in enumerate(folders) if by_folder[f].get("kind") == kind), fallback)


label = lambda f: f"{by_folder[f]['name']} ({f})"  # noqa: E731
c1, c2 = st.columns(2)
a = c1.selectbox("Execução A", folders, index=default_index("baseline", 1), format_func=label)
b = c2.selectbox("Execução B", folders, index=default_index("tuned", 0), format_func=label)
meta_a, meta_b = by_folder[a], by_folder[b]


def fmt_ratio(split: dict) -> str:
    test = (split.get("ratios") or {}).get("test")
    return "?" if test is None else f"{100 * test:.0f}%"


def metrics_of(folder) -> dict:
    with open(folder / "manifest.json", encoding="utf-8") as f:
        return json.load(f)["metrics"]


ma, mb = metrics_of(meta_a["folder"]), metrics_of(meta_b["folder"])


def split_of(folder, m: dict) -> dict:
    """Divisão usada na execução: estratégia, frações, semente e tamanhos."""
    split = dict(m.get("split", {}))
    config_path = folder / "model-config.yaml"
    if "ratios" not in split and config_path.exists():  # execuções antigas
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        split["strategy"] = cfg.get("split_strategy", "random")
        split["ratios"] = cfg.get("train_test_split")
    return {k: split.get(k) for k in ("strategy", "ratios", "seed", "train", "test")}


sa, sb = split_of(meta_a["folder"], ma), split_of(meta_b["folder"], mb)
known = [k for k in sa if sa[k] is not None and sb[k] is not None]
if any(sa[k] != sb[k] for k in known):
    st.warning(
        f"As execuções usaram divisões diferentes (A: teste {fmt_ratio(sa)}, {sa['test']} clientes; "
        f"B: teste {fmt_ratio(sb)}, {sb['test']} clientes). As métricas vêm de conjuntos de teste "
        "diferentes e a comparação não é direta."
    )
elif len(known) < len(sa):
    st.info("Frações e tamanhos da divisão coincidem, mas a semente não foi registrada em pelo menos uma das execuções (salvas antes dessa versão).")
else:
    st.success(f"Mesmo conjunto de teste nas duas execuções ({sa['test']} clientes, semente {sa['seed']}).")
methods = [(n, v["label"]) for n, v in ma["models"].items() if n in mb["models"]]


def metric(m: dict, method: str, key: str):
    group = m["cpi"] if method in CPI_NAMES else m["models"]
    value = group.get(method, {}).get(key)
    return float("nan") if value is None else float(value)


def delta(value) -> str:
    return "n/d" if value != value else f"{value:+.3f}".replace(".", ",")


st.markdown(f"**A:** {meta_a['name']}. {meta_a.get('description', '')}  \n**B:** {meta_b['name']}. {meta_b.get('description', '')}")

# --- Tabela no teste ---------------------------------------------------------
st.subheader("Resultados no conjunto de teste")
rows = []
for method, name in methods + list(CPI_NAMES.items()):
    row = {"Método": name}
    for key in MAIN_METRICS:
        va, vb = metric(ma, method, key), metric(mb, method, key)
        row[f"{METRIC_LABELS[key]} A"] = fmt_metric(va)
        row[f"{METRIC_LABELS[key]} B"] = fmt_metric(vb)
        row[f"Δ {METRIC_LABELS[key]}"] = delta(vb - va)
    rows.append(row)
def delta_color(text: str) -> str:
    """Verde quando B melhorou, vermelho quando piorou."""
    if text.startswith("+") and text.strip("+0,"):
        return "background-color: rgba(46, 125, 50, 0.35)"
    if text.startswith("-") and text.strip("-0,"):
        return "background-color: rgba(198, 40, 40, 0.35)"
    return ""


table = pd.DataFrame(rows)
delta_cols = [c for c in table.columns if c.startswith("Δ")]
st.dataframe(table.style.map(delta_color, subset=delta_cols), hide_index=True, width="stretch")
st.caption("Δ = B menos A. Verde: B foi melhor; vermelho: B foi pior.")

# --- Gráfico -----------------------------------------------------------------
key = st.selectbox("Métrica do gráfico", list(METRIC_LABELS), index=list(METRIC_LABELS).index("f1"),
                   format_func=METRIC_LABELS.get)
chart_rows = [
    {"Método": name, "Execução": run, "valor": metric(m, method, key)}
    for method, name in methods + list(CPI_NAMES.items())
    for run, m in (("A: " + meta_a["name"], ma), ("B: " + meta_b["name"], mb))
]
chart = alt.Chart(pd.DataFrame(chart_rows).dropna()).mark_bar().encode(
    y=alt.Y("Método:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=240)),
    yOffset="Execução:N",
    x=alt.X("valor:Q", title=METRIC_LABELS[key], scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Execução:N", title=None, legend=alt.Legend(orient="bottom", labelLimit=300)),
    tooltip=["Método", "Execução", alt.Tooltip("valor:Q", format=".3f")],
)
st.altair_chart(chart.properties(height=460), width="stretch")

# --- Validação cruzada -------------------------------------------------------
if "cv" in ma and "cv" in mb:
    st.subheader("Validação cruzada no treino")
    st.caption(
        "Como no artigo, a acurácia aparece de duas formas: a média da validação cruzada no treino "
        "(com o desvio padrão entre os folds) e a acurácia no teste, medida uma única vez."
    )

    def cv_text(m: dict, method: str, k: str) -> str:
        s = m["cv"][method][k]
        return f"{s['mean']:.3f} ± {s['std']:.3f}".replace(".", ",")

    st.dataframe(
        pd.DataFrame([
            {
                "Modelo": name,
                "Acurácia CV A": cv_text(ma, method, "accuracy"),
                "Acurácia teste A": fmt_metric(metric(ma, method, "accuracy")),
                "Acurácia CV B": cv_text(mb, method, "accuracy"),
                "Acurácia teste B": fmt_metric(metric(mb, method, "accuracy")),
                "F1 CV A": cv_text(ma, method, "f1"),
                "F1 CV B": cv_text(mb, method, "f1"),
            }
            for method, name in methods
        ]),
        hide_index=True,
        width="stretch",
    )

# --- Parâmetros escolhidos ---------------------------------------------------
for meta in (meta_a, meta_b):
    tuning = meta.get("tuning")
    if not tuning:
        continue
    st.subheader(f"Parâmetros escolhidos em {meta['name']}")
    st.dataframe(
        pd.DataFrame([
            {
                "Modelo": dict(methods).get(model, model),
                "Melhores parâmetros": ", ".join(f"{k} = {v}" for k, v in t["best_params"].items()),
                f"Melhor {t['scoring']} (CV)": fmt_metric(t["best_cv_score"]),
                "Combinações testadas": t["combinations"],
                "Tempo (s)": t["seconds"],
            }
            for model, t in tuning.items()
        ]),
        hide_index=True,
        width="stretch",
    )
    with st.expander("Ver as grades de busca"):
        for model, t in tuning.items():
            st.markdown(f"**{dict(methods).get(model, model)}**: " + "; ".join(f"{k}: {v}" for k, v in t["grid"].items()))
