"""Gráficos Altair reutilizados pelas páginas de modelos e CPI."""

from __future__ import annotations

import altair as alt
import pandas as pd
from sklearn.metrics import roc_curve

CHURN_RED = "#C44E52"
NO_CHURN_BLUE = "#4C72B0"
# Rótulos sobre o fundo da página: cinza legível no tema claro e no escuro.
LABEL_STYLE = {"color": "#8C8C8C", "fontSize": 13, "fontWeight": "bold"}
CLASS_COLORS = alt.Scale(domain=["Não churn", "Churn"], range=[NO_CHURN_BLUE, CHURN_RED])


def roc_chart(y_true, scores: dict[str, pd.Series], height: int = 380) -> alt.Chart:
    """Curvas ROC sobrepostas, uma por série de escores, com a diagonal do acaso."""
    frames = []
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y_true, score)
        frames.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "modelo": name}))
    data = pd.concat(frames)
    lines = alt.Chart(data).mark_line().encode(
        x=alt.X("FPR:Q", title="Falsos positivos (FPR)"),
        y=alt.Y("TPR:Q", title="Recall (TPR)"),
        color=alt.Color("modelo:N", title=None, legend=alt.Legend(orient="bottom", columns=1, labelLimit=300)),
        tooltip=["modelo", alt.Tooltip("FPR:Q", format=".2f"), alt.Tooltip("TPR:Q", format=".2f")],
    )
    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[4, 4], color="gray"
    ).encode(x="x:Q", y="y:Q")
    return (diagonal + lines).properties(height=height)


def confusion_chart(cm: dict, height: int = 300) -> alt.Chart:
    """Matriz de confusão (real x previsto) com contagens."""
    data = pd.DataFrame([
        {"real": "Não churn", "previsto": "Não churn", "clientes": cm["tn"]},
        {"real": "Não churn", "previsto": "Churn", "clientes": cm["fp"]},
        {"real": "Churn", "previsto": "Não churn", "clientes": cm["fn"]},
        {"real": "Churn", "previsto": "Churn", "clientes": cm["tp"]},
    ])
    order = ["Não churn", "Churn"]
    base = alt.Chart(data).encode(
        x=alt.X("previsto:N", sort=order, title="Previsto", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("real:N", sort=order, title="Real"),
    )
    rect = base.mark_rect().encode(
        color=alt.Color("clientes:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["real", "previsto", "clientes"],
    )
    text = base.mark_text(fontSize=16).encode(
        text="clientes:Q",
        color=alt.condition(f"datum.clientes > {max(cm.values()) / 2}", alt.value("white"), alt.value("black")),
    )
    return (rect + text).properties(height=height)
