"""Sobre os dados: origem do dataset e significado de cada coluna."""

import pandas as pd
import streamlit as st
import yaml

from core.format import fmt_int, fmt_pct
from core.models_data import load_configs, load_raw_base_table
from core.paths import CONTENT_DIR

MAX_SHOWN = 4  # quantos valores listar nas colunas categóricas


@st.cache_data
def get_raw_table():
    return load_raw_base_table(load_configs())


configs = load_configs()
raw = get_raw_table()
target = configs.data["target"]
dictionary = yaml.safe_load((CONTENT_DIR / "data_dictionary.yaml").read_text(encoding="utf-8"))

st.title("🗂️ Sobre os dados")

st.markdown(
    "O projeto usa o **Telco Customer Churn**, um dataset público de exemplo da IBM, "
    "disponível no repositório [IBM/telco-customer-churn-on-icp4d]"
    "(https://github.com/IBM/telco-customer-churn-on-icp4d) e também no Kaggle. "
    "Ele descreve os clientes de uma operadora fictícia de telefonia e internet: "
    "cada linha é um cliente, com o perfil, os serviços contratados, os dados da conta "
    "e se ele cancelou o serviço no último mês."
)

positive = raw[target["column"]].isin(target["positive_values"])
c1, c2, c3 = st.columns(3)
c1.metric("Clientes", fmt_int(len(raw)))
c2.metric("Colunas", fmt_int(raw.shape[1]))
c3.metric("Taxa de churn", fmt_pct(100 * positive.mean()))


def summary(col: str) -> str:
    s = raw[col]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
        return f"{s.min():g} a {s.max():g}".replace(".", ",")
    values = [str(v) for v in s.dropna().unique()]
    shown = ", ".join(values[:MAX_SHOWN])
    return shown + (f" (+{len(values) - MAX_SHOWN})" if len(values) > MAX_SHOWN else "")


rows = [
    {
        "Grupo": dictionary.get(col, {}).get("grupo", ""),
        "Coluna": col,
        "Descrição": dictionary.get(col, {}).get("descricao", ""),
        "Tipo": "numérica" if pd.api.types.is_numeric_dtype(raw[col]) and raw[col].nunique() > 10 else "categórica",
        "Valores": summary(col),
    }
    for col in raw.columns
]

st.subheader("Dicionário de variáveis")
st.table(pd.DataFrame(rows).set_index("Coluna"))  # st.table quebra o texto longo

st.subheader("Como os dados são preparados para os modelos")
st.markdown(
    "- Os 11 valores em branco de **TotalCharges** (clientes recém chegados) viram 0.\n"
    "- Respostas como *No internet service* e *No phone service* viram *No*, já que "
    "a informação já está em InternetService e PhoneService.\n"
    "- Colunas de sim ou não viram 0 e 1; **InternetService**, **Contract** e "
    "**PaymentMethod** recebem one-hot.\n"
    "- Duas variáveis novas: **n_services** (quantos serviços o cliente usa) e "
    "**auto_payment** (se o pagamento é automático).\n"
    "- **customerID** fica de fora dos modelos.\n\n"
    "As regras ficam em `configs/data-config.yaml`. Os detalhes da análise que levou a "
    "elas estão na página de análise exploratória."
)

with st.expander("Ver as primeiras linhas"):
    st.dataframe(raw.head(20), hide_index=True, width="stretch")
