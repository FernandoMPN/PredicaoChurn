"""
Ponto de entrada do app. Rodar a partir da raiz do projeto:

    streamlit run app/main.py

Para adicionar uma página, crie o arquivo em app/views/ e inclua em PAGES.
"""

import streamlit as st

st.set_page_config(
    page_title="Churn de clientes (Telco)",
    page_icon="📉",
    layout="wide",
)

PAGES = {
    "Projeto": [
        st.Page("views/intro.py", title="Introdução", icon="📉", default=True),
        st.Page("views/how_to.py", title="Como utilizar a ferramenta", icon="🧭"),
    ],
    "Dados": [
        st.Page("views/about_data.py", title="Sobre os dados", icon="🗂️"),
        st.Page("views/eda.py", title="Análise exploratória", icon="📊"),
    ],
    "Modelos": [
        st.Page("views/model_config.py", title="Configuração dos modelos", icon="⚙️"),
        st.Page("views/models.py", title="Resultados dos modelos", icon="🤖"),
        st.Page("views/cpi.py", title="CPI", icon="🗳️"),
        st.Page("views/compare.py", title="Comparação de execuções", icon="⚖️"),
        st.Page("views/simulation.py", title="Simulação de cliente", icon="🧪"),
    ],
}

st.navigation(PAGES).run()

# Rodapé no fim de todas as páginas.
st.divider()
st.caption(
    "**Projeto Prático de Aprendizado de Máquina com Streamlit**  \n"
    "Aluno: **Fernando Morgado Pires Neto**  \n"
    "2COP507 · Reconhecimento de Padrões  \n"
    "Prof. Bruno B. Zarpelão / Prof. Sylvio Barbon Jr."
)
