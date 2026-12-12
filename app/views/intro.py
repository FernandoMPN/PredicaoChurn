"""Introdução: o projeto, a motivação e o artigo de referência."""

import streamlit as st

from core.paths import CONTENT_DIR

st.title("📉 Previsão de churn com votação de modelos")
st.markdown((CONTENT_DIR / "intro.md").read_text(encoding="utf-8"))

