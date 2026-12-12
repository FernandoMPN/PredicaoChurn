"""Como utilizar a ferramenta: passo a passo das páginas."""

import streamlit as st

from core.paths import CONTENT_DIR

st.title("🧭 Como utilizar a ferramenta")
st.markdown((CONTENT_DIR / "how_to.md").read_text(encoding="utf-8"))
