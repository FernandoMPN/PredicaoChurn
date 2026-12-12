"""CPI: média dos votos binários dos modelos (CPI = 1/N Σ vᵢ)."""

from __future__ import annotations

import pandas as pd

from .common import ModelProvider


def cpi_table(providers: dict[str, ModelProvider], X: pd.DataFrame) -> pd.DataFrame:
    """Probabilidade e voto de cada modelo, o CPI (média dos votos) e a
    variante com a média das probabilidades. Uma linha por cliente."""
    out = pd.DataFrame(index=X.index)
    for name, provider in providers.items():
        proba = provider.predict_proba(X)
        out[f"proba_{name}"] = proba
        out[f"vote_{name}"] = (proba >= provider.threshold).astype(int)
    votes = [f"vote_{n}" for n in providers]
    probas = [f"proba_{n}" for n in providers]
    out["cpi"] = out[votes].mean(axis=1)
    out["cpi_proba"] = out[probas].mean(axis=1)
    return out


def cpi_decisions(cpi: pd.Series, majority: float = 0.5) -> pd.DataFrame:
    """Critérios de decisão sobre o CPI: maioria (CPI >= majority) e
    unanimidade (todos os modelos votam churn, CPI = 1)."""
    return pd.DataFrame({
        "majority": (cpi >= majority).astype(int),
        "unanimity": (cpi >= 1.0).astype(int),
    }, index=cpi.index)
