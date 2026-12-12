"""Leitura do relatório gerado pelo scripts/eda.py (eda_report.txt)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd


@dataclass
class EdaSummary:
    n_rows: int | None = None
    n_cols: int | None = None
    positive_rate: float | None = None
    n_positive: int | None = None
    coerced_nulls: dict[str, int] = field(default_factory=dict)
    full_row_duplicates: int | None = None
    leakage_candidates: list[str] = field(default_factory=list)
    strong_correlations: pd.DataFrame = field(default_factory=pd.DataFrame)
    separation: pd.DataFrame = field(default_factory=pd.DataFrame)
    generated_at: datetime | None = None


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def _section(text: str, start: str, end_pattern: str) -> str:
    """Trecho entre `start` e a próxima linha que casa com end_pattern."""
    i = text.find(start)
    if i < 0:
        return ""
    rest = text[i + len(start):]
    m = re.search(end_pattern, rest, flags=re.MULTILINE)
    return rest[: m.start()] if m else rest


def parse_report(path: Path) -> EdaSummary:
    text = path.read_text(encoding="utf-8")
    s = EdaSummary(generated_at=datetime.fromtimestamp(path.stat().st_mtime))

    if m := re.search(r"Shape: ([\d,]+) rows x (\d+) columns", text):
        s.n_rows, s.n_cols = _int(m.group(1)), int(m.group(2))
    if m := re.search(r"Positive rate: ([\d,]+) / [\d,]+ = ([\d.]+)%", text):
        s.n_positive, s.positive_rate = _int(m.group(1)), float(m.group(2))
    if m := re.search(r"Full-row duplicates: ([\d,]+)", text):
        s.full_row_duplicates = _int(m.group(1))

    for col, n in re.findall(r"^\s+(\S+): \S+ -> \S+\s+\[FLAG\] ([\d,]+) value", text, flags=re.MULTILINE):
        s.coerced_nulls[col] = _int(n)

    leak = _section(text, "Potential leakage candidates", r"^\s+\[chart\]")
    s.leakage_candidates = re.findall(r"^\s+(\S+)\s+\(score=", leak, flags=re.MULTILINE)

    ranking = _section(text, "Feature separation strength", r"^-{10,}")
    rows = re.findall(r"^(\S+)\s+([\d.]+)\s*$", ranking, flags=re.MULTILINE)
    s.separation = pd.DataFrame(
        [(name, float(score)) for name, score in rows], columns=["variável", "separação"]
    )

    corr = _section(text, "Feature pairs with |correlation|", r"^\s+\[chart\]")
    pairs = re.findall(r"^\s*(\S+)\s+(\S+)\s+(-?[\d.]+)\s*$", corr, flags=re.MULTILINE)
    s.strong_correlations = pd.DataFrame(
        [(a, b, float(r)) for a, b, r in pairs if a != "feature_a"],
        columns=["variável A", "variável B", "correlação"],
    )
    return s
