"""Formatação de números no padrão brasileiro."""


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def fmt_pct(x, decimals: int = 1) -> str:
    """x já em porcentagem (ex.: 26.5 -> '26,5%')."""
    return f"{x:.{decimals}f}%".replace(".", ",")


def fmt_num(x, decimals: int = 3) -> str:
    return "n/d" if x is None else f"{x:.{decimals}f}".replace(".", ",")


METRIC_LABELS = {
    "accuracy": "Acurácia",
    "precision": "Precisão",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC AUC",
    "pr_auc": "PR AUC",
}


def fmt_metric(value) -> str:
    """Métrica com 3 casas e vírgula; n/d quando não se aplica (NaN)."""
    return "n/d" if value is None or value != value else f"{value:.3f}".replace(".", ",")
