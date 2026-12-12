"""Caminhos do projeto usados pelas páginas, independentes do diretório
de onde o Streamlit foi iniciado."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = PROJECT_ROOT / "app"
CONTENT_DIR = APP_DIR / "content"

EDA_REPORT_DIR = PROJECT_ROOT / "scripts" / "eda_report"
EDA_REPORT_FILE = EDA_REPORT_DIR / "eda_report.txt"
EDA_CONFIG_FILE = PROJECT_ROOT / "scripts" / "telco.yaml"
DATA_DIR = PROJECT_ROOT / "data"
