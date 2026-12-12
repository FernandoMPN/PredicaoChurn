"""
Registro das execuções de um run (ex.: models/cpi/):

    current/                    execução exibida no app (modelos + resultados)
    olders/cpi_<timestamp>/     execuções ou configurações salvas pelo usuário

Cada pasta tem um metadata.json (nome, descrição, data e se tem modelos
treinados) e o model-config.yaml usado. Uma pasta salva só com
hiperparâmetros não tem modelos (has_results = false).
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

from data.load import resolve_path

METADATA_FILENAME = "metadata.json"
CONFIG_FILENAME = "model-config.yaml"


def values_only(model_config: dict) -> dict:
    """Config sem as definições de campos da página e das grades de busca:
    só os valores usados no treino."""
    config = {k: v for k, v in model_config.items() if k != "models"}
    config["models"] = {
        name: {k: v for k, v in spec.items() if k not in ("hyperparameters", "grid")}
        for name, spec in model_config["models"].items()
    }
    return config


def run_root(run_name: str, app_config: dict) -> Path:
    return Path(resolve_path(app_config["paths"]["models_dir"])) / run_name


def current_dir(run_name: str, app_config: dict) -> Path:
    return run_root(run_name, app_config) / app_config["model_registry"]["current_dir_name"]


def olders_dir(run_name: str, app_config: dict) -> Path:
    return run_root(run_name, app_config) / app_config["model_registry"]["archive_dir_name"]


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_metadata(folder: Path, name: str, description: str, has_results: bool, **extra) -> dict:
    meta = {
        "name": name,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "has_results": has_results,
        **extra,
    }
    with open(folder / METADATA_FILENAME, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def read_metadata(folder: Path) -> dict:
    path = folder / METADATA_FILENAME
    if not path.exists():
        return {"name": folder.name, "description": "", "has_results": (folder / "manifest.json").exists()}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_config(folder: Path, model_config: dict) -> None:
    with open(folder / CONFIG_FILENAME, "w", encoding="utf-8") as f:
        yaml.safe_dump(model_config, f, allow_unicode=True, sort_keys=False)


def read_config(folder: Path) -> dict:
    with open(folder / CONFIG_FILENAME, encoding="utf-8") as f:
        return yaml.safe_load(f)


def new_saved_folder(run_name: str, app_config: dict) -> Path:
    folder = olders_dir(run_name, app_config) / f"{run_name}_{now_stamp()}"
    if folder.exists():  # dois salvamentos no mesmo segundo
        raise FileExistsError(f"'{folder.name}' já existe; aguarde um segundo e tente de novo.")
    return folder


def save_current(run_name: str, app_config: dict, name: str, description: str, **extra) -> Path:
    """Copia a execução corrente (modelos e resultados) para olders/."""
    folder = new_saved_folder(run_name, app_config)
    shutil.copytree(current_dir(run_name, app_config), folder)
    write_metadata(folder, name, description, has_results=True, **extra)
    return folder


def save_config_only(run_name: str, app_config: dict, model_config: dict, name: str, description: str) -> Path:
    """Salva só os hiperparâmetros em olders/, sem treinar."""
    folder = new_saved_folder(run_name, app_config)
    folder.mkdir(parents=True)
    write_config(folder, model_config)
    write_metadata(folder, name, description, has_results=False)
    return folder


def list_saved(run_name: str, app_config: dict) -> list[dict]:
    """Pastas salvas em olders/, da mais recente para a mais antiga."""
    root = olders_dir(run_name, app_config)
    if not root.exists():
        return []
    items = [{"folder": p, **read_metadata(p)} for p in root.iterdir() if p.is_dir()]
    return sorted(items, key=lambda i: i["folder"].name, reverse=True)


def restore(folder: Path, run_name: str, app_config: dict) -> None:
    """Torna uma execução salva (com resultados) a execução corrente."""
    if not read_metadata(folder).get("has_results"):
        raise ValueError("Esta configuração não tem modelos treinados; execute-a para gerar resultados.")
    target = current_dir(run_name, app_config)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(folder, target)
    (target / "manifest.json").touch()  # nova data, para o app recarregar


def delete_saved(folder: Path, run_name: str, app_config: dict) -> None:
    """Apaga uma pasta salva. Só aceita pastas dentro de olders/."""
    root = olders_dir(run_name, app_config).resolve()
    folder = Path(folder).resolve()
    if folder.parent != root:
        raise ValueError(f"'{folder}' não está em {root}.")
    shutil.rmtree(folder)
