"""Configuração dos modelos: ajuste de hiperparâmetros, treino e execuções salvas.
Os campos vêm de `hyperparameters` no model-config.yaml (sem nomes fixos aqui)."""

import copy
from datetime import datetime

import pandas as pd
import streamlit as st

from core.format import METRIC_LABELS, fmt_metric
from core.models_data import load_configs, load_saved_run, run_dir
from models import registry
from models.common import count_param_combinations
from models.train import train
from models.tune import BASELINE_NAME, TUNED_NAME
from models.tune import main as run_grid_search

configs = load_configs()
base = configs.model
run_name = base["run_name"]
app = configs.app


@st.cache_resource
def get_run(mtime):
    return load_saved_run(load_configs())


def key(*parts) -> str:
    return "hp__" + "__".join(parts)


NONE_LABEL = "None (nenhum)"  # selectbox não aceita None como valor escolhido


def to_widget(hp: dict, value):
    return NONE_LABEL if hp["widget"] == "select" and value is None else value


def from_widget(hp: dict, value):
    return None if hp["widget"] == "select" and value == NONE_LABEL else value


def fill_form(config: dict) -> None:
    """Coloca os valores de um model-config nos campos do formulário."""
    for name, spec in base["models"].items():
        params = config.get("models", {}).get(name, {}).get("params") or {}
        for param, hp in spec.get("hyperparameters", {}).items():
            st.session_state[key(name, param)] = to_widget(hp, params.get(param, hp.get("default")))
    st.session_state[key("threshold")] = float(config.get("threshold", 0.5))
    st.session_state[key("test")] = float(config.get("train_test_split", {}).get("test", 0.2))


def collect_config() -> dict:
    """model-config com os valores do formulário (sem as definições de campos)."""
    config = copy.deepcopy(base)
    for name, spec in config["models"].items():
        hps = spec.pop("hyperparameters", {})
        spec.pop("grid", None)
        spec["params"] = {p: from_widget(hp, st.session_state[key(name, p)]) for p, hp in hps.items()}
    test = round(st.session_state[key("test")], 2)
    config["threshold"] = st.session_state[key("threshold")]
    config["train_test_split"] = {"train": round(1 - test, 2), "validation": 0, "test": test}
    return config


def widget(name: str, param: str, hp: dict) -> None:
    label, k, help_ = hp.get("label", param), key(name, param), hp.get("help")
    if hp["widget"] == "select":
        st.selectbox(label, [to_widget(hp, o) for o in hp["options"]], key=k, help=help_)
        return
    cast = int if hp.get("type") == "int" else float
    bounds = dict(min_value=cast(hp["min"]), max_value=cast(hp["max"]), step=cast(hp.get("step", 1)))
    if hp["widget"] == "slider":
        st.slider(label, key=k, help=help_, **bounds)
    else:
        st.number_input(label, key=k, help=help_, placeholder="sem limite" if hp.get("nullable") else None,
                        format=hp.get("format", "%d" if cast is int else "%.3f"), **bounds)


def reset_form() -> None:
    # Callback: volta os campos para os valores de configs/model-config.yaml.
    fill_form(base)
    st.session_state["cfg_name"] = ""
    st.session_state["cfg_description"] = ""
    flash("Hiperparâmetros restaurados para o padrão de configs/model-config.yaml. Clique em Executar para treinar.", "info")


def local_time(meta: dict) -> str:
    stamp = meta.get("created_at")
    return datetime.fromisoformat(stamp).astimezone().strftime("%d/%m/%Y %H:%M") if stamp else ""


def progress_bar(text: str):
    """Barra de progresso com o texto da etapa atual; devolve o callback."""
    bar = st.progress(0.0, text=text)
    return lambda fraction, step_text: bar.progress(min(max(fraction, 0.0), 1.0), text=step_text)


def flash(message: str, kind: str = "success") -> None:
    st.session_state["flash"] = (kind, message)


manifest_path = run_dir(configs) / "manifest.json"
run = get_run(manifest_path.stat().st_mtime) if manifest_path.exists() else None

if "hp_ready" not in st.session_state:
    fill_form(run.config if run else base)
    st.session_state["hp_ready"] = True

st.title("⚙️ Configuração dos modelos")
st.caption(
    "Ajuste os hiperparâmetros, treine e compare. A execução atual é a que aparece nas "
    "páginas de resultados, CPI e simulação. Execuções e configurações salvas ficam em "
    f"`models/{run_name}/olders/` e podem ser carregadas ou apagadas."
)

if "flash" in st.session_state:
    kind, message = st.session_state.pop("flash")
    getattr(st, kind)(message)

# --- Execução atual ----------------------------------------------------------
st.subheader("Execução atual")
if run is None:
    st.info("Ainda não há execução treinada. Ajuste os hiperparâmetros abaixo e clique em Executar.")
else:
    meta = run.metadata
    st.markdown(f"**{meta['name']}** ({local_time(meta)})" + (f"  \n{meta['description']}" if meta.get("description") else ""))
    m = run.manifest["metrics"]
    # Mesmas métricas e ordem da página de resultados, mais as linhas do CPI.
    cpi_names = {"majority": "CPI (maioria)", "unanimity": "CPI (unanimidade)"}
    rows = [(v["label"], v) for v in m["models"].values()] + [(cpi_names[k], m["cpi"][k]) for k in cpi_names]
    summary = pd.DataFrame([{"Método": label, **{col: v.get(k) for k, col in METRIC_LABELS.items()}} for label, v in rows])
    num_cols = list(METRIC_LABELS.values())
    summary[num_cols] = summary[num_cols].astype(float).map(fmt_metric)
    st.dataframe(summary, hide_index=True, width="stretch")

st.divider()

# --- Hiperparâmetros ---------------------------------------------------------
st.subheader("Hiperparâmetros")
st.caption(
    "Os valores iniciais são os padrões das bibliotecas. **Executar** treina e atualiza a execução "
    "atual sem salvar uma cópia. **Executar e salvar** também guarda modelos e resultados em olders. "
    "**Salvar** guarda só os hiperparâmetros, sem treinar."
)

with st.form("hiperparametros"):
    c1, c2 = st.columns(2)
    c1.text_input("Nome da configuração", key="cfg_name", placeholder="ex.: Árvores mais rasas")
    c2.text_input("Descrição", key="cfg_description", placeholder="O que muda nesta configuração")

    c1, c2 = st.columns(2)
    c1.slider("Limiar de voto", 0.05, 0.95, step=0.05, key=key("threshold"),
              help="Probabilidade mínima para um modelo votar churn.")
    c2.slider("Fração de teste", 0.1, 0.4, step=0.05, key=key("test"),
              help="Parte dos clientes reservada para avaliação (divisão estratificada).")

    tabs = st.tabs([spec.get("label", name) for name, spec in base["models"].items()])
    for tab, (name, spec) in zip(tabs, base["models"].items()):
        with tab:
            cols = st.columns(2)
            for i, (param, hp) in enumerate(spec.get("hyperparameters", {}).items()):
                with cols[i % 2]:
                    widget(name, param, hp)

    with st.container(horizontal=True):
        run_only = st.form_submit_button("Executar", type="primary")
        run_save = st.form_submit_button("Executar e salvar")
        save_only = st.form_submit_button("Salvar")
        st.form_submit_button("Restaurar ao padrão", on_click=reset_form)

if run_only or run_save or save_only:
    config = collect_config()
    name = st.session_state["cfg_name"].strip() or f"Configuração de {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    description = st.session_state["cfg_description"].strip()
    try:
        if save_only:
            folder = registry.save_config_only(run_name, app, config, name, description)
            flash(f"Hiperparâmetros de **{name}** salvos em `{folder.name}` (sem treinar).")
        else:
            train(model_config=config, name=name, description=description,
                  progress=progress_bar("Preparando os dados..."))
            message = f"Execução **{name}** concluída e exibida nas páginas de resultados."
            if run_save:
                folder = registry.save_current(run_name, app, name, description)
                message += f" Cópia salva em `{folder.name}`."
            flash(message)
    except Exception as exc:  # erro de parâmetro inválido etc.
        flash(f"Não foi possível concluir: {exc}", "error")
    st.rerun()

st.divider()

# --- Busca em grade ----------------------------------------------------------
st.subheader("Ajuste automático (busca em grade)")
tuning = base.get("tuning", {})
n_combos = sum(count_param_combinations(spec["grid"]) for spec in base["models"].values() if spec.get("grid"))
st.caption(
    f"Segue o procedimento do artigo: busca em grade com validação cruzada estratificada de "
    f"{tuning.get('cv_folds', 5)} folds só no treino, escolhendo pela métrica {tuning.get('scoring', 'accuracy')}, "
    f"e o teste usado uma única vez. Testa {n_combos} combinações (grades na seção `grid` do "
    f"model-config.yaml) e leva alguns minutos. Salva duas execuções em olders, **{BASELINE_NAME}** e "
    f"**{TUNED_NAME}**, e deixa a ajustada como atual. A comparação entre as duas aparece na página de comparação."
)
if st.button("Rodar busca em grade"):
    try:
        run_grid_search(progress=progress_bar("Preparando os dados..."))
        st.session_state.pop("hp_ready", None)  # formulário passa a mostrar a execução atual (ajustada)
        flash("Busca em grade concluída. As execuções padrão e ajustada foram salvas; "
              "veja a página Comparação de execuções.")
    except Exception as exc:
        flash(f"Não foi possível concluir a busca: {exc}", "error")
    st.rerun()

st.divider()

# --- Execuções salvas --------------------------------------------------------
st.subheader("Execuções e configurações salvas")
saved = registry.list_saved(run_name, app)
if not saved:
    st.info("Nada salvo ainda. Use **Executar e salvar** ou **Salvar** acima.")
    st.stop()

st.dataframe(
    pd.DataFrame([
        {
            "Nome": s["name"],
            "Descrição": s.get("description", ""),
            "Data": local_time(s),
            "Conteúdo": "modelos e resultados" if s.get("has_results") else "só hiperparâmetros",
            "Pasta": s["folder"].name,
        }
        for s in saved
    ]),
    hide_index=True,
    width="stretch",
)

by_folder = {s["folder"].name: s for s in saved}
choice = st.selectbox(
    "Escolha uma",
    list(by_folder),
    format_func=lambda f: f"{by_folder[f]['name']} ({local_time(by_folder[f])})",
)
selected = by_folder[choice]


@st.dialog("Apagar configuração salva")
def confirm_delete(item: dict) -> None:
    st.write(f"Apagar **{item['name']}** (`{item['folder'].name}`)? Esta ação não pode ser desfeita.")
    if st.button("Apagar", type="primary"):
        registry.delete_saved(item["folder"], run_name, app)
        flash(f"**{item['name']}** apagada.")
        st.rerun()


def load_selected(item: dict) -> None:
    # Callback: roda antes dos campos serem desenhados, então pode trocar os valores.
    fill_form(registry.read_config(item["folder"]))
    st.session_state["cfg_name"] = item["name"]
    st.session_state["cfg_description"] = item.get("description", "")
    if item.get("has_results"):
        registry.restore(item["folder"], run_name, app)
        flash(f"**{item['name']}** é agora a execução atual, e os hiperparâmetros foram carregados no formulário.")
    else:
        flash(f"Hiperparâmetros de **{item['name']}** carregados no formulário. Clique em Executar para treinar.", "info")


with st.container(horizontal=True):
    st.button("Carregar", type="primary", on_click=load_selected, args=(selected,))
    delete = st.button("Apagar")
if delete:
    confirm_delete(selected)

if selected.get("has_results"):
    st.caption("Carregar substitui a execução atual. Se ela não foi salva, use Executar e salvar antes.")
