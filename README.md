# Predição de churn em telecomunicações com o CPI

Trabalho da disciplina 2COP507 - Reconhecimento de Padrões, com os professores Bruno B. Zarpelão e Sylvio Barbon Jr.

## O trabalho

O projeto aplica o Índice de Probabilidade de Churn (CPI), proposto por Sanches, Possebom e Aylon (2025) para uma empresa SaaS, à base pública IBM Telco Customer Churn (7.043 clientes, 21 colunas, 26,5% de churn). O CPI é a média dos votos binários de vários classificadores: com maioria (CPI >= 0,5) o cliente é marcado como churn, e com unanimidade (CPI = 1) ele entra em uma lista curta de alto risco.

Etapas:

1. **Análise exploratória** com um script genérico (`scripts/eda.py`), guiado por YAML, que avalia qualidade dos dados, alvo, relação de cada variável com o alvo, vazamento e correlações.
2. **Preparação dos dados** guiada por `configs/data-config.yaml`, com base nos achados da EDA (ex.: `TotalCharges` em branco vira 0, "No internet service" vira "No").
3. **Modelos**: regressão logística, kNN, árvore de decisão, Random Forest e XGBoost, com divisão 80/20 estratificada e limiar 0,5.
4. **Ajuste de hiperparâmetros** por busca em grade com validação cruzada estratificada de 5 folds só no treino, escolhendo pela acurácia (mesmo critério do artigo).
5. **CPI** com os cinco votos e comparação com os resultados do artigo.
6. **Aplicação Streamlit** com introdução, dados, EDA, resultados, CPI, configuração dos modelos, comparação de execuções e simulação de clientes.

O artigo está em `paper/artigo.pdf`.

## Hiperparâmetros

**Padrão** são os valores default das bibliotecas (scikit-learn 1.10 e XGBoost 3.4), sem nenhuma alteração. **Ajustado** é o melhor resultado da busca em grade. As grades ficam em `configs/model-config.yaml`.

| Modelo | Padrão (default da biblioteca) | Grade testada | Ajustado |
|---|---|---|---|
| Regressão logística | `alpha=1.0` (equivale a `C=1`), `class_weight=None` | `alpha` 0,0001 a 100; `class_weight` None ou balanced | `alpha=0.01`, `class_weight=None` |
| kNN | `n_neighbors=5`, `weights=uniform` | `n_neighbors` 3 a 51; `weights` uniform ou distance | `n_neighbors=41`, `weights=uniform` |
| Árvore de decisão | `criterion=gini`, `max_depth=None`, `min_samples_leaf=1` | `max_depth` None, 3 a 10; `min_samples_leaf` 1 a 200; `criterion` gini ou entropy | `criterion=gini`, `max_depth=None`, `min_samples_leaf=75` |
| Random Forest | `n_estimators=100`, `max_depth=None`, `min_samples_leaf=1` | `n_estimators` 100 a 1000; `max_depth` None, 5, 10, 20; `min_samples_leaf` 1, 5, 10 | `n_estimators=500`, `max_depth=10`, `min_samples_leaf=5` |
| XGBoost | `n_estimators=100`, `max_depth=6`, `learning_rate=0.3` | `n_estimators` 100 a 1500; `max_depth` 1 a 6; `learning_rate` 0,005 a 0,3 | `n_estimators=1500`, `max_depth=1`, `learning_rate=0.03` |

Regressão logística e kNN recebem `StandardScaler`; todos usam semente 42 quando o estimador aceita.

## Resultados no teste (padrão → ajustado)

| Modelo | Acurácia | F1 | ROC-AUC |
|---|---|---|---|
| Regressão logística | 0,807 → 0,802 | 0,608 → 0,596 | 0,842 → 0,841 |
| kNN | 0,750 → 0,766 | 0,519 → 0,548 | 0,774 → 0,818 |
| Árvore de decisão | 0,735 → 0,804 | 0,503 → 0,559 | 0,662 → 0,841 |
| Random Forest | 0,784 → 0,806 | 0,551 → 0,592 | 0,823 → 0,844 |
| XGBoost | 0,779 → 0,801 | 0,564 → 0,582 | 0,818 → 0,847 |
| CPI maioria | 0,792 → 0,805 | 0,575 → 0,594 | |
| CPI unanimidade | 0,779 → 0,790 | 0,395 → 0,471 | |

Com os modelos ajustados, a unanimidade marca 186 clientes (contra 142 no padrão): o recall sobe de 0,27 para 0,35 e a precisão cai de 0,72 para 0,71. No XGBoost, profundidade 1 e 1.500 árvores ficaram na borda da grade; de 1.000 para 1.500 árvores a acurácia de validação cruzada só passa de 0,808 para 0,809.

## Estrutura

- `configs/`: `app-config.yaml` (caminhos), `data-config.yaml` (dados) e `model-config.yaml` (modelos, grades e CPI). Exemplos comentados em `configs/examples/`.
- `data/`: CSV original, carregamento (`load.py`) e pré-processamento (`preprocess.py`).
- `models/`: modelos, métricas, CPI, treino (`train.py`), ajuste (`tune.py`) e registro de execuções. A execução exibida no app fica em `models/cpi/current/` e as salvas em `models/cpi/olders/`.
- `scripts/`: EDA (`eda.py` + `telco.yaml`, saída em `eda_report/`).
- `app/`: aplicação Streamlit (`main.py`, `views/` e textos em `content/`).
- `paper/`: artigo em LaTeX no template da SBC.

## Como rodar

A partir desta pasta:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python data/preprocess.py
```

```bash
python -m models.train
```

Opcional: ajuste de hiperparâmetros (busca em grade com validação cruzada no treino, como no artigo). Também dá para rodar pela página Configuração dos modelos, com barra de progresso. Salva as execuções "Padrão (baseline)" e "Ajustado (grid search CV)" em `models/cpi/olders/`, comparáveis na página Comparação de execuções, e deixa a ajustada como execução atual do app. Leva alguns minutos.

```bash
python -m models.tune
```

```bash
streamlit run app/main.py
```

Para regenerar a EDA (dentro de `scripts/`):

```bash
python eda.py telco.yaml --source ../data --name eda_report
```