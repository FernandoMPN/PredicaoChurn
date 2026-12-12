# data

Leitura, validação e pré-processamento dos dados, guiados por
`configs/data-config.yaml` (caminhos em `configs/app-config.yaml`). Exemplos comentados de todos os
YAML ficam em `configs/examples/`.

- `WA_Fn-UseC_-Telco-Customer-Churn.csv`: dataset original (7.043 clientes,
  21 colunas). Nunca é alterado.
- `load.py`: lê o CSV (com `na_handling`, que converte os `" "` de
  `TotalCharges` em NaN) e valida colunas, chave única, `allowed_values` e
  `documented_ranges`.
- `preprocess.py`: aplica `fill_values`, `value_replacements`,
  `binary_columns`, `derived_features`, codifica o alvo e remove
  `drop_columns`. Grava `processed/telco_processed.csv`. Também fornece
  `split_features_target()` e `build_column_transformer()` para os modelos.

## Como rodar

A partir da raiz do projeto, com o venv ativo:

```bash
python data/load.py
```

```bash
python data/preprocess.py
```

O `preprocess.py` também aceita `--source`/`--data-config` (outra base) e
`--output`.
