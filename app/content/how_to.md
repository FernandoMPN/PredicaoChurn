## Fluxo sugerido

1. Leia **Sobre os dados** e a **Análise exploratória** para conhecer as
   variáveis e o que motivou o pré-processamento.
2. Em **Configuração dos modelos**, rode a **busca em grade** para gerar as
   execuções padrão e ajustada (leva alguns minutos).
3. Veja o resultado lado a lado em **Comparação de execuções**.
4. Explore uma execução em **Resultados dos modelos** e no **CPI**.
5. Teste clientes específicos em **Simulação de cliente**.

## O que cada página faz

**Projeto**

- **Introdução**: objetivo, motivação e o artigo de referência.
- **Como utilizar a ferramenta**: esta página.

**Dados**

- **Sobre os dados**: origem do dataset, significado de cada coluna e como os
  dados são preparados para os modelos.
- **Análise exploratória**: principais achados, gráficos por variável,
  relação de cada variável com o churn e o relatório completo para download.

**Modelos**

- **Configuração dos modelos**: o centro de controle dos experimentos.
  - *Execução atual*: a execução que as outras páginas exibem.
  - *Hiperparâmetros*: uma aba por modelo, com sliders, listas e campos
    numéricos. Dê um nome e uma descrição e escolha:
    - **Executar**: treina e substitui a execução atual, sem guardar cópia;
    - **Executar e salvar**: treina e também guarda modelos e resultados;
    - **Salvar**: guarda só os hiperparâmetros, sem treinar;
    - **Restaurar ao padrão**: volta os campos aos valores de
      `configs/model-config.yaml`.
  - *Ajuste automático*: busca em grade com validação cruzada no treino,
    como no artigo. Salva as execuções "Padrão (baseline)" e
    "Ajustado (grid search CV)" e deixa a ajustada como execução atual.
  - *Execuções salvas*: carregar (torna a execução atual ou preenche o
    formulário) ou apagar.
- **Resultados dos modelos**: métricas no teste, curvas ROC, matriz de
  confusão e importância das variáveis de cada modelo.
- **CPI**: como o índice funciona, comparação com os modelos individuais e a
  taxa real de churn em cada número de votos.
- **Comparação de execuções**: duas execuções salvas lado a lado, com as
  diferenças em verde (melhor) ou vermelho (pior), a validação cruzada e os
  parâmetros escolhidos pela busca.
- **Simulação de cliente**: preencha um cliente (ou carregue um do teste) e
  veja a probabilidade e o voto de cada modelo e o CPI resultante.

## Pelo terminal

Tudo também roda a partir da raiz do projeto:

```bash
python data/preprocess.py      # pré-processa os dados
python -m models.train         # treina com configs/model-config.yaml
python -m models.tune          # busca em grade: padrão x ajustado
streamlit run app/main.py      # abre o app
```

As execuções ficam em `models/cpi/`: `current/` é a exibida no app e
`olders/` guarda as salvas, cada uma com `metadata.json` (nome, descrição e
data) e o `model-config.yaml` usado.
