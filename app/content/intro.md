## O que é o projeto

Uma aplicação interativa de **previsão de churn**, ou seja, de clientes que
cancelam o serviço. Ela treina cinco algoritmos de aprendizado de máquina,
mostra o desempenho de cada um e combina os votos deles em um índice único,
o **CPI** (Churn Probability Index). Também permite simular um cliente e ver
como cada modelo o classifica.

## Motivação

Conquistar um cliente novo costuma custar bem mais do que manter um atual.
Em empresas de assinatura, como telecomunicações e software como serviço, a
receita depende da permanência dos clientes, então saber **quem tem mais risco
de sair** permite agir antes do cancelamento (ofertas, contato do suporte,
mudança de plano).

O problema é que modelos diferentes erram em clientes diferentes. Em vez de
apostar em um único algoritmo, faz sentido olhar para **onde eles concordam**.

## O artigo de referência

O projeto se baseia em Sanches, Possebom e Aylon (2025), *Churn prediction for
SaaS company with machine learning*, publicado na Innovation & Management
Review. Os autores trabalharam com dados reais de uma empresa brasileira de
software como serviço (4.911 clientes, mais de 30 atributos) e compararam sete
algoritmos: Naive Bayes, árvore de decisão, Random Forest, SVM, rede neural,
kNN e regressão logística. O melhor resultado foi da árvore de decisão, com
acurácia de 91,25%.

A principal contribuição do artigo é o **CPI**: a média dos votos binários
(churn ou não) de um número ímpar de modelos de bom desempenho, todos com o
mesmo peso. O objetivo do índice **não é aumentar a acurácia**, e sim destacar
os clientes de maior risco, aqueles em que todos os modelos concordam, sem
esconder o voto de cada um. A empresa passou a usar o índice em 2024.

## O que este projeto faz

Este trabalho é uma **adaptação** da ideia do CPI, não uma reprodução do artigo:

- usa o dataset público **Telco Customer Churn**, da IBM, no lugar dos dados
  da empresa;
- treina **cinco modelos** (regressão logística, kNN, árvore de decisão,
  Random Forest e XGBoost) em duas versões: com os **hiperparâmetros padrão**
  das bibliotecas, como ponto de partida, e **ajustados** por busca em grade
  com validação cruzada no treino, seguindo o procedimento do artigo;
- calcula o CPI com dois critérios: **maioria** dos votos e **unanimidade**;
- compara as duas versões no mesmo conjunto de teste.

O passo a passo de cada página está em **Como utilizar a ferramenta**.

**Referência:** SANCHES, H. E.; POSSEBOM, A. T.; AYLON, L. B. R. Churn
prediction for SaaS company with machine learning. *Innovation & Management
Review*, v. 22, n. 2, p. 130-142, 2025. DOI: 10.1108/INMR-06-2023-0101.
