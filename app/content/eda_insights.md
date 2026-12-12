### Qualidade dos dados
- **Sem duplicatas**: nenhuma linha repetida e `customerID` é único (identificador, não entra no modelo).
- **Nulos só em `TotalCharges`**: 11 clientes têm um espaço em branco no lugar do valor. Todos têm `tenure = 0` (clientes novos, ainda não cobrados) e nenhum cancelou. **Tratamento:** preencher com 0, que é o valor real. Não usar média nem remover.
- **Sem outliers** nas numéricas pelo critério do IQR.

### Alvo
- **26,5% de churn** (1.869 de 7.043): desbalanceamento moderado, cerca de 1 cancelamento para 2,8 permanências.
- Consequência: avaliar com **ROC-AUC, PR-AUC, recall e F1 da classe churn**, não só acurácia, e fazer o split **estratificado**.

### O que mais se associa ao churn
| Variável | Padrão |
|---|---|
| `tenure` | 53% de churn nos 6 primeiros meses; 9,5% acima de 4 anos |
| `Contract` | 43% no mensal; 11% no anual; 3% no de 2 anos |
| `OnlineSecurity` / `TechSupport` | ~42% sem o serviço; ~15% com |
| `InternetService` | 42% na fibra óptica; 19% no DSL; 7% sem internet |
| `PaymentMethod` | 45% no *electronic check*; 15 a 19% nos demais |
| `gender`, `PhoneService`, `MultipleLines` | praticamente sem relação com o churn |

### Redundâncias
- **`TotalCharges` ≈ `tenure × MonthlyCharges`** (razão mediana de 1,00), o que explica a correlação de 0,83 com `tenure`. É informação repetida, **não vazamento**.
- **"No internet service"** aparece nas mesmas 1.526 linhas em 6 colunas de serviço e equivale a `InternetService = No`; **"No phone service"** equivale a `PhoneService = No`. **Tratamento:** trocar por "No".

### Pré-processamento adotado (`data/preprocess.py`)
1. `TotalCharges` vazio → 0.
2. "No internet service" / "No phone service" → "No".
3. Colunas Yes/No → 0/1; `Churn` → 1/0.
4. Novas variáveis: `n_services` (quantos serviços o cliente tem) e `auto_payment` (pagamento automático).
5. One-hot de `Contract`, `InternetService` e `PaymentMethod` dentro do pipeline, ajustado só no treino (sem vazamento).
6. Escala (`StandardScaler`) apenas para regressão logística e kNN.
