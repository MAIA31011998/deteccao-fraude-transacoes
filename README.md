# Detecção Comportamental de Fraudes em Transações de Cartão de Crédito

Projeto desenvolvido para o desafio de Detecção de Anomalias em Transações em Python (DIO).

## 1. O Problema e por que a acurácia engana
A base possui 284.807 transações, sendo apenas cerca de 0,17% fraudes (classe 1). Como 99,83% são normais, um modelo que prevê "não fraude" para tudo teria alta acurácia, mas recall zero para fraudes.

A avaliação foi focada na classe fraude:
- **Recall:** proporção de fraudes reais capturadas;
- **Precisão:** proporção de alertas que eram realmente fraude;
- **F1-score e F2-score:** equilíbrio entre precisão e recall;
- **PR-AUC:** área da curva Precision-Recall, mais adequada que ROC em bases desbalanceadas.

## 2. Preparação dos dados e personalizações
- `V1` a `V28` já vêm transformadas por PCA.
- Criação de variáveis temporais/comportamentais a partir de `Time` e `Amount`:
  - `Amount_log` (`np.log1p`);
  - `Hora_Ciclica` e `Is_Madrugada` (00h–05h);
  - `Gap_Tempo_Seg` (intervalo entre transações);
  - `Amount_por_Gap_log`.
- Uso de `ColumnTransformer` + `Pipeline` com `StandardScaler` apenas nas variáveis contínuas/criadas, evitando vazamento de dados.
- Split estratificado 80/20 (`stratify=y`).
- O CSV não foi comitado (limite de 100 MB); o notebook baixa a base pela fonte pública.

## 3. Modelos e balanceamento
Foram comparados 4 modelos (Recall, Precisão, F1 e PR-AUC nos limiares 0,5 e 0,3):
- Regressão Logística (`class_weight='balanced'`);
- Random Forest (`class_weight='balanced'`);
- XGBoost (`scale_pos_weight`);
- HistGradientBoosting (`class_weight='balanced'`).

Também foram comparadas estratégias de balanceamento:
- Sem reamostragem;
- RandomUnderSampler;
- SMOTE.

Tabelas, curvas ROC, Precision-Recall e matriz de confusão estão salvas nas saídas do notebook.

## 4. Limiar de decisão e SHAP
- Ajuste do limiar de 0,5 para 0,3 e varredura de limiares (0,10 a 0,75) para priorizar Recall.
- Hiperparâmetros ajustados via `GridSearchCV` em `Pipeline` com F2-score.
- Principais variáveis pelo SHAP: **V14, V4, V12, V10, V11, V8, V19, V7, V3 e V16**.
- As variáveis criadas `Amount_log` e `Hora_Ciclica` também apareceram com impacto relevante no modelo.

## 5. Evoluções em relação ao roteiro base
1. Engenharia de atributos temporais e comportamentais.
2. `ColumnTransformer` dentro do `Pipeline` contra vazamento de dados.
3. Inclusão do `HistGradientBoosting` e comparação de reamostragem.
4. Busca com `GridSearchCV` otimizando F2 e varredura de limiar.
5. Explicabilidade com SHAP incluindo as variáveis criadas.
