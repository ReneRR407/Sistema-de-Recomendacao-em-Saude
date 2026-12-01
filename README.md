# Sistema de Recomendação em Saúde (CGMacros v1.0.0)

Projeto final da disciplina de **Introdução à Inteligência Artificial** usando a base **PhysioNet CGMacros v1.0.0** (45 participantes: 15 saudáveis, 16 com pré-diabetes e 14 com diabetes tipo 2).

## Objetivo

Ler o histórico de **6 dias consecutivos (`D1..D6`)** de um participante (glicemia, alimentação, atividade física e exames básicos) e recomendar um **plano de alimentação e exercício para os 3 dias seguintes (`D7..D9`)** buscando **reduzir a glicose no último dia (`D9`)** de forma segura e realista.

## Como o projeto funciona

1. **Limpeza e preparação dos dados (`src/data_loader.py` e `src/feature_engineering.py`):**
   - Corrige códigos de erro do laboratório no `bio.csv` (`LDL >= 800`, `VLDL >= 400`, `Cho/HDL >= 100`).
   - Padroniza as colunas dos 45 CSVs e calibra a diferença média entre os dois sensores de glicose (`Libre` e `Dexcom`).
   - Filtra dias em que o participante não registrou as refeições (`< 500 kcal` ou `< 2 refeições`).
   - Separa **33 participantes para treino** e **12 participantes inéditos para teste** (4 de cada grupo clínico), sem misturar dias da mesma pessoa entre treino e teste.

2. **Simulador de glicose (`src/models.py`):**
   - Compara Baseline, Ridge, Árvore de Decisão, Random Forest e **Rede Neural Wide & Deep enxuta (Keras)** via validação cruzada por participante (`StratifiedGroupKFold`).
   - Prevê a **variação diária (Δ)** em relação à média `D1..D6` e simula em cadeia `D7 → D8 → D9` (o resultado de um dia entra como contexto do dia seguinte).

3. **Recomendador com Algoritmo Genético e Cardápio Visual (`src/genetic_recommender.py` e `src/meal_matcher.py`):**
   - O **Algoritmo Genético** busca 18 valores (`3 dias × 6 hábitos`: carboidratos de dia, carboidratos à noite, proteína, gordura, fibra e minutos ativos) usando elitismo, seleção por torneio, cruzamento aritmético ($\alpha \neq 0,5$) e mutação gaussiana.
   - Compara um AG sem restrições (que gera dietas irreais) com o AG com travas de segurança (evitar glicose abaixo de `80 mg/dL`, manter calorias entre `1.300` e `2.400 kcal`, limitar carboidratos à noite e evitar mudanças bruscas).
   - Confere a queda prevista usando o **Random Forest** como segunda opinião.
   - Usa **KNN (`NearestNeighbors`)** para transformar as metas numéricas em **9 pratos reais fotografados** do próprio dataset.

## Estrutura da pasta

```text
├── data/CGMacros/                   # Dataset baixado do PhysioNet (não versionado no Git)
├── src/
│   ├── data_loader.py               # Leitura dos CSVs, limpeza e calibração dos sensores
│   ├── feature_engineering.py       # Agregação diária, variáveis e divisão treino/teste
│   ├── models.py                    # Validação cruzada, MLP em Keras, Random Forest e rollout D7->D9
│   ├── genetic_recommender.py       # Algoritmo Genético (com e sem restrições)
│   ├── meal_matcher.py              # Busca de pratos reais com foto via KNN
│   └── visualization.py             # Geração dos 5 gráficos principais
├── outputs/                         # Gráficos, tabelas e modelo salvo (.keras)
├── Projeto_Final_CGMacros_IA.ipynb  # Notebook principal passo a passo
└── requirements.txt
```

## Como executar

1. Baixe o dataset **CGMacros v1.0.0** no PhysioNet e extraia em `data/CGMacros/`.
2. Crie um ambiente virtual e instale as dependências:

```bash
python3 -m venv .venv
source .venv/bin/activate   # No Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Abra e execute o notebook `Projeto_Final_CGMacros_IA.ipynb` no VS Code ou Jupyter Lab.
