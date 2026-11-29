# Sistema Inteligente de Recomendação Comportamental e Nutricional em Saúde (CGMacros v1.0.0)

Projeto Final da disciplina de **Introdução à Inteligência Artificial**, integrando **Data-Centric AI**, **Redes Neurais Funcionais Multi-Input/Multi-Output (*Wide & Deep*)** e **Algoritmos Genéticos Multiobjetivo** sobre o conjunto de dados multimodal **PhysioNet CGMacros v1.0.0** (*45 participantes: 15 saudáveis, 16 pré-diabéticos e 14 diabéticos tipo 2*).

---

## 1. Objetivo do Sistema

Ler o histórico multimodal de **6 dias consecutivos (`D1..D6`)** de um participante e prescrever um **comportamento alimentar e de atividade física para os próximos 3 dias (`D7..D9`)** de modo a **reduzir de forma segura, personalizada e realista a glicemia no último dia (`D9`)**.

### Diferenciais Criativos Implementados
1. **Higiene *Data-Centric* Profunda (`src/data_loader.py`):**
   * Harmonização automática dos **8 schemas distintos** encontrados nos 45 CSVs originais;
   * Correção de valores sentinela laboratoriais (`LDL = 800`, `VLDL = 400`, `Cho/HDL = 400`);
   * Reconstrução física exata de `METs` ($r = 0,999999$) para os 11 participantes registrados apenas com `Intensity` e `Calories (Activity)`;
   * **Fusão Calibrada** dos sensores `FreeStyle Libre Pro` e `Dexcom G6 Pro` (corrigindo o viés sistemático mediano de $+32,4\text{ mg/dL}$ entre sensores para evitar degraus artificiais em quedas de sinal).
2. **Crononutrição + Exercício Pós-Prandial (`src/feature_engineering.py`):**
   * Separação entre carboidratos diurnos (`< 17h`) e noturnos (`≥ 17h`), combinada a minutos ativos na janela crítica de **90 minutos pós-refeição**, além de descritores temporais e espectrais do sinal CGM (**média, DP, pico P95, TIR 70–140%, Entropia de Shannon e FFT de baixa frequência**).
3. **Personalização pelo Perfil Metabólico e Microbioma Intestinal (`bio.csv` + `gut_health_test.csv` + `microbes.csv`):**
   * Uso de `HbA1c`, índice `HOMA-IR` de resistência insulínica, Taxa Metabólica Basal individual (**Mifflin-St Jeor**) e escores funcionais do microbioma (`Viome Metabolic Fitness`, `Butyrate Production Pathways`, `Inflammatory Activity` e riqueza bacteriana).
   * A função de *fitness* adapta o objetivo ao paciente: **reduzir hiperglicemia** em Pré-Diabetes e Diabetes Tipo 2, e **estabilizar na faixa normoglicêmica ótima (`≥ 80 mg/dL`, prevenindo hipoglicemia)** em adultos saudáveis.
4. **3 Níveis de Esforço / Fronteira de Pareto (`Suave`, `Equilibrado`, `Intenso`) + Auditoria Anti-*Reward Hacking* (`src/genetic_recommender.py`):**
   * Geração de três opções graduadas de esforço de mudança de hábito vs. benefício glicêmico;
   * Demonstração empírica de *Reward Hacking* (comparando um AG ingênuo sem restrições contra o AG clínico humanizado);
   * **Juiz Independente (`RandomForestRegressor`)** validando se as recomendações evoluídas sobre a Rede Neural também reduzem a glicose em uma família de modelos distinta.
5. **Cardápio Visual com Pratos Reais Fotografados (`src/meal_matcher.py`):**
   * Buscador `KNN` ponderado que converte o vetor numérico evoluído pelo AG para `D7..D9` em **9 refeições reais distintas (Café da Manhã, Almoço e Jantar) com fotos `.jpg` originais do estudo** e baixa resposta glicêmica pós-prandial.

---

## 2. Estrutura do Repositório

```text
├── data/
│   ├── CGMacros/                           # 45 pastas de participantes + bio.csv + gut_health_test.csv + microbes.csv
│   └── DataDictionaries/                   # Dicionários de dados oficiais do PhysioNet
├── src/
│   ├── __init__.py
│   ├── data_loader.py                      # Limpeza Data-Centric, fusão CGM calibrada e catálogo fotográfico
│   ├── feature_engineering.py              # Sinais temporais (FFT/entropia), crononutrição e janelas sem vazamento
│   ├── models.py                           # Baselines, Rede Neural Wide & Deep (Keras), Juiz RF e Rollout D7->D8->D9
│   ├── genetic_recommender.py              # Algoritmo Genético multiobjetivo (Suave, Equilibrado, Intenso)
│   ├── meal_matcher.py                     # Recomendador KNN de pratos reais com fotos (.jpg)
│   └── visualization.py                    # Geração de todos os painéis analíticos e visuais
├── outputs/
│   ├── figures/                            # Figuras salvas em alta resolução (.png)
│   ├── models/                             # Modelos treinados salvos (.keras e .pkl)
│   └── tables/                             # Tabelas CSV de métricas e recomendações
├── Projeto_Final_CGMacros_IA.ipynb         # Jupyter Notebook principal completo e executado
├── requirements.txt                        # Dependências Python
└── README.md                               # Documentação e Guia de Apresentação
```

---

## 3. Como Executar

O ambiente virtual Python 3.11 já está configurado em `.venv/`. Para abrir ou reexecutar o notebook:

```powershell
# Ativar o ambiente virtual no PowerShell
.\.venv\Scripts\Activate.ps1

# Iniciar Jupyter Lab (ou abrir Projeto_Final_CGMacros_IA.ipynb diretamente no VS Code)
jupyter lab Projeto_Final_CGMacros_IA.ipynb
```

---

## 4. Guia Rápido para Apresentação e Defesa (Perguntas Frequentes do Professor)

1. **"Como vocês lidaram com o fato de existirem apenas 45 participantes sem sofrer overfitting?"**
   * Separamos estritamente **por participante** de forma estratificada (`33` no treino e `12` inéditos no teste: `4` de cada perfil clínico), garantindo **zero vazamento temporal ou individual**.
   * Em vez de montar só 44 linhas estáticas, formulamos um **Simulador Autoregressivo Diário** sobre os dias com registro alimentar completo (`287` transições limpas) e regularizamos fortemente a Rede Neural *Wide & Deep* (`L2 + Dropout + EarlyStopping` + comitê de 5 redes), atingindo **`MAE = 4,41 mg/dL` e `R² = 0,925`** nos 12 pacientes nunca vistos!
2. **"Por que os dias D7 e D8 importam se o objetivo é reduzir a glicose em D9?"**
   * Porque existe **inércia glicêmica interdiária** ($r = +0,35$ entre $\Delta\text{GL}_{t-1}$ e $\Delta\text{GL}_t$) e impacto do jantar/exercício da véspera. Nosso simulador faz um **rollout dinâmico de 3 passos (`D7 → D8 → D9`)**: melhorar `D7` reduz o patamar de entrada de `D8`, que por sua vez potencializa a redução final em `D9`.
3. **"Por que prever a variação ($\Delta\text{GL}$) em vez da glicose absoluta?"**
   * A glicose absoluta é dominada pelo diagnóstico basal (um diabético tipo 2 tem média ~150 mg/dL e um saudável ~93 mg/dL). Prever o $\Delta\text{GL}$ em relação à média `D1..D6` obriga a rede a aprender **o efeito causal das mudanças de dieta, crononutrição e exercício**, e não apenas memorizar quem é diabético.
4. **"Como saber se o Algoritmo Genético não 'enganou' a Rede Neural chutando valores absurdos?"**
   * Fizemos exatamente esse teste! Mostramos que um AG sem restrições pratica *Reward Hacking* (prescrevendo 0g de carboidrato, 0g de gordura e 4h de exercício). Corrigimos isso com três travas: (a) limites empíricos e calóricos baseados na Taxa Metabólica Basal individual (`Mifflin-St Jeor`), (b) penalidade de incerteza epistêmica entre as 5 redes neurais, e (c) **auditoria por um Juiz Independente (`RandomForestRegressor`)**, que confirmou queda glicêmica em **91,7% (11/12)** dos pacientes de teste!
5. **"Por que usar $\alpha \neq 0,5$ no Cruzamento Aritmético do AG?"**
   * Porque com $\alpha = 0,5$ os dois descendentes seriam idênticos (a média simples dos pais), destruindo a diversidade genética da população — exatamente como discutido nos slides de Algoritmo Genético!
