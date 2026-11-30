# Sistema de Recomendação Comportamental em Saúde — CGMacros v1.0.0

Projeto Final da disciplina de **Introdução à Inteligência Artificial**, unindo **Data-Centric AI**, **Rede Neural `Sequential` em Keras**, **Algoritmo Genético** e **Recomendação Visual de Refeições (`KNN`)** sobre o conjunto de dados clínico **PhysioNet CGMacros v1.0.0** (*45 participantes: 15 saudáveis, 16 pré-diabéticos e 14 diabéticos tipo 2*).

---

## 1. Objetivo do Trabalho

Ler as informações de **6 dias consecutivos (`D1..D6`)** de um participante e recomendar **metas diárias de alimentação e exercício físico para os próximos 3 dias (`D7..D9`)** de modo a **reduzir de forma segura e realista a glicose no último dia (`D9`)**.

### Como o Sistema Funciona (5 Passos no Notebook)
1. **Limpeza *Data-Centric* dos Dados:**
   - Classificação clínica oficial via hemoglobina glicada `HbA1c` (`< 5,7%` Saudável, `5,7%–6,4%` Pré-Diabetes, `>= 6,5%` Diabetes Tipo 2);
   - Uso direto do sensor contínuo `Libre GL`, padronização de minutos ativos diários via `Calories (Activity)` / `METs` e filtro de dias com alimentação registrada (`>= 700 kcal`).
2. **8 Variáveis Diretas e Divisão Sem Vazamento:**
   - Divisão estratificada **por participante** (`32` pacientes para treino e `12` pacientes inéditos para teste — `4` de cada grupo clínico) com um único `Pipeline([SimpleImputer, StandardScaler])`.
   - **4 variáveis de Perfil e Histórico `D1..D6`:** `idade`, `imc`, `hba1c` e `gl_d1_d6`.
   - **4 variáveis de Comportamento `D7..D9` (os 4 genes):** `carbo`, `proteina`, `gordura` e `exercicio`.
3. **Rede Neural `Sequential` em Keras:**
   - Comparada contra `Regressão Linear`, `Árvore de Decisão` e `Random Forest` prevendo diretamente a glicose esperada no `D9` (`mg/dL`).
   - Rede `Sequential` simples (`16 -> 8 -> 1` neurônios com regularização `L2` e `EarlyStopping`), alcançando `RMSE = 14,54 mg/dL`, `MAE = 11,91 mg/dL` e `R² = 0,751` nos 12 pacientes inéditos, aprendendo o sinal fisiológico correto de cada variável (`+carbo/+gordura` elevam a glicemia; `+proteína/+exercício` reduzem).
4. **Algoritmo Genético de 4 Genes (Modo Único):**
   - Evolui `[carbo, proteina, gordura, exercicio]` usando **Seleção por Torneio ($k=3$)**, **Elitismo**, **Cruzamento Aritmético ($\alpha = 0,35 \neq 0,5$)** e **Mutação Gaussiana**;
   - Avalia cada indivíduo por **3 regras claras**: *(1) reduzir a glicose prevista no `D9`*, *(2) manter segurança clínica (`glicose >= 85 mg/dL` e `1.300–2.400 kcal/dia`)* e *(3) respeitar o hábito `D1..D6` dentro de ±30%*;
   - Avaliado em 3 pacientes representativos do conjunto de teste: **Diabetes Tipo 2 (`-10,95 mg/dL`)**, **Pré-Diabetes (`-5,41 mg/dL`)** e **Saudável (`+7,10 mg/dL`, proteção contra queda abaixo de `85 mg/dL`)**.
5. **Cardápio Visual `D7..D9` com Fotos Reais dos Pratos (`KNN`):**
   - Usa `NearestNeighbors` para traduzir as metas evoluídas pelo Algoritmo Genético em **9 refeições reais fotografadas** (`Café da Manhã`, `Almoço` e `Jantar`) do próprio estudo com baixo pico glicêmico pós-refeição (`<= 45 mg/dL`).

---

## 2. Estrutura do Projeto

Todo o código está organizado de forma linear e comentada no notebook principal (com código Python 100% sem acentos):

```text
├── data/
│   ├── CGMacros/                           # 45 pastas de participantes + bio.csv
│   └── DataDictionaries/                   # Dicionários oficiais do PhysioNet
├── outputs/
│   ├── figures/                            # As 4 figuras principais para a apresentação (.png)
│   ├── models/                             # Rede Neural treinada salva (modelo_glicose_rna.keras)
│   └── tables/                             # Métricas e recomendações nos perfis de teste (.csv)
├── Projeto_Final_CGMacros_IA.ipynb         # Notebook principal completo e executado
├── requirements.txt                        # Dependências Python
└── README.md                               # Documentação e Roteiro de Apresentação
```

---

## 3. Como Abrir e Executar

```powershell
# Ativar o ambiente virtual no PowerShell
.\.venv\Scripts\Activate.ps1

# Abrir no Jupyter Lab (ou abrir diretamente no VS Code)
jupyter lab Projeto_Final_CGMacros_IA.ipynb
```

---

## 4. Roteiro de Apresentação (4 Slides = As 4 Figuras)

* **Slide 1 — Dados e Abordagem *Data-Centric* (`outputs/figures/fig1_exploracao_dados.png`):**
  * Mostre os 3 perfis clínicos separados pela `HbA1c` (`15 Saudáveis`, `16 Pré-Diabéticos`, `14 Diabéticos Tipo 2`) e o efeito médio de reduzir carboidratos e praticar mais exercício na glicose do próprio paciente.
* **Slide 2 — Modelos Clássicos vs. Rede Neural `Sequential` (`outputs/figures/fig2_avaliacao_modelos.png`):**
  * Explique a divisão **por participante** (`32` treino / `12` teste inéditos) e o `Pipeline` único com `8` variáveis diretas, mostrando a curva de aprendizado estável (`Treino` vs. `Validação`) e os pontos reais vs. previstos no `D9` (`R² = 0,75`).
* **Slide 3 — Algoritmo Genético de 4 Genes (`outputs/figures/fig3_algoritmo_genetico.png`):**
  * Mostre o cromossomo `[Carbo, Proteína, Gordura, Exercício]`, a curva de convergência do *Fitness* em 50 gerações e a trajetória `D1..D6 -> D9` nos 3 perfis clínicos (redução no diabético e pré-diabético, com proteção clínica no saudável).
* **Slide 4 — Cardápio Visual `D7..D9` com Fotos Reais (`outputs/figures/fig4_cardapio_visual_fotos.png`):**
  * Feche mostrando a aplicação prática: o `KNN` busca no catálogo real de fotos do estudo **9 refeições concretas** (Café, Almoço e Jantar de `D7` a `D9`) alinhadas às metas do Algoritmo Genético e com baixo pico glicêmico pós-refeição.

---

## 5. Perguntas Frequentes

1. **"Como vocês evitaram vazamento de dados tendo apenas 45 participantes?"**
   * Fizemos a divisão entre treino (`32`) e teste (`12`) **por participante** (nunca misturando dias da mesma pessoa nos dois conjuntos), usamos apenas **8 atributos diretos** e aplicamos regularização `L2` + `EarlyStopping` na rede `Sequential`.
2. **"Por que usar uma Rede Neural se Árvore/Random Forest também deram bom R²?"**
   * Árvores produzem predições em degraus constantes (o que atrapalha a busca contínua do Algoritmo Genético), enquanto a Rede Neural cria uma **superfície contínua e suave** onde aumentar carboidrato sobe a glicemia e aumentar proteína ou exercício reduz a glicemia.
3. **"Como garantir que o Algoritmo Genético não recomende restrições extremas ou hipoglicemia?"**
   * Pelas **Regras 2 e 3 do Fitness**: exigimos calorias diárias entre `1.300` e `2.400 kcal`, bloqueamos quedas abaixo de `85 mg/dL` e limitamos as alterações a no máximo `±30%` do hábito real `D1..D6`.
4. **"Por que usar $\alpha = 0,35$ (diferente de $0,5$) no Cruzamento Aritmético?"**
   * Porque se $\alpha = 0,5$, os dois filhos gerados seriam idênticos (a média exata dos dois pais), reduzindo a diversidade genética da população.
