# Sistema de Recomendação Comportamental em Saúde — CGMacros v1.0.0

Projeto Final da disciplina de **Introdução à Inteligência Artificial**, unindo **Data-Centric AI**, **Rede Neural Artificial em Keras (*Wide & Deep*)**, **Algoritmo Genético** e **Recomendação Visual de Refeições (`KNN`)** sobre o conjunto de dados clínico **PhysioNet CGMacros v1.0.0** (*45 participantes: 15 saudáveis, 16 pré-diabéticos e 14 diabéticos tipo 2*).

---

## 1. Objetivo do Trabalho

Ler as informações multimodais de **6 dias consecutivos (`D1..D6`)** de um participante e recomendar **metas diárias de alimentação e atividade física para os próximos 3 dias (`D7..D9`)** de modo a **reduzir de forma segura e realista a glicose no último dia (`D9`)**.

### Como o Sistema Funciona (5 Passos no Notebook)
1. **Limpeza *Data-Centric* dos Dados:**
   - Classificação clínica oficial via hemoglobina glicada `HbA1c` (`< 5,7%` Saudável, `5,7%–6,4%` Pré-Diabetes, `>= 6,5%` Diabetes Tipo 2) + índice de saúde intestinal (`Metabolic Fitness` em `gut_health_test.csv`);
   - Fusão calibrada dos dois sensores contínuos de glicose (`FreeStyle Libre` e `Dexcom`), eliminando o degrau sistemático entre aparelhos;
   - Divisão entre **carboidratos diurnos (`< 17h`)** e **carboidratos noturnos (`>= 17h`)**, padronização dos minutos de exercício (`METs >= 4,5` no Fitbit) e filtro de dias com alimentação registrada (`>= 700 kcal`).
2. **12 Variáveis e Divisão Sem Vazamento:**
   - Divisão estratificada **por participante** (`32` pacientes para treino e `12` pacientes inéditos para teste — `4` de cada grupo clínico) com `SimpleImputer(strategy="median")` e `StandardScaler`.
   - **7 variáveis de Perfil e Histórico `D1..D6`:** `Idade`, `Sexo`, `IMC`, `HbA1c`, `Saúde Intestinal`, `Glicose Média D1..D6` e `Desvio-Padrão da Glicose D1..D6`.
   - **5 variáveis de Mudança Comportamental `D7..D9` (os 5 genes):** `Δ Carbo Diurno`, `Δ Carbo Noturno`, `Δ Proteína`, `Δ Gordura` e `Δ Exercício (min)`.
3. **Rede Neural Funcional em Keras (*Wide & Deep*):**
   - Comparada contra `Árvore de Decisão`, `Random Forest` e `Regressão Linear` via Validação Cruzada por participante (`GroupKFold`), alcançando o **menor erro de validação cruzada (`RMSE = 9,57 mg/dL`)** e **`R² = 0,80`** nos 12 pacientes inéditos no `D9`, usando `Dropout`, regularização `L2` e `EarlyStopping`.
4. **Algoritmo Genético de 5 Genes e 3 Níveis de Esforço:**
   - Evolui `[Carbo_dia, Carbo_noite, Proteína, Gordura, Exercício]` usando **Seleção por Torneio ($k=3$)**, **Elitismo**, **Cruzamento Aritmético ($\alpha = 0,35 \neq 0,5$)** e **Mutação Gaussiana**;
   - Avalia cada indivíduo por **3 regras claras**: *(1) reduzir a glicose prevista no `D9`*, *(2) manter segurança clínica (`glicose >= 85 mg/dL` e `1.300–2.400 kcal/dia`)* e *(3) respeitar o hábito `D1..D6`* nos modos **`Suave` (`-2,10 mg/dL`)**, **`Equilibrado` (`-3,62 mg/dL`)** e **`Intenso` (`-5,00 mg/dL`)**.
5. **Cardápio Visual `D7..D9` com Fotos Reais dos Pratos (`KNN`):**
   - Usa `NearestNeighbors` para traduzir os gramas recomendados pelo Algoritmo Genético em **9 refeições reais fotografadas** (`Café da Manhã`, `Almoço` e `Jantar`) do próprio estudo com baixo pico glicêmico pós-refeição.

---

## 2. Estrutura do Projeto

Todo o código está organizado de forma linear e comentada no notebook principal:

```text
├── data/
│   ├── CGMacros/                           # 45 pastas de participantes + bio.csv + gut_health_test.csv
│   └── DataDictionaries/                   # Dicionários oficiais do PhysioNet
├── outputs/
│   ├── figures/                            # As 4 figuras principais para a apresentação (.png)
│   ├── models/                             # Rede Neural treinada salva (modelo_glicose_rna.keras)
│   └── tables/                             # Métricas comparativas e recomendações dos 12 pacientes (.csv)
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
  * Mostre os 3 perfis clínicos separados pela `HbA1c` (`15 Saudáveis`, `16 Pré-Diabéticos`, `14 Diabéticos Tipo 2`) e explique os cuidados nos dados: fusão calibrada dos dois sensores (`Libre` + `Dexcom`), filtro de dias sem refeições anotadas e separação entre carboidrato diurno e noturno.
* **Slide 2 — Rede Neural *Wide & Deep* de 12 Atributos (`outputs/figures/fig2_avaliacao_modelos.png`):**
  * Explique a divisão **por participante** (`32` treino / `12` teste inéditos) para evitar vazamento de dados. Mostre que a Árvore de Decisão sofre *overfitting* (`RMSE = 13,60`), enquanto a **Rede Neural de 2 entradas em Keras** obteve o menor erro na validação cruzada (**`9,57 mg/dL`**) e **`R² = 0,80`** no `D9`, com curva de validação controlada pelo `EarlyStopping`.
* **Slide 3 — Algoritmo Genético de 5 Genes e 3 Níveis (`outputs/figures/fig3_algoritmo_genetico.png`):**
  * Mostre o cromossomo de **5 genes** (`Carbo Dia, Carbo Noite, Proteína, Gordura, Exercício`), a curva de convergência do *Fitness* ao longo das 50 gerações e os **3 níveis de esforço** (`Suave`, `Equilibrado` e `Intenso`), reduzindo em média até **`-5,0 mg/dL`** nos pré-diabéticos e diabéticos sem causar hipoglicemia nos saudáveis (`>= 85 mg/dL`).
* **Slide 4 — Cardápio Visual `D7..D9` com Fotos Reais (`outputs/figures/fig4_cardapio_visual_fotos.png`):**
  * Feche mostrando a aplicação prática: em vez de entregar apenas metas em gramas para o paciente, o `KNN` busca no catálogo real de fotos do estudo **9 refeições concretas** (Café, Almoço e Jantar de `D7` a `D9`) alinhadas às metas do Algoritmo Genético e com baixo pico glicêmico pós-refeição.

---

## 5. Perguntas Frequentes

1. **"Como vocês evitaram *overfitting* tendo apenas 45 participantes?"**
   * Fizemos a divisão entre treino (`32`) e teste (`12`) **por participante** (nunca misturando dias da mesma pessoa nos dois conjuntos), selecionamos **12 atributos clínicos e comportamentais** e aplicamos regularização (`Dropout + L2 + EarlyStopping`) em uma rede compacta (`12` e `6` neurônios).
2. **"Por que prever a variação da glicose ($\Delta\text{GL}$) em vez da glicose direta?"**
   * Porque um diabético já parte de ~`150 mg/dL` e um saudável de ~`95 mg/dL`. Prever quanto a glicose muda em relação à média `D1..D6` faz a Rede Neural focar no **efeito da alimentação e do exercício**, e não apenas memorizar o perfil basal.
3. **"Como garantir que o Algoritmo Genético não recomende restrições extremas ou irreais?"**
   * Pelas **Regras 2 e 3 do Fitness**: exigimos calorias diárias saudáveis (`1.300` a `2.400 kcal`), bloqueamos quedas abaixo de `85 mg/dL` (protegendo pacientes saudáveis contra hipoglicemia) e penalizamos mudanças radicais em relação ao hábito real `D1..D6`.
4. **"Por que usar $\alpha = 0,35$ (diferente de $0,5$) no Cruzamento Aritmético?"**
   * Porque se $\alpha = 0,5$, os dois filhos gerados seriam idênticos (a média exata dos dois pais), reduzindo a diversidade genética da população.
