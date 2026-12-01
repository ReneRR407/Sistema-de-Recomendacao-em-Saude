"""
Recomendador comportamental para D7..D9 usando Algoritmo Genético (AG).
Cada indivíduo (cromossomo) tem 18 genes: 3 dias (D7, D8, D9) x 6 hábitos diários.
Inclui também o modo `usar_restricoes=False` para demonstrar por que limites
básicos de saúde são necessários (evitar dietas irreais / extremas).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.feature_engineering import ACTION_COLS
from src.models import simulate_3day_rollout


@dataclass
class ResultadoAG:
    subject: int
    clinical_group: str
    clinical_group_pt: str
    usar_restricoes: bool
    plano_df: pd.DataFrame
    best_history: list
    mean_history: list
    base_gl_d1_d6: float
    actual_d9_gl: float
    habitual_d9_nn: float
    rec_d9_nn: float
    habitual_d9_rf: float
    rec_d9_rf: float
    habitual_traj: np.ndarray
    rec_traj: np.ndarray


def calcular_limites_treino(train_df):
    """Pega os percentis 5% e 95% de cada hábito no conjunto de treino."""
    limites = {}
    for col in ACTION_COLS:
        limites[col] = (float(train_df[col].quantile(0.05)), float(train_df[col].quantile(0.95)))
    return limites


def _vetor_habitual(patient_window):
    """Retorna o vetor médio dos 6 hábitos reais do participante em D1..D6."""
    b = patient_window["baseline_d1_d6"]
    hab = np.array(
        [
            b["hab_carbs_dia_g"],
            b["hab_carbs_noite_g"],
            b["hab_proteina_g"],
            b["hab_gordura_g"],
            b["hab_fibra_g"],
            b["hab_min_ativos"],
        ],
        dtype=float,
    )
    # Se o participante quase não anotou refeições em D1..D6, ajusta para um patamar mínimo realista
    cal = 4.0 * (hab[0] + hab[1]) + 4.0 * hab[2] + 9.0 * hab[3]
    if cal < 800.0:
        fator = 1600.0 / max(cal, 300.0)
        hab[:5] = hab[:5] * fator
    return hab


def _limites_individuo(hab, limites_treino, usar_restricoes):
    """Define os limites mínimo e máximo permitidos para cada um dos 6 genes."""
    if not usar_restricoes:
        # Sem travas realistas (usado apenas para demonstrar dietas extremas / reward hacking)
        low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        high = np.array([250.0, 200.0, 220.0, 160.0, 80.0, 240.0], dtype=float)
        return low, high

    q_low = np.array([limites_treino[c][0] for c in ACTION_COLS], dtype=float)
    q_high = np.array([limites_treino[c][1] for c in ACTION_COLS], dtype=float)

    # Permite variar até ~50% em relação ao hábito atual, dentro de limites saudáveis do dataset
    low = np.array(
        [
            max(q_low[0], hab[0] * 0.50, 35.0),
            max(q_low[1], hab[1] * 0.35, 10.0),
            max(q_low[2], hab[2] * 0.70, 50.0),
            max(q_low[3], hab[3] * 0.50, 30.0),
            max(q_low[4], hab[4] * 0.80, 15.0),
            max(q_low[5], hab[5] * 0.75, 15.0),
        ],
        dtype=float,
    )
    high = np.array(
        [
            min(q_high[0], max(hab[0] * 1.30, low[0] + 25.0)),
            min(q_high[1], max(hab[1] * 1.20, low[1] + 20.0)),
            min(q_high[2], max(hab[2] * 1.50, low[2] + 35.0), 180.0),
            min(q_high[3], max(hab[3] * 1.25, low[3] + 20.0)),
            min(q_high[4], max(hab[4] + 20.0, low[4] + 12.0), 45.0),
            min(q_high[5], max(hab[5] + 45.0, low[5] + 20.0), 140.0),
        ],
        dtype=float,
    )
    high = np.maximum(high, low + 5.0)
    return low, high


def avaliar_populacao(pop, patient_window, simulador, hab, usar_restricoes=True):
    """
    Calcula o fitness de cada plano candidato (maior = melhor).
      - Sem restrições: apenas minimiza a glicose prevista em D9.
      - Com restrições: minimiza a glicose em D9 + penaliza hipoglicemia, calorias extremas,
        excesso de carboidrato à noite e mudanças bruscas demais em relação ao hábito D1..D6.
    """
    traj = simulate_3day_rollout(patient_window, pop, simulador)  # (B, 3)
    gl_d9 = traj[:, 2]

    if not usar_restricoes:
        return -gl_d9, traj

    # 1. Objetivo principal: reduzir a glicose em D9 (com peso menor em D7 e D8)
    custo_glicose = 0.15 * traj[:, 0] + 0.25 * traj[:, 1] + 0.60 * gl_d9

    # 2. Trava de segurança: não deixar a glicose cair abaixo de 80 mg/dL (hipoglicemia)
    pen_hipo = 15.0 * np.maximum(80.0 - traj.min(axis=1), 0.0) ** 2

    # 3. Calorias diárias em uma faixa saudável (1.300 a 2.400 kcal)
    carbs_tot = pop[:, :, 0] + pop[:, :, 1]
    calorias = 4.0 * carbs_tot + 4.0 * pop[:, :, 2] + 9.0 * pop[:, :, 3]
    falta_cal = np.maximum(1300.0 - calorias, 0.0) / 100.0
    excesso_cal = np.maximum(calorias - 2400.0, 0.0) / 100.0
    pen_calorias = 5.0 * (falta_cal**2 + excesso_cal**2).mean(axis=1)

    # 4. Evitar excesso de carboidratos à noite (> 35% do total de carboidratos do dia)
    frac_noite = pop[:, :, 1] / np.maximum(carbs_tot, 1.0)
    pen_noite = 6.0 * np.maximum(frac_noite - 0.35, 0.0).mean(axis=1)

    # 5. Penalidade de aderência: evita planos muito distantes da rotina real do paciente
    escalas = np.array([45.0, 35.0, 30.0, 25.0, 12.0, 30.0]).reshape(1, 1, 6)
    mudanca = np.abs(pop - hab.reshape(1, 1, 6)) / escalas
    pen_esforco = 3.5 * mudanca.mean(axis=(1, 2))

    custo_total = custo_glicose + pen_hipo + pen_calorias + pen_noite + pen_esforco
    return -custo_total, traj


def run_genetic_recommender(
    patient_window,
    sim_nn,
    sim_rf,
    limites_treino,
    usar_restricoes=True,
    pop_size=60,
    n_generations=50,
    crossover_prob=0.85,
    mutation_prob=0.25,
    n_elite=4,
    seed=42,
):
    """Executa o ciclo completo do Algoritmo Genético para gerar o plano D7..D9."""
    rng = np.random.RandomState(seed + int(patient_window["subject"]))
    hab = _vetor_habitual(patient_window)
    low, high = _limites_individuo(hab, limites_treino, usar_restricoes)
    amplitude = (high - low).reshape(1, 1, 6)

    # 1. População inicial: metade perto do hábito atual + metade aleatória nos limites
    n_local = pop_size // 2
    pop_local = hab.reshape(1, 1, 6) + rng.normal(0.0, 0.20, size=(n_local, 3, 6)) * amplitude
    pop_aleat = rng.uniform(low.reshape(1, 1, 6), high.reshape(1, 1, 6), size=(pop_size - n_local, 3, 6))
    pop = np.clip(np.vstack([pop_local, pop_aleat]), low.reshape(1, 1, 6), high.reshape(1, 1, 6))

    best_history = []
    mean_history = []

    for gen in range(n_generations):
        fitness, _ = avaliar_populacao(pop, patient_window, sim_nn, hab, usar_restricoes=usar_restricoes)
        best_history.append(float(np.max(fitness)))
        mean_history.append(float(np.mean(fitness)))

        # 2. Elitismo: preserva os melhores planos sem alteração
        elite_idx = np.argsort(fitness)[::-1][:n_elite]
        nova_pop = [pop[i].copy() for i in elite_idx]

        while len(nova_pop) < pop_size:
            # 3. Seleção por Torneio (k = 3)
            c1 = rng.choice(pop_size, size=3, replace=False)
            c2 = rng.choice(pop_size, size=3, replace=False)
            pai1 = pop[c1[np.argmax(fitness[c1])]]
            pai2 = pop[c2[np.argmax(fitness[c2])]]

            # 4. Cruzamento Aritmético com alpha != 0.5 (evita gerar dois filhos idênticos)
            if rng.rand() < crossover_prob:
                alpha = rng.uniform(0.20, 0.40)
                filho1 = alpha * pai1 + (1.0 - alpha) * pai2
                filho2 = alpha * pai2 + (1.0 - alpha) * pai1
            else:
                filho1, filho2 = pai1.copy(), pai2.copy()

            # 5. Mutação Gaussiana com intensidade decrescente ao longo das gerações
            fator_gen = 1.0 - 0.7 * (gen / max(n_generations - 1, 1))
            for filho in (filho1, filho2):
                if rng.rand() < mutation_prob:
                    mask = rng.rand(3, 6) < 0.35
                    ruido = rng.normal(0.0, 0.15 * fator_gen, size=(3, 6)) * amplitude[0]
                    filho[mask] += ruido[mask]

            nova_pop.append(filho1)
            if len(nova_pop) < pop_size:
                nova_pop.append(filho2)

        pop = np.clip(np.array(nova_pop, dtype=float), low.reshape(1, 1, 6), high.reshape(1, 1, 6))

    # Avaliação final na Rede Neural e conferência cruzada no Random Forest
    fit_final, traj_final = avaliar_populacao(pop, patient_window, sim_nn, hab, usar_restricoes=usar_restricoes)
    melhor_i = int(np.argmax(fit_final))
    melhor_plano = pop[melhor_i : melhor_i + 1]  # (1, 3, 6)
    plano_hab = np.tile(hab, (1, 3, 1))

    hab_traj_nn = simulate_3day_rollout(patient_window, plano_hab, sim_nn)[0]
    rec_traj_nn = traj_final[melhor_i]
    hab_traj_rf = simulate_3day_rollout(patient_window, plano_hab, sim_rf)[0]
    rec_traj_rf = simulate_3day_rollout(patient_window, melhor_plano, sim_rf)[0]

    plano_df = pd.DataFrame(melhor_plano[0], columns=ACTION_COLS)
    plano_df.insert(0, "day_label", ["D7", "D8", "D9"])
    plano_df["carbs_totais_g"] = plano_df["carbs_dia_g"] + plano_df["carbs_noite_g"]
    plano_df["calorias_kcal"] = (
        4.0 * plano_df["carbs_totais_g"] + 4.0 * plano_df["proteina_g"] + 9.0 * plano_df["gordura_g"]
    )
    plano_df["pred_gl_mean"] = rec_traj_nn

    return ResultadoAG(
        subject=int(patient_window["subject"]),
        clinical_group=str(patient_window["clinical_group"]),
        clinical_group_pt=str(patient_window["clinical_group_pt"]),
        usar_restricoes=usar_restricoes,
        plano_df=plano_df,
        best_history=best_history,
        mean_history=mean_history,
        base_gl_d1_d6=float(patient_window["baseline_d1_d6"]["base_gl_mean"]),
        actual_d9_gl=float(patient_window["actual_d9_gl"]),
        habitual_d9_nn=float(hab_traj_nn[2]),
        rec_d9_nn=float(rec_traj_nn[2]),
        habitual_d9_rf=float(hab_traj_rf[2]),
        rec_d9_rf=float(rec_traj_rf[2]),
        habitual_traj=hab_traj_nn,
        rec_traj=rec_traj_nn,
    )
