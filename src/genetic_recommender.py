"""
Módulo de Recomendação Comportamental Prescritiva via Algoritmo Genético (D7..D9 -> D9).
Implementa integralmente o ciclo evolutivo dos slides de Algoritmo Genético:
  - Cromossomo numérico de 21 genes (7 variáveis comportamentais x 3 dias: D7, D8, D9)
  - Inicialização híbrida (vizinhança habitual D1..D6 + exploração global)
  - Seleção por Torneio (ou Roleta) + Elitismo
  - Cruzamento Aritmético (alpha != 0.5) combinado a Cruzamento de Dois Pontos
  - Mutação Gaussiana Não-Uniforme (variância decrescente ao longo das gerações)
  - Função de Fitness Clínica Multiobjetivo incorporando:
      * Ideia 2: 3 Perfis de Esforço / Fronteira de Pareto (Suave, Equilibrado, Intenso)
      * Ideia 3: Crononutrição (redistribuição diurna vs. noturna) + Atividade Pós-Prandial
      * Ideia 5: Personalização por Perfil Metabólico (HbA1c/IMC/TMB) e Saúde Intestinal
      * Modo 'sem_restricoes' para demonstrar empiricamente o problema de Reward Hacking
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.feature_engineering import ACTION_COLS
from src.models import (
    IndependentTreeJudge,
    WideDeepEnsemblePredictor,
    simulate_3day_rollout_batch,
)


EFFORT_MODES = {
    "suave": {
        "label_pt": "Suave (Alta Aderência)",
        "lambda_effort": 0.55,
        "max_rel_change": 0.30,
        "max_extra_act_min": 22.0,
    },
    "equilibrado": {
        "label_pt": "Equilibrado (Recomendado)",
        "lambda_effort": 0.16,
        "max_rel_change": 0.55,
        "max_extra_act_min": 45.0,
    },
    "intenso": {
        "label_pt": "Intenso (Máximo Impacto Seguro)",
        "lambda_effort": 0.04,
        "max_rel_change": 0.80,
        "max_extra_act_min": 75.0,
    },
}


@dataclass
class GARecommendationResult:
    subject: int
    clinical_group: str
    mode: str
    best_plan_df: pd.DataFrame
    fitness_history: List[float]
    mean_fitness_history: List[float]
    baseline_d1_d6_gl: float
    actual_d9_gl: float
    habitual_pred_d9_gl: float
    recommended_pred_d9_gl: float
    recommended_pred_d9_p95: float
    recommended_pred_d9_std: float
    judge_habitual_d9_gl: float
    judge_recommended_d9_gl: float
    pred_traj_d7_d9: np.ndarray
    habitual_traj_d7_d9: np.ndarray
    effort_score: float
    daily_calories_mean: float


def compute_behavioral_effort_score(
    plans_batch: np.ndarray, habitual_vec: np.ndarray
) -> np.ndarray:
    """
    Calcula um índice de esforço de mudança de hábito (escala 0 a ~100) comparando o plano
    proposto em D7..D9 ao comportamento habitual real do participante em D1..D6.
    """
    # Escalas típicas clinicamente significativas para cada um dos 7 genes
    scales = np.array([45.0, 35.0, 30.0, 25.0, 12.0, 30.0, 20.0], dtype=float)
    weights = np.array([1.0, 1.1, 0.9, 0.8, 0.9, 1.3, 1.1], dtype=float)
    weights = weights / weights.sum()

    diff = np.abs(plans_batch - habitual_vec.reshape(1, 1, 7)) / scales.reshape(1, 1, 7)
    weighted_day = (diff * weights.reshape(1, 1, 7)).sum(axis=2)  # (B, 3)
    return weighted_day.mean(axis=1) * 35.0


def _get_habitual_vector(patient_window: Dict[str, object]) -> np.ndarray:
    base = patient_window["baseline_d1_d6"]
    prof = patient_window["profile_row"]
    bmr = float(prof["bmr_kcal"])

    ec = float(base["hab_early_carbs_g"])
    lc = float(base["hab_late_carbs_g"])
    pr = float(base["hab_protein_g"])
    fa = float(base["hab_fat_g"])
    fi = float(base["hab_fiber_g"])
    hab_cal = 4.0 * (ec + lc) + 4.0 * pr + 9.0 * fa

    # Caso raro em que todos os dias D1..D6 tiveram subnotificação severa, ancora na TMB
    if hab_cal < 700.0:
        scale = (1.15 * bmr) / max(hab_cal, 300.0)
        ec, lc, pr, fa, fi = ec * scale, lc * scale, max(pr * scale, 55.0), max(fa * scale, 45.0), max(fi * scale, 12.0)

    act = float(np.clip(base["hab_active_minutes"], 5.0, 140.0))
    pm_act = float(np.clip(base["hab_post_meal_active_min"], 0.0, act))
    return np.array([ec, lc, pr, fa, fi, act, pm_act], dtype=float)


def _build_gene_bounds(
    patient_window: Dict[str, object], mode: str, train_quantiles: Dict[str, Tuple[float, float]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Define limites inferiores e superiores fisiológicos e estatísticos (percentis do dataset)."""
    if mode == "sem_restricoes":
        # Limites amplos sem travas fisiológicas para demonstrar Reward Hacking / extrapolação
        low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        high = np.array([260.0, 200.0, 220.0, 180.0, 90.0, 240.0, 180.0], dtype=float)
        return low, high

    prof = patient_window["profile_row"]
    hab = _get_habitual_vector(patient_window)
    wt_kg = float(prof["weight_kg"])
    cfg = EFFORT_MODES[mode]
    rel = cfg["max_rel_change"]
    extra_act = cfg["max_extra_act_min"]

    q_low = np.array([train_quantiles[c][0] for c in ACTION_COLS], dtype=float)
    q_high = np.array([train_quantiles[c][1] for c in ACTION_COLS], dtype=float)

    # Limites personalizados combinando percentis reais do CGMacros + raio do modo de esforço
    low = np.array(
        [
            max(q_low[0], hab[0] * (1.0 - rel), 35.0),
            max(q_low[1], hab[1] * (1.0 - min(rel + 0.15, 0.85)), 10.0),
            max(q_low[2], 0.85 * wt_kg, hab[2] * (1.0 - 0.35), 45.0),
            max(q_low[3], hab[3] * (1.0 - rel), 30.0),
            max(q_low[4], hab[4] * 0.80, 14.0),
            max(q_low[5], hab[5] * 0.75, 15.0),
            max(q_low[6], hab[6] * 0.75, 8.0),
        ],
        dtype=float,
    )
    high = np.array(
        [
            min(q_high[0], max(hab[0] * (1.0 + rel * 0.6), low[0] + 25.0)),
            min(q_high[1], max(hab[1] * (1.0 + rel * 0.4), low[1] + 20.0)),
            min(q_high[2], 2.1 * wt_kg, max(hab[2] * (1.0 + rel + 0.25), low[2] + 35.0)),
            min(q_high[3], max(hab[3] * (1.0 + rel * 0.5), low[3] + 25.0)),
            min(q_high[4], 46.0, max(hab[4] + 22.0, low[4] + 14.0)),
            min(q_high[5], 150.0, max(hab[5] + extra_act, low[5] + 20.0)),
            min(q_high[6], 95.0, max(hab[6] + extra_act * 0.75, low[6] + 15.0)),
        ],
        dtype=float,
    )
    high = np.maximum(high, low + 5.0)
    return low, high


def _repair_chromosomes(pop: np.ndarray, low: np.ndarray, high: np.ndarray, mode: str) -> np.ndarray:
    """Garante limites dos genes e consistência física (ex.: atividade pós-refeição <= atividade total)."""
    repaired = np.clip(pop, low.reshape(1, 1, 7), high.reshape(1, 1, 7))
    if mode != "sem_restricoes":
        # Atividade pós-refeição não pode superar minutos ativos totais do dia
        repaired[:, :, 6] = np.minimum(repaired[:, :, 6], repaired[:, :, 5])
        # Fibra fisicamente compatível com total de carboidratos + vegetais fibrosos
        tot_carbs = repaired[:, :, 0] + repaired[:, :, 1]
        repaired[:, :, 4] = np.minimum(repaired[:, :, 4], 0.55 * tot_carbs + 8.0)
    return repaired


def evaluate_population_fitness(
    pop: np.ndarray,
    patient_window: Dict[str, object],
    predictor: WideDeepEnsemblePredictor,
    mode: str = "equilibrado",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Avalia vetorizadamente a população de planos (B, 3, 7).
    Maximiza Fitness = Benefício Glicêmico Clínico - Penalidades Fisiológicas, Aderência e Incerteza.
    """
    rollout = simulate_3day_rollout_batch(patient_window, pop, predictor)
    d9_gl = rollout["d9_gl_mean"]
    d9_p95 = rollout["d9_gl_p95"]
    d9_std = rollout["d9_gl_std"]
    gl_traj = rollout["gl_mean_traj"]

    if mode == "sem_restricoes":
        # Fitness ingênuo: apenas minimizar a glicose média prevista em D9 sem restrições humanas!
        fitness = -d9_gl
        return fitness, rollout

    prof = patient_window["profile_row"]
    base = patient_window["baseline_d1_d6"]
    grp = str(patient_window["clinical_group"])
    bmr = float(prof["bmr_kcal"])
    bmi = float(prof["BMI"])
    gut_idx = float(prof["gut_metabolic_index"]) if pd.notna(prof["gut_metabolic_index"]) else 2.0
    base_gl = float(base["base_gl_mean"])
    hab_vec = _get_habitual_vector(patient_window)

    # 1. Objetivo Glicêmico Personalizado por Grupo Clínico (Ideia 5)
    # Média ponderada dando maior peso a D9 (objetivo explícito do enunciado) + trajetória D7..D8 + pico P95
    if grp == "Healthy":
        # Em adultos saudáveis: reduzir suavemente excursões e estabilizar em faixa ótima (>= 82 mg/dL)
        sweet_spot = np.clip(base_gl - 4.0, 82.0, 94.0)
        above_sweet = np.maximum(d9_gl - sweet_spot, 0.0)
        glycemic_cost = 1.25 * above_sweet + 0.35 * (d9_gl - sweet_spot) ** 2 / 25.0 + 0.30 * (d9_p95 - 115.0).clip(0.0)
    else:
        # Em Pré-Diabetes e Diabetes Tipo 2: reduzir firmemente D9, trajetória D7..D8 e picos pós-prandiais
        traj_mean = 0.15 * gl_traj[:, 0] + 0.25 * gl_traj[:, 1] + 0.60 * d9_gl
        glycemic_cost = 1.35 * traj_mean + 0.28 * d9_p95

    # 2. Penalidade rigorosa contra Hipoglicemia (< 80 mg/dL em qualquer dia D7..D9)
    min_gl_any_day = gl_traj.min(axis=1)
    hypo_pen = 18.0 * np.maximum(80.0 - min_gl_any_day, 0.0) ** 2

    # 3. Adequação Calórica e Nutricional baseada na TMB individual (Mifflin-St Jeor de bio.csv)
    tot_carbs = pop[:, :, 0] + pop[:, :, 1]
    daily_cal = 4.0 * tot_carbs + 4.0 * pop[:, :, 2] + 9.0 * pop[:, :, 3]  # (B, 3)

    min_cal_ratio = 0.95 if bmi >= 27.0 else 1.05
    max_cal_ratio = 1.35 if bmi >= 27.0 else 1.50
    min_cal = max(min_cal_ratio * bmr, 1200.0)
    max_cal = max(max_cal_ratio * bmr, min_cal + 350.0)

    cal_low_violation = np.maximum(min_cal - daily_cal, 0.0) / 100.0
    cal_high_violation = np.maximum(daily_cal - max_cal, 0.0) / 100.0
    cal_pen = 6.5 * (cal_low_violation**2 + cal_high_violation**2).mean(axis=1)

    # 4. Crononutrição (Ideia 3) e Estímulo ao Microbioma Intestinal (Ideia 5)
    late_share = pop[:, :, 1] / np.maximum(tot_carbs, 1.0)
    chrono_pen = 8.0 * np.maximum(late_share - 0.32, 0.0).mean(axis=1)

    target_fiber = 28.0 if gut_idx < 2.1 else 22.0
    fiber_deficit = np.maximum(target_fiber - pop[:, :, 4], 0.0) / 10.0
    gut_fiber_pen = 2.5 * (fiber_deficit**2).mean(axis=1)

    # 5. Suavidade entre dias consecutivos D7, D8 e D9 (plano coerente de 3 dias)
    day_diffs = np.abs(np.diff(pop, axis=1)) / np.array([40.0, 30.0, 25.0, 20.0, 10.0, 25.0, 15.0]).reshape(1, 1, 7)
    smooth_pen = 2.0 * day_diffs.mean(axis=(1, 2))

    # 6. Custo de Esforço / Aderência Comportamental (Ideia 2: controla Suave vs Equilibrado vs Intenso)
    effort = compute_behavioral_effort_score(pop, hab_vec)
    lam_eff = EFFORT_MODES[mode]["lambda_effort"]
    effort_pen = lam_eff * effort

    # 7. Penalidade de Incerteza Epistêmica do Comitê de Redes Neurais (anti Out-of-Distribution)
    ood_pen = 0.85 * d9_std

    total_cost = glycemic_cost + hypo_pen + cal_pen + chrono_pen + gut_fiber_pen + smooth_pen + effort_pen + ood_pen
    fitness = -total_cost
    rollout["effort_score"] = effort
    return fitness, rollout


def run_genetic_recommender(
    patient_window: Dict[str, object],
    predictor: WideDeepEnsemblePredictor,
    judge: IndependentTreeJudge,
    train_quantiles: Dict[str, Tuple[float, float]],
    mode: str = "equilibrado",
    pop_size: int = 90,
    n_generations: int = 65,
    crossover_prob: float = 0.85,
    mutation_prob: float = 0.30,
    n_elite: int = 6,
    selection_method: str = "tournament",
    seed: int = 42,
) -> GARecommendationResult:
    """
    Executa o Algoritmo Genético para encontrar o plano comportamental ótimo de 3 dias (D7..D9)
    visando reduzir de forma segura e personalizada a glicose em D9.
    """
    rng = np.random.RandomState(seed + int(patient_window["subject"]))
    hab_vec = _get_habitual_vector(patient_window)
    low, high = _build_gene_bounds(patient_window, mode, train_quantiles)

    # 1. Inicialização Híbrida da População (B, 3, 7)
    n_local = pop_size // 2
    n_global = pop_size - n_local

    spread = (high - low).reshape(1, 1, 7)
    pop_local = hab_vec.reshape(1, 1, 7) + rng.normal(0.0, 0.22, size=(n_local, 3, 7)) * spread
    pop_global = rng.uniform(low.reshape(1, 1, 7), high.reshape(1, 1, 7), size=(n_global, 3, 7))
    pop = _repair_chromosomes(np.vstack([pop_local, pop_global]), low, high, mode)

    best_history: List[float] = []
    mean_history: List[float] = []

    for gen in range(n_generations):
        fitness, _ = evaluate_population_fitness(pop, patient_window, predictor, mode=mode)
        best_history.append(float(np.max(fitness)))
        mean_history.append(float(np.mean(fitness)))

        # Elitismo (Slide: Seleção 1 - Método Elitista)
        elite_idx = np.argsort(fitness)[::-1][:n_elite]
        new_pop = [pop[i].copy() for i in elite_idx]

        # Seleção de Pais: Torneio ou Roleta (Slides: Seleção 2 e 3)
        if selection_method == "roulette":
            shifted = fitness - fitness.min() + 1e-3
            probs = shifted / shifted.sum()

        while len(new_pop) < pop_size:
            if selection_method == "roulette":
                p1_idx, p2_idx = rng.choice(pop_size, size=2, replace=False, p=probs)
            else:
                # Torneio de tamanho k=4
                cand1 = rng.choice(pop_size, size=4, replace=False)
                cand2 = rng.choice(pop_size, size=4, replace=False)
                p1_idx = cand1[np.argmax(fitness[cand1])]
                p2_idx = cand2[np.argmax(fitness[cand2])]

            parent1 = pop[p1_idx]
            parent2 = pop[p2_idx]

            # Cruzamento (Slides: Cruzamento Aritmético alpha != 0.5 + Dois Pontos)
            if rng.rand() < crossover_prob:
                if rng.rand() < 0.70:
                    # Cruzamento Aritmético com alpha em [0.15, 0.38] U [0.62, 0.85] (evitando alpha=0.5!)
                    alpha = rng.uniform(0.15, 0.38) if rng.rand() < 0.5 else rng.uniform(0.62, 0.85)
                    child1 = alpha * parent1 + (1.0 - alpha) * parent2
                    child2 = alpha * parent2 + (1.0 - alpha) * parent1
                else:
                    # Cruzamento de Dois Pontos sobre o cromossomo achatado (21 genes)
                    f1 = parent1.ravel().copy()
                    f2 = parent2.ravel().copy()
                    pt1, pt2 = sorted(rng.choice(21, size=2, replace=False))
                    f1[pt1:pt2], f2[pt1:pt2] = f2[pt1:pt2].copy(), f1[pt1:pt2].copy()
                    child1 = f1.reshape(3, 7)
                    child2 = f2.reshape(3, 7)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Mutação Gaussiana Não-Uniforme (variância diminui ao avançar as gerações)
            decay = 1.0 - 0.75 * (gen / max(n_generations - 1, 1))
            for child in (child1, child2):
                if rng.rand() < mutation_prob:
                    gene_mask = rng.rand(3, 7) < 0.35
                    if not gene_mask.any():
                        gene_mask[rng.randint(0, 3), rng.randint(0, 7)] = True
                    noise = rng.normal(0.0, 0.16 * decay, size=(3, 7)) * spread[0]
                    child[gene_mask] += noise[gene_mask]

            new_pop.append(child1)
            if len(new_pop) < pop_size:
                new_pop.append(child2)

        pop = _repair_chromosomes(np.array(new_pop, dtype=float), low, high, mode)

    # Avaliação final e auditoria cruzada com o Juiz Independente (Random Forest)
    final_fit, final_rollout = evaluate_population_fitness(pop, patient_window, predictor, mode=mode)
    best_i = int(np.argmax(final_fit))
    best_plan = pop[best_i : best_i + 1]  # (1, 3, 7)

    hab_plan = np.tile(hab_vec, (1, 3, 1))  # (1, 3, 7)
    hab_roll_nn = simulate_3day_rollout_batch(patient_window, hab_plan, predictor)

    judge_rec = simulate_3day_rollout_batch(patient_window, best_plan, judge)
    judge_hab = simulate_3day_rollout_batch(patient_window, hab_plan, judge)

    plan_df = pd.DataFrame(best_plan[0], columns=ACTION_COLS)
    plan_df.insert(0, "day_label", ["D7", "D8", "D9"])
    plan_df["total_carbs_g"] = plan_df["early_carbs_g"] + plan_df["late_carbs_g"]
    plan_df["calories_kcal"] = (
        4.0 * plan_df["total_carbs_g"] + 4.0 * plan_df["protein_g"] + 9.0 * plan_df["fat_g"]
    )
    plan_df["pred_gl_mean"] = final_rollout["gl_mean_traj"][best_i]
    plan_df["pred_gl_p95"] = final_rollout["gl_p95_traj"][best_i]

    eff_val = float(compute_behavioral_effort_score(best_plan, hab_vec)[0])

    return GARecommendationResult(
        subject=int(patient_window["subject"]),
        clinical_group=str(patient_window["clinical_group"]),
        mode=mode,
        best_plan_df=plan_df,
        fitness_history=best_history,
        mean_fitness_history=mean_history,
        baseline_d1_d6_gl=float(patient_window["baseline_d1_d6"]["base_gl_mean"]),
        actual_d9_gl=float(patient_window["actual_d9_gl_mean"]),
        habitual_pred_d9_gl=float(hab_roll_nn["d9_gl_mean"][0]),
        recommended_pred_d9_gl=float(final_rollout["d9_gl_mean"][best_i]),
        recommended_pred_d9_p95=float(final_rollout["d9_gl_p95"][best_i]),
        recommended_pred_d9_std=float(final_rollout["d9_gl_std"][best_i]),
        judge_habitual_d9_gl=float(judge_hab["d9_gl_mean"][0]),
        judge_recommended_d9_gl=float(judge_rec["d9_gl_mean"][0]),
        pred_traj_d7_d9=final_rollout["gl_mean_traj"][best_i].copy(),
        habitual_traj_d7_d9=hab_roll_nn["gl_mean_traj"][0].copy(),
        effort_score=round(eff_val, 2),
        daily_calories_mean=round(float(plan_df["calories_kcal"].mean()), 1),
    )


def compute_train_action_quantiles(
    train_df: pd.DataFrame, q_low: float = 0.03, q_high: float = 0.97
) -> Dict[str, Tuple[float, float]]:
    """Extrai o envelope empírico (percentis 3% a 97%) das variáveis de ação no conjunto de treino."""
    quantiles: Dict[str, Tuple[float, float]] = {}
    for col in ACTION_COLS:
        lo = float(train_df[col].quantile(q_low))
        hi = float(train_df[col].quantile(q_high))
        quantiles[col] = (lo, hi)
    return quantiles
