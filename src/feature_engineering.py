"""
Módulo de Engenharia de Atributos (Data-Centric AI + Sinais Temporais + Crononutrição).
Implementa:
  1. Extração diária de métricas de sinal CGM (média, DP, pico P95, TIR, energia AUC, entropia e FFT).
  2. Atributos comportamentais de crononutrição (carboidratos diurnos vs. noturnos) e atividade pós-prandial.
  3. Construção do dataset Autoregressivo Diário (transições t-2, t-1 -> t) com filtragem Data-Centric
     de dias com subnotificação alimentar, e janelas completas de 9 dias (D1..D6 -> D7..D9).
  4. Divisão estratificada por participante (sem vazamento temporal/indivíduo entre treino e teste).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import entropy as shannon_entropy
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


ACTION_COLS = [
    "early_carbs_g",         # Carboidratos antes das 17h (Café + Almoço + lanches diurnos)
    "late_carbs_g",          # Carboidratos após as 17h (Jantar + ceia -> crononutrição)
    "protein_g",             # Proteína diária total (g)
    "fat_g",                 # Gordura diária total (g)
    "fiber_g",               # Fibra alimentar diária total (g)
    "active_minutes",        # Minutos ativos totais no dia (METs >= 2.5)
    "post_meal_active_min",  # Minutos ativos nos 90 min pós-refeição
]


def _compute_signal_spectral_and_entropy(gl_series: pd.Series) -> Tuple[float, float]:
    """
    Extrai energia espectral de baixa frequência via FFT e entropia de Shannon do histograma
    da série de glicose diária (conforme slides de Redes Neurais - Feature Engineering em sinais).
    """
    vals = gl_series.dropna().to_numpy(dtype=float)
    if len(vals) < 60:
        return 0.0, 0.0

    # Entropia de Shannon sobre histograma em bins clínicos fixos (40 a 360 mg/dL)
    counts, _ = np.histogram(vals, bins=16, range=(40.0, 360.0))
    probs = counts / max(counts.sum(), 1)
    probs = probs[probs > 0]
    hist_ent = float(shannon_entropy(probs))

    # FFT do sinal centrado: fração de energia nas oscilações pós-prandiais/circadianas (1 a 6 ciclos/dia)
    centered = vals - vals.mean()
    fft_mag2 = np.abs(np.fft.rfft(centered)) ** 2
    total_power = float(fft_mag2[1:].sum())
    if total_power <= 1e-9:
        spec_ratio = 0.0
    else:
        low_band = fft_mag2[1 : min(8, len(fft_mag2))]
        spec_ratio = float(low_band.sum() / total_power)

    return hist_ent, spec_ratio


def extract_daily_dataset(
    ts_dict: Dict[int, pd.DataFrame],
    bio_df: pd.DataFrame,
    min_cgm_minutes: int = 600,
) -> pd.DataFrame:
    """
    Agrega as séries minuto a minuto de todos os participantes em dias sequenciais válidos (D1, D2, ...).
    """
    daily_rows: List[Dict[str, object]] = []

    for subj_id, df in sorted(ts_dict.items()):
        # Janela pós-prandial: 90 minutos após cada início de refeição registrada
        meal_starts = df.index[df["Meal_Category"].notna()].tolist()
        post_meal_mask = np.zeros(len(df), dtype=bool)
        for idx in meal_starts:
            post_meal_mask[idx : min(len(df), idx + 90)] = True

        df_work = df.copy()
        df_work["is_post_meal"] = post_meal_mask
        df_work["is_active"] = df_work["METs"] >= 25.0  # >= 2.5 METs (caminhada/atividade moderada)

        day_counter = 0
        for cal_date, g in df_work.groupby("date", sort=True):
            n_gl = int(g["Glucose"].notna().sum())
            if n_gl < min_cgm_minutes:
                continue
            day_counter += 1

            gl = g["Glucose"].dropna()
            gl_mean = float(gl.mean())
            gl_std = float(gl.std()) if len(gl) > 1 else 0.0
            gl_p95 = float(np.percentile(gl, 95))
            gl_min = float(gl.min())

            dawn = g.loc[(g["hour"] >= 4.0) & (g["hour"] <= 7.0), "Glucose"].dropna()
            gl_fasting = float(dawn.mean()) if len(dawn) >= 15 else float(np.percentile(gl, 15))

            tir_70_140 = float(((gl >= 70.0) & (gl <= 140.0)).mean() * 100.0)
            tar_140 = float((gl > 140.0).mean() * 100.0)
            tbr_70 = float((gl < 70.0).mean() * 100.0)
            auc_above_100 = float(np.maximum(gl.to_numpy() - 100.0, 0.0).mean())
            hist_ent, spec_ratio = _compute_signal_spectral_and_entropy(gl)

            # Macronutrientes e Crononutrição (antes vs. depois das 17h)
            early_mask = g["hour"] < 17.0
            late_mask = g["hour"] >= 17.0

            early_carbs = float(g.loc[early_mask, "Carbs"].sum())
            late_carbs = float(g.loc[late_mask, "Carbs"].sum())
            total_carbs = early_carbs + late_carbs
            protein = float(g["Protein"].sum())
            fat = float(g["Fat"].sum())
            fiber = float(g["Fiber"].sum())
            logged_cal = float(g["Calories"].sum())
            atwater_cal = 4.0 * total_carbs + 4.0 * protein + 9.0 * fat
            effective_cal = logged_cal if logged_cal > 0 else atwater_cal

            # Atividade física diária e pós-prandial
            scale_24h = 1440.0 / max(len(g), 600)
            active_min = float(g["is_active"].sum() * scale_24h)
            post_meal_act_min = float((g["is_active"] & g["is_post_meal"]).sum())
            mets_mean = float(g["METs"].mean() / 10.0)
            hr_mean = float(g["HR"].dropna().mean()) if g["HR"].notna().any() else np.nan
            act_cal_total = float(g["Calories_Activity"].sum() * scale_24h)

            n_meals = int(g["Meal_Category"].notna().sum())
            diet_logged_valid = int((effective_cal >= 500.0) and (n_meals >= 2))

            daily_rows.append(
                {
                    "subject": subj_id,
                    "day_idx": day_counter,
                    "date": cal_date,
                    "n_cgm_min": n_gl,
                    "gl_mean": gl_mean,
                    "gl_std": gl_std,
                    "gl_cv": gl_std / max(gl_mean, 1.0),
                    "gl_p95": gl_p95,
                    "gl_min": gl_min,
                    "gl_fasting": gl_fasting,
                    "tir_70_140": tir_70_140,
                    "tar_140": tar_140,
                    "tbr_70": tbr_70,
                    "auc_above_100": auc_above_100,
                    "gl_entropy": hist_ent,
                    "gl_fft_low_ratio": spec_ratio,
                    "n_meals": n_meals,
                    "diet_logged_valid": diet_logged_valid,
                    "logged_calories": effective_cal,
                    "early_carbs_g": early_carbs,
                    "late_carbs_g": late_carbs,
                    "total_carbs_g": total_carbs,
                    "protein_g": protein,
                    "fat_g": fat,
                    "fiber_g": fiber,
                    "active_minutes": active_min,
                    "post_meal_active_min": min(post_meal_act_min, active_min),
                    "mets_mean": mets_mean,
                    "hr_mean": hr_mean,
                    "activity_calories": act_cal_total,
                }
            )

    daily_df = pd.DataFrame(daily_rows)
    # Merge static clinical + microbiome features
    static_cols = [
        "subject",
        "Age",
        "Gender",
        "BMI",
        "weight_kg",
        "height_cm",
        "bmr_kcal",
        "A1c PDL (Lab)",
        "Fasting GLU - PDL (Lab)",
        "Insulin",
        "homa_ir",
        "Triglycerides",
        "HDL",
        "tg_hdl_ratio",
        "Cho/HDL Ratio",
        "clinical_group",
        "clinical_group_pt",
        "gut_missing",
        "Metabolic Fitness",
        "Butyrate Production Pathways",
        "Inflammatory Activity",
        "Active Microbial Diversity",
        "gut_metabolic_index",
        "gut_inflammation_risk",
        "microbe_richness",
    ]
    avail_static = [c for c in static_cols if c in bio_df.columns]
    daily_df = daily_df.merge(bio_df[avail_static], on="subject", how="left")
    return daily_df


def compute_action_engineered_features(
    action_dict_or_df: pd.DataFrame,
    bmr_kcal: np.ndarray | pd.Series,
    a1c: np.ndarray | pd.Series,
    gut_metabolic: np.ndarray | pd.Series,
    base_carbs: np.ndarray | pd.Series,
    base_prot: np.ndarray | pd.Series,
    base_act: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """
    Constrói os atributos derivados e termos de interação fisiológica entre o comportamento do dia t,
    o hábito basal do indivíduo (D1..D6) e o perfil metabólico/microbioma (Data-Centric Step 3).
    """
    early_c = np.asarray(action_dict_or_df["early_carbs_g"], dtype=float)
    late_c = np.asarray(action_dict_or_df["late_carbs_g"], dtype=float)
    prot = np.asarray(action_dict_or_df["protein_g"], dtype=float)
    fat = np.asarray(action_dict_or_df["fat_g"], dtype=float)
    fiber = np.asarray(action_dict_or_df["fiber_g"], dtype=float)
    act_min = np.asarray(action_dict_or_df["active_minutes"], dtype=float)
    pm_act = np.minimum(np.asarray(action_dict_or_df["post_meal_active_min"], dtype=float), act_min)

    bmr = np.maximum(np.asarray(bmr_kcal, dtype=float), 900.0)
    a1c_arr = np.asarray(a1c, dtype=float)
    gut_arr = np.nan_to_num(np.asarray(gut_metabolic, dtype=float), nan=2.0)

    tot_carbs = early_c + late_c
    net_carbs = np.maximum(tot_carbs - fiber, 0.0)
    tot_cal = np.maximum(4.0 * tot_carbs + 4.0 * prot + 9.0 * fat, 100.0)

    carb_cal_share = (4.0 * tot_carbs) / tot_cal
    prot_cal_share = (4.0 * prot) / tot_cal
    fiber_per_100carb = fiber / np.maximum(tot_carbs / 100.0, 0.25)
    late_carb_share = late_c / np.maximum(tot_carbs, 1.0)
    cal_to_bmr = tot_cal / bmr

    # Desvios intra-sujeito em relação ao padrão habitual de D1..D6
    delta_net_carbs = net_carbs - np.asarray(base_carbs, dtype=float)
    delta_prot = prot - np.asarray(base_prot, dtype=float)
    delta_act = act_min - np.asarray(base_act, dtype=float)

    # Interações fisiológicas: resistência insulínica amplifica impacto da carga glicêmica e do exercício pós-prandial
    insulin_res_factor = np.maximum(a1c_arr - 4.8, 0.3)
    glycemic_pressure = (net_carbs + 0.35 * late_c - 1.5 * fiber - 0.6 * prot) / 100.0
    ir_x_glycemic_pressure = insulin_res_factor * glycemic_pressure
    ir_x_post_meal_act = insulin_res_factor * (pm_act / 30.0)
    gut_x_fiber = gut_arr * (fiber / 25.0)

    return pd.DataFrame(
        {
            "early_carbs_g": early_c,
            "late_carbs_g": late_c,
            "protein_g": prot,
            "fat_g": fat,
            "fiber_g": fiber,
            "active_minutes": act_min,
            "post_meal_active_min": pm_act,
            "net_carbs_g": net_carbs,
            "tot_cal_kcal": tot_cal,
            "carb_cal_share": carb_cal_share,
            "prot_cal_share": prot_cal_share,
            "fiber_per_100carb": fiber_per_100carb,
            "late_carb_share": late_carb_share,
            "cal_to_bmr": cal_to_bmr,
            "delta_net_carbs": delta_net_carbs,
            "delta_prot": delta_prot,
            "delta_act": delta_act,
            "ir_x_glycemic_pressure": ir_x_glycemic_pressure,
            "ir_x_post_meal_act": ir_x_post_meal_act,
            "gut_x_fiber": gut_x_fiber,
        }
    )


def summarize_subject_d1_d6_baseline(sub_days: pd.DataFrame) -> Dict[str, float]:
    """
    Resume o estado glicêmico, variabilidade, sinais temporais e hábitos alimentares/físicos
    dos seis primeiros dias (D1..D6) de um participante.
    """
    d16 = sub_days[sub_days["day_idx"] <= 6].sort_values("day_idx")
    gl_vals = d16["gl_mean"].to_numpy(dtype=float)
    days_x = np.arange(len(gl_vals), dtype=float)
    gl_slope = float(np.polyfit(days_x, gl_vals, 1)[0]) if len(gl_vals) >= 2 else 0.0

    # Para hábitos alimentares, prioriza os dias de D1..D6 com registro alimentar válido (Data-Centric)
    valid_diet = d16[d16["diet_logged_valid"] == 1]
    diet_ref = valid_diet if len(valid_diet) >= 2 else d16

    hab_early_c = float(diet_ref["early_carbs_g"].mean())
    hab_late_c = float(diet_ref["late_carbs_g"].mean())
    hab_prot = float(diet_ref["protein_g"].mean())
    hab_fat = float(diet_ref["fat_g"].mean())
    hab_fiber = float(diet_ref["fiber_g"].mean())
    hab_net_carbs = max(hab_early_c + hab_late_c - hab_fiber, 0.0)

    return {
        "base_gl_mean": float(d16["gl_mean"].mean()),
        "base_gl_std_across_days": float(d16["gl_mean"].std()) if len(d16) > 1 else 0.0,
        "base_gl_intraday_std": float(d16["gl_std"].mean()),
        "base_gl_p95": float(d16["gl_p95"].mean()),
        "base_gl_fasting": float(d16["gl_fasting"].mean()),
        "base_tir_70_140": float(d16["tir_70_140"].mean()),
        "base_tar_140": float(d16["tar_140"].mean()),
        "base_gl_entropy": float(d16["gl_entropy"].mean()),
        "base_gl_fft_low": float(d16["gl_fft_low_ratio"].mean()),
        "base_gl_slope": gl_slope,
        "hab_early_carbs_g": hab_early_c,
        "hab_late_carbs_g": hab_late_c,
        "hab_protein_g": hab_prot,
        "hab_fat_g": hab_fat,
        "hab_fiber_g": hab_fiber,
        "hab_net_carbs_g": hab_net_carbs,
        "hab_active_minutes": float(d16["active_minutes"].mean()),
        "hab_post_meal_active_min": float(d16["post_meal_active_min"].mean()),
    }


CONTEXT_FEATURE_COLS = [
    # Perfil clínico e antropométrico (bio.csv)
    "Age",
    "is_male",
    "BMI",
    "bmr_kcal",
    "A1c PDL (Lab)",
    "Fasting GLU - PDL (Lab)",
    "homa_ir",
    "tg_hdl_ratio",
    # Saúde intestinal e microbioma (gut_health_test.csv + microbes.csv)
    "gut_metabolic_index",
    "gut_inflammation_risk",
    "Butyrate Production Pathways",
    "microbe_richness",
    # Resumo do histórico D1..D6 e estado dinâmico recente (t-1, t-2)
    "base_gl_mean",
    "base_gl_intraday_std",
    "base_gl_p95",
    "base_tir_70_140",
    "base_gl_entropy",
    "base_gl_fft_low",
    "base_gl_slope",
    "prev1_gl_delta",        # GL(t-1) - base_gl_mean (inércia glicêmica do dia anterior)
    "prev2_gl_delta",        # GL(t-2) - base_gl_mean
    "prev1_p95_delta",       # Pico P95(t-1) - base_gl_p95
    "prev1_late_carbs_g",    # Carboidratos noturnos da véspera (impacto na glicemia matinal!)
    "prev1_active_minutes",  # Atividade física da véspera (sensibilidade insulínica residual!)
]

ACTION_FEATURE_COLS = [
    "early_carbs_g",
    "late_carbs_g",
    "protein_g",
    "fat_g",
    "fiber_g",
    "active_minutes",
    "post_meal_active_min",
    "net_carbs_g",
    "tot_cal_kcal",
    "carb_cal_share",
    "prot_cal_share",
    "fiber_per_100carb",
    "late_carb_share",
    "cal_to_bmr",
    "delta_net_carbs",
    "delta_prot",
    "delta_act",
    "ir_x_glycemic_pressure",
    "ir_x_post_meal_act",
    "gut_x_fiber",
]


def build_autoregressive_transitions(
    daily_df: pd.DataFrame, filter_valid_diet: bool = True
) -> pd.DataFrame:
    """
    Constrói a tabela de transições diárias (dia t >= 3) para treinar o Simulador Fisiológico:
      Entrada A (Contexto + Estado t-1, t-2) + Entrada B (Comportamento no dia t)
      -> Alvo Principal: target_gl_delta = gl_mean(t) - base_gl_mean
      -> Alvo Auxiliar:  target_p95_delta = gl_p95(t) - base_gl_p95
    """
    records: List[Dict[str, object]] = []

    for subj_id, sub in daily_df.groupby("subject", sort=True):
        sub = sub.sort_values("day_idx").reset_index(drop=True)
        if len(sub) < 6:
            continue

        base = summarize_subject_d1_d6_baseline(sub)
        row0 = sub.iloc[0]

        for pos in range(2, len(sub)):
            cur = sub.iloc[pos]
            prev1 = sub.iloc[pos - 1]
            prev2 = sub.iloc[pos - 2]

            if filter_valid_diet and int(cur["diet_logged_valid"]) == 0:
                continue

            act_feats = compute_action_engineered_features(
                cur[ACTION_COLS].to_frame().T,
                bmr_kcal=np.array([row0["bmr_kcal"]]),
                a1c=np.array([row0["A1c PDL (Lab)"]]),
                gut_metabolic=np.array([row0["gut_metabolic_index"]]),
                base_carbs=np.array([base["hab_net_carbs_g"]]),
                base_prot=np.array([base["hab_protein_g"]]),
                base_act=np.array([base["hab_active_minutes"]]),
            ).iloc[0]

            rec: Dict[str, object] = {
                "subject": subj_id,
                "clinical_group": row0["clinical_group"],
                "clinical_group_pt": row0["clinical_group_pt"],
                "day_idx": int(cur["day_idx"]),
                "diet_logged_valid": int(cur["diet_logged_valid"]),
                # Contexto clínico + microbioma
                "Age": float(row0["Age"]),
                "is_male": 1.0 if str(row0["Gender"]).upper().startswith("M") else 0.0,
                "BMI": float(row0["BMI"]),
                "bmr_kcal": float(row0["bmr_kcal"]),
                "A1c PDL (Lab)": float(row0["A1c PDL (Lab)"]),
                "Fasting GLU - PDL (Lab)": float(row0["Fasting GLU - PDL (Lab)"]),
                "homa_ir": float(row0["homa_ir"]),
                "tg_hdl_ratio": float(row0["tg_hdl_ratio"]),
                "gut_metabolic_index": float(row0["gut_metabolic_index"]) if pd.notna(row0["gut_metabolic_index"]) else np.nan,
                "gut_inflammation_risk": float(row0["gut_inflammation_risk"]) if pd.notna(row0["gut_inflammation_risk"]) else np.nan,
                "Butyrate Production Pathways": float(row0["Butyrate Production Pathways"]) if pd.notna(row0["Butyrate Production Pathways"]) else np.nan,
                "microbe_richness": float(row0["microbe_richness"]) if pd.notna(row0["microbe_richness"]) else np.nan,
                # Resumo D1..D6 + Estado recente (t-1, t-2)
                "base_gl_mean": base["base_gl_mean"],
                "base_gl_intraday_std": base["base_gl_intraday_std"],
                "base_gl_p95": base["base_gl_p95"],
                "base_tir_70_140": base["base_tir_70_140"],
                "base_gl_entropy": base["base_gl_entropy"],
                "base_gl_fft_low": base["base_gl_fft_low"],
                "base_gl_slope": base["base_gl_slope"],
                "hab_net_carbs_g": base["hab_net_carbs_g"],
                "hab_protein_g": base["hab_protein_g"],
                "hab_active_minutes": base["hab_active_minutes"],
                "prev1_gl_delta": float(prev1["gl_mean"] - base["base_gl_mean"]),
                "prev2_gl_delta": float(prev2["gl_mean"] - base["base_gl_mean"]),
                "prev1_p95_delta": float(prev1["gl_p95"] - base["base_gl_p95"]),
                "prev1_late_carbs_g": float(prev1["late_carbs_g"]),
                "prev1_active_minutes": float(prev1["active_minutes"]),
                # Saídas reais do dia t
                "target_gl_mean": float(cur["gl_mean"]),
                "target_gl_p95": float(cur["gl_p95"]),
                "target_gl_delta": float(cur["gl_mean"] - base["base_gl_mean"]),
                "target_p95_delta": float(cur["gl_p95"] - base["base_gl_p95"]),
            }
            for col in ACTION_FEATURE_COLS:
                rec[col] = float(act_feats[col])
            records.append(rec)

    return pd.DataFrame(records)


def build_9day_patient_windows(daily_df: pd.DataFrame) -> List[Dict[str, object]]:
    """
    Extrai os pacotes completos de 9 dias consecutivos (D1..D6 observados -> D7..D9 horizonte de 3 dias)
    para todos os participantes com pelo menos 9 dias válidos (44 dos 45 participantes).
    """
    windows: List[Dict[str, object]] = []
    for subj_id, sub in daily_df.groupby("subject", sort=True):
        sub = sub.sort_values("day_idx").reset_index(drop=True)
        if len(sub) < 9:
            continue
        d1_9 = sub.iloc[:9].copy()
        base = summarize_subject_d1_d6_baseline(d1_9)
        windows.append(
            {
                "subject": int(subj_id),
                "clinical_group": str(d1_9.iloc[0]["clinical_group"]),
                "clinical_group_pt": str(d1_9.iloc[0]["clinical_group_pt"]),
                "profile_row": d1_9.iloc[0].to_dict(),
                "baseline_d1_d6": base,
                "days_d1_d6": d1_9.iloc[:6].copy(),
                "days_d7_d9": d1_9.iloc[6:9].copy(),
                "actual_d9_gl_mean": float(d1_9.iloc[8]["gl_mean"]),
                "actual_d9_gl_p95": float(d1_9.iloc[8]["gl_p95"]),
                "actual_d9_diet_valid": int(d1_9.iloc[8]["diet_logged_valid"]),
            }
        )
    return windows


def split_subjects_stratified(
    bio_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    n_test_per_group: int = 4,
    random_state: int = 42,
) -> Tuple[List[int], List[int]]:
    """
    Separa participantes de forma estratificada pelos 3 grupos clínicos (Healthy, Pre-Diabetes, T2D),
    garantindo que todos os participantes do conjunto de teste possuam >= 9 dias válidos (D1..D9)
    e sem qualquer vazamento de indivíduo entre treino e teste.
    """
    day_counts = daily_df.groupby("subject")["day_idx"].max()
    eligible_test = bio_df[bio_df["subject"].map(day_counts).fillna(0) >= 9].copy()

    test_subjects: List[int] = []
    rng = np.random.RandomState(random_state)
    for grp in ["Healthy", "Pre-Diabetes", "Type 2 Diabetes"]:
        grp_subjs = eligible_test.loc[eligible_test["clinical_group"] == grp, "subject"].to_numpy()
        chosen = rng.choice(grp_subjs, size=n_test_per_group, replace=False)
        test_subjects.extend(int(x) for x in sorted(chosen))

    test_set = set(test_subjects)
    train_subjects = [int(s) for s in bio_df["subject"].tolist() if int(s) not in test_set]
    return sorted(train_subjects), sorted(test_subjects)
