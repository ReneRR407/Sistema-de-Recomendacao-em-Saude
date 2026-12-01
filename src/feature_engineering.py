"""
Engenharia de atributos e organização das janelas temporais (D1..D6 -> D7..D9).
Mantém apenas variáveis diretas e fáceis de interpretar:
  - 6 hábitos diários que a IA pode recomendar (ACTION_COLS)
  - Contexto clínico básico + histórico recente de glicose (CONTEXT_COLS)
  - Proporções e variações em relação ao hábito basal (ACTION_DERIVED_COLS)
  - Separação estrita por participante (33 treino / 12 teste) para evitar vazamento de dados.
"""

import numpy as np
import pandas as pd


# As 6 variáveis comportamentais que o Algoritmo Genético vai ajustar em D7, D8 e D9
ACTION_COLS = [
    "carbs_dia_g",     # Carboidratos antes das 17h (café + almoço)
    "carbs_noite_g",   # Carboidratos a partir das 17h (jantar)
    "proteina_g",      # Proteína total no dia (g)
    "gordura_g",       # Gordura total no dia (g)
    "fibra_g",         # Fibra total no dia (g)
    "min_ativos",      # Minutos com atividade física moderada (METs >= 2.5)
]

CONTEXT_COLS = [
    "Age",
    "is_male",
    "BMI",
    "A1c PDL (Lab)",
    "Fasting GLU - PDL (Lab)",
    "Metabolic Fitness",
    "base_gl_mean",       # Glicose média do participante nos dias D1..D6
    "base_gl_std",        # Variabilidade média nos dias D1..D6
    "base_gl_slope",      # Tendência de subida/descida da glicose em D1..D6
    "prev1_gl_delta",     # Como estava a glicose ontem vs. média D1..D6
    "prev2_gl_delta",     # Como estava a glicose anteontem vs. média D1..D6
    "prev1_carbs_noite",  # Carboidratos no jantar da véspera
    "prev1_min_ativos",   # Atividade física da véspera
]

ACTION_DERIVED_COLS = [
    "carbs_totais_g",
    "calorias_dia",
    "pct_cal_carbs",      # % das calorias vindas de carboidratos
    "pct_cal_prot",       # % das calorias vindas de proteínas
    "delta_carbs_habito", # Diferença de carboidratos vs. hábito D1..D6
    "delta_prot_habito",  # Diferença de proteína vs. hábito D1..D6
    "delta_ativ_habito",  # Diferença de minutos ativos vs. hábito D1..D6
]

FEATURE_COLS = CONTEXT_COLS + ACTION_COLS + ACTION_DERIVED_COLS


def extract_daily_dataset(series_por_sujeito, bio_df, min_cgm_minutes=600):
    """Resume os dados minuto a minuto em 1 linha por dia para cada participante."""
    linhas = []

    for subj_id, df in sorted(series_por_sujeito.items()):
        df_tmp = df.copy()
        # No CGMacros os METs vêm multiplicados por 10 (25 = 2.5 METs, caminhada leve/moderada)
        df_tmp["ativo"] = df_tmp["METs"] >= 25.0

        dia_num = 0
        for data_cal, g in df_tmp.groupby("date", sort=True):
            n_gl = int(g["Glucose"].notna().sum())
            if n_gl < min_cgm_minutes:
                continue
            dia_num += 1

            gl = g["Glucose"].dropna()
            carbs_dia = float(g.loc[g["hour"] < 17.0, "Carbs"].sum())
            carbs_noite = float(g.loc[g["hour"] >= 17.0, "Carbs"].sum())
            proteina = float(g["Protein"].sum())
            gordura = float(g["Fat"].sum())
            fibra = float(g["Fiber"].sum())

            cal_reg = float(g["Calories"].sum())
            cal_macros = 4.0 * (carbs_dia + carbs_noite) + 4.0 * proteina + 9.0 * gordura
            calorias = cal_reg if cal_reg > 0 else cal_macros

            escala_24h = 1440.0 / max(len(g), 600)
            min_ativos = float(g["ativo"].sum() * escala_24h)

            n_meals = int(g["Meal_Category"].notna().sum())
            # Filtro Data-Centric: descarta dias em que o participante esqueceu de registrar as refeições
            diet_valid = int((calorias >= 500.0) and (n_meals >= 2))

            linhas.append(
                {
                    "subject": subj_id,
                    "day_idx": dia_num,
                    "date": data_cal,
                    "gl_mean": float(gl.mean()),
                    "gl_std": float(gl.std()) if len(gl) > 1 else 0.0,
                    "gl_p95": float(np.percentile(gl, 95)),
                    "n_meals": n_meals,
                    "diet_valid": diet_valid,
                    "logged_calories": calorias,
                    "carbs_dia_g": carbs_dia,
                    "carbs_noite_g": carbs_noite,
                    "proteina_g": proteina,
                    "gordura_g": gordura,
                    "fibra_g": fibra,
                    "min_ativos": min_ativos,
                }
            )

    daily_df = pd.DataFrame(linhas)
    cols_bio = [
        "subject",
        "Age",
        "Gender",
        "BMI",
        "weight_kg",
        "A1c PDL (Lab)",
        "Fasting GLU - PDL (Lab)",
        "Metabolic Fitness",
        "clinical_group",
        "clinical_group_pt",
    ]
    return daily_df.merge(bio_df[cols_bio], on="subject", how="left")


def summarize_d1_d6(sub_days):
    """Calcula a média basal de glicose, tendência e hábitos médios do participante em D1..D6."""
    d16 = sub_days[sub_days["day_idx"] <= 6].sort_values("day_idx")
    gl_vals = d16["gl_mean"].to_numpy(dtype=float)
    slope = float(np.polyfit(np.arange(len(gl_vals)), gl_vals, 1)[0]) if len(gl_vals) >= 2 else 0.0

    validos = d16[d16["diet_valid"] == 1]
    ref_dieta = validos if len(validos) >= 2 else d16

    hab_carbs_dia = float(ref_dieta["carbs_dia_g"].mean())
    hab_carbs_noite = float(ref_dieta["carbs_noite_g"].mean())

    return {
        "base_gl_mean": float(d16["gl_mean"].mean()),
        "base_gl_std": float(d16["gl_std"].mean()),
        "base_gl_slope": slope,
        "hab_carbs_dia_g": hab_carbs_dia,
        "hab_carbs_noite_g": hab_carbs_noite,
        "hab_carbs_totais_g": hab_carbs_dia + hab_carbs_noite,
        "hab_proteina_g": float(ref_dieta["proteina_g"].mean()),
        "hab_gordura_g": float(ref_dieta["gordura_g"].mean()),
        "hab_fibra_g": float(ref_dieta["fibra_g"].mean()),
        "hab_min_ativos": float(np.clip(d16["min_ativos"].mean(), 10.0, 140.0)),
    }


def build_daily_transitions(daily_df, apenas_dieta_valida=True):
    """
    Monta o dataset supervisionado dia a dia (a partir do dia 3):
      Entrada: perfil clínico + histórico (D1..D6, t-1, t-2) + hábitos do dia t
      Alvo:    target_gl_delta = gl_mean(t) - base_gl_mean
    """
    registros = []

    for subj_id, sub in daily_df.groupby("subject", sort=True):
        sub = sub.sort_values("day_idx").reset_index(drop=True)
        if len(sub) < 6:
            continue

        base = summarize_d1_d6(sub)
        perfil = sub.iloc[0]

        for i in range(2, len(sub)):
            atual = sub.iloc[i]
            ontem = sub.iloc[i - 1]
            anteontem = sub.iloc[i - 2]

            if apenas_dieta_valida and int(atual["diet_valid"]) == 0:
                continue

            carbs_tot = float(atual["carbs_dia_g"] + atual["carbs_noite_g"])
            prot = float(atual["proteina_g"])
            gord = float(atual["gordura_g"])
            cal_dia = max(4.0 * carbs_tot + 4.0 * prot + 9.0 * gord, 100.0)

            registros.append(
                {
                    "subject": subj_id,
                    "clinical_group": perfil["clinical_group"],
                    "clinical_group_pt": perfil["clinical_group_pt"],
                    "day_idx": int(atual["day_idx"]),
                    # Contexto
                    "Age": float(perfil["Age"]),
                    "is_male": 1.0 if str(perfil["Gender"]).startswith("M") else 0.0,
                    "BMI": float(perfil["BMI"]),
                    "A1c PDL (Lab)": float(perfil["A1c PDL (Lab)"]),
                    "Fasting GLU - PDL (Lab)": float(perfil["Fasting GLU - PDL (Lab)"]),
                    "Metabolic Fitness": float(perfil["Metabolic Fitness"]) if pd.notna(perfil["Metabolic Fitness"]) else np.nan,
                    "base_gl_mean": base["base_gl_mean"],
                    "base_gl_std": base["base_gl_std"],
                    "base_gl_slope": base["base_gl_slope"],
                    "prev1_gl_delta": float(ontem["gl_mean"] - base["base_gl_mean"]),
                    "prev2_gl_delta": float(anteontem["gl_mean"] - base["base_gl_mean"]),
                    "prev1_carbs_noite": float(ontem["carbs_noite_g"]),
                    "prev1_min_ativos": float(ontem["min_ativos"]),
                    # Ações do dia t
                    "carbs_dia_g": float(atual["carbs_dia_g"]),
                    "carbs_noite_g": float(atual["carbs_noite_g"]),
                    "proteina_g": prot,
                    "gordura_g": gord,
                    "fibra_g": float(atual["fibra_g"]),
                    "min_ativos": float(atual["min_ativos"]),
                    # Derivadas simples e interpretáveis
                    "carbs_totais_g": carbs_tot,
                    "calorias_dia": cal_dia,
                    "pct_cal_carbs": (4.0 * carbs_tot) / cal_dia,
                    "pct_cal_prot": (4.0 * prot) / cal_dia,
                    "delta_carbs_habito": carbs_tot - base["hab_carbs_totais_g"],
                    "delta_prot_habito": prot - base["hab_proteina_g"],
                    "delta_ativ_habito": float(atual["min_ativos"]) - base["hab_min_ativos"],
                    # Alvos
                    "target_gl_mean": float(atual["gl_mean"]),
                    "target_gl_delta": float(atual["gl_mean"] - base["base_gl_mean"]),
                }
            )

    return pd.DataFrame(registros)


def build_9day_windows(daily_df):
    """Separa os pacientes com pelo menos 9 dias válidos (D1..D6 observados -> D7..D9 a recomendar)."""
    janelas = []
    for subj_id, sub in daily_df.groupby("subject", sort=True):
        sub = sub.sort_values("day_idx").reset_index(drop=True)
        if len(sub) < 9:
            continue
        d1_9 = sub.iloc[:9].copy()
        janelas.append(
            {
                "subject": int(subj_id),
                "clinical_group": str(d1_9.iloc[0]["clinical_group"]),
                "clinical_group_pt": str(d1_9.iloc[0]["clinical_group_pt"]),
                "perfil": d1_9.iloc[0].to_dict(),
                "baseline_d1_d6": summarize_d1_d6(d1_9),
                "days_d1_d6": d1_9.iloc[:6].copy(),
                "days_d7_d9": d1_9.iloc[6:9].copy(),
                "actual_d9_gl": float(d1_9.iloc[8]["gl_mean"]),
            }
        )
    return janelas


def split_train_test_subjects(bio_df, daily_df, n_test_per_group=4, seed=42):
    """
    Separa os participantes entre treino (33) e teste (12: 4 de cada grupo clínico).
    Garante que nenhum paciente apareça no treino e no teste ao mesmo tempo.
    """
    dias_por_sujeito = daily_df.groupby("subject")["day_idx"].max()
    elegiveis = bio_df[bio_df["subject"].map(dias_por_sujeito).fillna(0) >= 9]

    rng = np.random.RandomState(seed)
    test_subjects = []
    for grupo in ["Healthy", "Pre-Diabetes", "Type 2 Diabetes"]:
        candidatos = elegiveis.loc[elegiveis["clinical_group"] == grupo, "subject"].to_numpy()
        escolhidos = rng.choice(candidatos, size=n_test_per_group, replace=False)
        test_subjects.extend(int(s) for s in sorted(escolhidos))

    test_set = set(test_subjects)
    train_subjects = [int(s) for s in bio_df["subject"] if int(s) not in test_set]
    return sorted(train_subjects), sorted(test_subjects)
