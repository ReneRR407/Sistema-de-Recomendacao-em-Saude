"""
Carregamento e limpeza dos dados do conjunto CGMacros v1.0.0.
Responsável por:
  - Ler bio.csv e gut_health_test.csv e classificar os grupos clínicos via HbA1c.
  - Corrigir valores de erro do laboratório (LDL=800, VLDL=400, Cho/HDL=400).
  - Padronizar as colunas dos 45 CSVs minuto a minuto e calibrar os sensores Libre e Dexcom.
  - Montar o catálogo de refeições com fotos reais para uso no KNN.
"""

import glob
import os

import numpy as np
import pandas as pd


GRUPOS_PT = {
    "Healthy": "Saudável",
    "Pre-Diabetes": "Pré-Diabetes",
    "Type 2 Diabetes": "Diabetes Tipo 2",
}


def classificar_grupo(a1c):
    """Classifica o participante pelo exame HbA1c (critério padrão do dataset)."""
    if a1c < 5.7:
        return "Healthy"
    if a1c < 6.5:
        return "Pre-Diabetes"
    return "Type 2 Diabetes"


def load_participants_data(cgmacros_dir):
    """Carrega bio.csv e gut_health_test.csv, limpando códigos de erro."""
    bio = pd.read_csv(os.path.join(cgmacros_dir, "bio.csv"))
    bio.columns = [c.strip() for c in bio.columns]
    bio["Gender"] = bio["Gender"].astype(str).str.strip().str.upper()

    # No bio.csv, LDL >= 800, VLDL >= 400 e Cho/HDL >= 100 são códigos de erro do laboratório
    bio.loc[bio["LDL (Cal)"] >= 800, "LDL (Cal)"] = np.nan
    bio.loc[bio["VLDL (Cal)"] >= 400, "VLDL (Cal)"] = np.nan
    erro_ratio = bio["Cho/HDL Ratio"] >= 100
    bio.loc[erro_ratio, "Cho/HDL Ratio"] = (
        bio.loc[erro_ratio, "Cholesterol"] / bio.loc[erro_ratio, "HDL"]
    ).round(2)

    # Conversão simples de libras/polegadas para kg/cm e classificação clínica
    bio["weight_kg"] = bio["Body weight"] * 0.45359237
    bio["height_cm"] = bio["Height"] * 2.54
    bio["clinical_group"] = bio["A1c PDL (Lab)"].apply(classificar_grupo)
    bio["clinical_group_pt"] = bio["clinical_group"].map(GRUPOS_PT)

    # Saúde intestinal (mantemos apenas 2 escores gerais fáceis de interpretar)
    gut_path = os.path.join(cgmacros_dir, "gut_health_test.csv")
    if os.path.exists(gut_path):
        gut = pd.read_csv(gut_path)
        gut.columns = [c.strip() for c in gut.columns]
        cols_gut = [c for c in ["subject", "Metabolic Fitness", "Gut Microbiome Health"] if c in gut.columns]
        bio = bio.merge(gut[cols_gut], on="subject", how="left")
    else:
        bio["Metabolic Fitness"] = np.nan
        bio["Gut Microbiome Health"] = np.nan

    return bio.sort_values("subject").reset_index(drop=True)


def _normalizar_refeicao(valor):
    if pd.isna(valor):
        return None
    texto = str(valor).strip().lower()
    if "breakfast" in texto:
        return "Breakfast"
    if "lunch" in texto:
        return "Lunch"
    if "dinner" in texto:
        return "Dinner"
    if "snack" in texto:
        return "Snack"
    return None


def _padronizar_colunas(df_raw):
    """Unifica pequenos desvios de nomes de colunas entre os 45 CSVs."""
    mapa = {}
    for col in df_raw.columns:
        nome = col.strip().lower()
        if nome == "timestamp":
            mapa[col] = "Timestamp"
        elif nome == "libre gl":
            mapa[col] = "Libre GL"
        elif nome == "dexcom gl":
            mapa[col] = "Dexcom GL"
        elif nome == "hr":
            mapa[col] = "HR"
        elif "calories (activity)" in nome:
            mapa[col] = "Calories_Activity"
        elif nome == "mets":
            mapa[col] = "METs"
        elif nome == "meal type":
            mapa[col] = "Meal Type"
        elif nome == "calories":
            mapa[col] = "Calories"
        elif nome == "carbs":
            mapa[col] = "Carbs"
        elif nome == "protein":
            mapa[col] = "Protein"
        elif nome == "fat":
            mapa[col] = "Fat"
        elif nome == "fiber":
            mapa[col] = "Fiber"
        elif "amount consumed" in nome:
            mapa[col] = "Amount Consumed"
        elif "image path" in nome:
            mapa[col] = "Image path"
    return df_raw.rename(columns=mapa).copy()


def load_all_timeseries(cgmacros_dir):
    """
    Lê os CSVs minuto a minuto de cada participante, calibra os dois sensores de glicose
    (Libre e Dexcom) e ajusta os macronutrientes pela porcentagem efetivamente consumida.
    """
    arquivos = sorted(glob.glob(os.path.join(cgmacros_dir, "CGMacros-*", "CGMacros-*.csv")))
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum arquivo CGMacros-*.csv encontrado em '{cgmacros_dir}'. "
            "Verifique se o dataset do PhysioNet foi colocado na pasta data/CGMacros/."
        )

    series_por_sujeito = {}
    resumo_sensores = []

    for caminho in arquivos:
        pasta_subj = os.path.dirname(caminho)
        subj_id = int(os.path.basename(pasta_subj).split("-")[1])

        df = _padronizar_colunas(pd.read_csv(caminho))
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values("Timestamp").reset_index(drop=True)

        df["Libre GL"] = pd.to_numeric(df.get("Libre GL"), errors="coerce")
        df["Dexcom GL"] = pd.to_numeric(df.get("Dexcom GL"), errors="coerce")

        # Calibração simples entre os dois sensores CGM:
        # o Dexcom costuma medir ~30 mg/dL acima do Libre; alinhamos ambos pelo ponto médio
        ambos = df[["Libre GL", "Dexcom GL"]].dropna()
        if len(ambos) >= 30:
            diff_mediana = float((ambos["Dexcom GL"] - ambos["Libre GL"]).median())
            corr = float(ambos["Libre GL"].corr(ambos["Dexcom GL"]))
        else:
            diff_mediana = 0.0
            corr = np.nan

        libre_aj = df["Libre GL"] + 0.5 * diff_mediana
        dexcom_aj = df["Dexcom GL"] - 0.5 * diff_mediana
        glicose = pd.concat([libre_aj, dexcom_aj], axis=1).mean(axis=1)
        df["Glucose"] = glicose.interpolate(limit=30).bfill(limit=15).ffill(limit=15)

        # Atividade física: alguns participantes não têm METs, então estimamos pelas calorias/min
        if "METs" in df.columns and df["METs"].notna().any():
            df["METs"] = pd.to_numeric(df["METs"], errors="coerce").fillna(10.0).clip(10.0, 160.0)
        elif "Calories_Activity" in df.columns and df["Calories_Activity"].notna().any():
            cal_act = pd.to_numeric(df["Calories_Activity"], errors="coerce")
            repouso = max(float(cal_act[cal_act > 0].quantile(0.05)), 0.4) if (cal_act > 0).any() else 1.0
            df["METs"] = (10.0 * cal_act / repouso).fillna(10.0).clip(10.0, 160.0)
        else:
            df["METs"] = 10.0

        # Refeições e ajuste pela fração consumida (Amount Consumed %)
        df["Meal_Category"] = df["Meal Type"].apply(_normalizar_refeicao) if "Meal Type" in df.columns else None
        if "Amount Consumed" in df.columns:
            frac = pd.to_numeric(df["Amount Consumed"], errors="coerce").fillna(100.0).clip(0.0, 150.0) / 100.0
        else:
            frac = pd.Series(1.0, index=df.index)

        for col in ["Calories", "Carbs", "Protein", "Fat", "Fiber"]:
            if col in df.columns:
                bruto = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
                df[f"{col}_Raw"] = bruto
                df[col] = np.where(df["Meal_Category"].notna(), bruto * frac, bruto)
            else:
                df[f"{col}_Raw"] = 0.0
                df[col] = 0.0

        # Verifica quais fotos existem no disco
        fotos = []
        if "Image path" in df.columns:
            for rel_path in df["Image path"]:
                if pd.notna(rel_path) and str(rel_path).strip():
                    rel_limpo = str(rel_path).strip().replace("\\", os.sep).replace("/", os.sep)
                    full = os.path.join(pasta_subj, rel_limpo)
                    fotos.append(full if os.path.exists(full) else None)
                else:
                    fotos.append(None)
        else:
            fotos = [None] * len(df)
        df["Photo_Path"] = fotos

        df["date"] = df["Timestamp"].dt.date
        df["hour"] = df["Timestamp"].dt.hour + df["Timestamp"].dt.minute / 60.0

        series_por_sujeito[subj_id] = df
        resumo_sensores.append(
            {
                "subject": subj_id,
                "dex_minus_libre_median": round(diff_mediana, 2),
                "sensor_corr": round(corr, 3) if pd.notna(corr) else np.nan,
                "n_meals": int(df["Meal_Category"].notna().sum()),
            }
        )

    return series_por_sujeito, pd.DataFrame(resumo_sensores)


def build_meal_catalog(series_por_sujeito):
    """Monta uma tabela com todas as refeições reais que possuem foto e macronutrientes."""
    linhas = []
    for subj_id, df in series_por_sujeito.items():
        mask = df["Meal_Category"].isin(["Breakfast", "Lunch", "Dinner"]) & df["Photo_Path"].notna() & (df["Calories_Raw"] >= 50.0)
        for idx in df.index[mask]:
            row = df.loc[idx]
            # Calcula o pico de glicose nas 2 horas após a refeição
            gl_antes = float(row["Glucose"]) if pd.notna(row["Glucose"]) else np.nan
            janela = df.iloc[idx : min(len(df), idx + 120)]["Glucose"].dropna()
            pico_pos = float(janela.max() - gl_antes) if len(janela) >= 30 and pd.notna(gl_antes) else np.nan

            linhas.append(
                {
                    "subject": subj_id,
                    "meal_category": row["Meal_Category"],
                    "calories": float(row["Calories_Raw"]),
                    "carbs": float(row["Carbs_Raw"]),
                    "protein": float(row["Protein_Raw"]),
                    "fat": float(row["Fat_Raw"]),
                    "fiber": float(row["Fiber_Raw"]),
                    "pico_pos_refeicao": pico_pos,
                    "photo_path": row["Photo_Path"],
                }
            )
    return pd.DataFrame(linhas)
