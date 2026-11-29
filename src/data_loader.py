"""
Módulo Data-Centric de carregamento, auditoria, limpeza e fusão multimodal do CGMacros v1.0.0.
Trata os 8 schemas distintos de CSVs, valores sentinela em bio.csv, fusão calibrada Libre+Dexcom,
reconstrução física de METs e extração do catálogo de refeições reais com fotos.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


CLINICAL_GROUP_ORDER = ["Healthy", "Pre-Diabetes", "Type 2 Diabetes"]
CLINICAL_GROUP_PT = {
    "Healthy": "Saudável",
    "Pre-Diabetes": "Pré-Diabetes",
    "Type 2 Diabetes": "Diabetes Tipo 2",
}

KEY_MICROBE_GENERA = [
    "Akkermansia muciniphila",
    "Faecalibacterium prausnitzii",
    "Bifidobacterium",
    "Roseburia",
    "Prevotella copri",
]


def classify_clinical_group(a1c: float) -> str:
    """Classifica o grupo metabólico segundo HbA1c (critério ADA / CGMacros: 15/16/14)."""
    if a1c < 5.7:
        return "Healthy"
    elif a1c < 6.5:
        return "Pre-Diabetes"
    return "Type 2 Diabetes"


def compute_mifflin_bmr(weight_kg: float, height_cm: float, age: float, gender: str) -> float:
    """Calcula a Taxa Metabólica Basal (kcal/dia) pela equação de Mifflin-St Jeor."""
    s = 5.0 if str(gender).strip().upper().startswith("M") else -161.0
    return float(10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + s)


def load_bio_gut_microbes(cgmacros_dir: str) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Carrega e limpa bio.csv, gut_health_test.csv e resumo funcional de microbes.csv.
    Retorna DataFrame unificado por participante (45 linhas) e dicionário de auditoria Data-Centric.
    """
    bio_path = os.path.join(cgmacros_dir, "bio.csv")
    gut_path = os.path.join(cgmacros_dir, "gut_health_test.csv")
    mic_path = os.path.join(cgmacros_dir, "microbes.csv")

    bio = pd.read_csv(bio_path)
    bio.columns = [c.strip() for c in bio.columns]
    bio["Gender"] = bio["Gender"].astype(str).str.strip().str.upper()
    bio["Self-identify"] = (
        bio["Self-identify"]
        .astype(str)
        .str.strip()
        .replace({"Black, African American": "African American"})
    )

    # Auditoria de erros sentinela documentados no DataDictionary_Bio.csv
    n_ldl_err = int((bio["LDL (Cal)"] >= 800).sum())
    n_vldl_err = int((bio["VLDL (Cal)"] >= 400).sum())
    n_ratio_err = int((bio["Cho/HDL Ratio"] >= 100).sum())

    bio.loc[bio["LDL (Cal)"] >= 800, "LDL (Cal)"] = np.nan
    bio.loc[bio["VLDL (Cal)"] >= 400, "VLDL (Cal)"] = np.nan
    # Recalcula razão Colesterol/HDL exata quando houve erro sentinela (400)
    bad_ratio = bio["Cho/HDL Ratio"] >= 100
    bio.loc[bad_ratio, "Cho/HDL Ratio"] = (
        bio.loc[bad_ratio, "Cholesterol"] / bio.loc[bad_ratio, "HDL"]
    ).round(2)

    # Conversões antropométricas e atributos combinados (Data-Centric Step 3)
    bio["weight_kg"] = bio["Body weight"] * 0.45359237
    bio["height_cm"] = bio["Height"] * 2.54
    bio["bmr_kcal"] = [
        compute_mifflin_bmr(w, h, a, g)
        for w, h, a, g in zip(bio["weight_kg"], bio["height_cm"], bio["Age"], bio["Gender"])
    ]
    bio["homa_ir"] = (bio["Fasting GLU - PDL (Lab)"] * bio["Insulin"]) / 405.0
    bio["tg_hdl_ratio"] = bio["Triglycerides"] / bio["HDL"].clip(lower=1.0)
    bio["clinical_group"] = bio["A1c PDL (Lab)"].apply(classify_clinical_group)
    bio["clinical_group_pt"] = bio["clinical_group"].map(CLINICAL_GROUP_PT)

    # Saúde intestinal (Viome: escores ordinais 1=Not Optimal, 2=Average, 3=Good)
    gut = pd.read_csv(gut_path)
    gut.columns = [c.strip() for c in gut.columns]
    gut_score_cols = [c for c in gut.columns if c != "subject"]
    gut = gut[gut["subject"].isin(bio["subject"])].copy()
    gut["gut_missing"] = gut[gut_score_cols].isna().all(axis=1).astype(int)

    # Escores compostos fisiológicos (evitando alta dimensionalidade)
    metabolic_cols = [
        "Metabolic Fitness",
        "Butyrate Production Pathways",
        "Active Microbial Diversity",
        "Gut Microbiome Health",
        "Gut Lining Health",
        "Digestive Efficiency",
    ]
    inflam_cols = [
        "Inflammatory Activity",
        "LPS Biosynthesis Pathways",
        "Microbiome-Induced Stress",
        "Biofilm, Chemotaxis, and Virulence Pathways",
    ]
    gut["gut_metabolic_index"] = gut[metabolic_cols].mean(axis=1)
    # Em Viome, 1 = Not Optimal (alta inflamação), 3 = Good (baixa inflamação) -> invertemos p/ risco inflamatório
    gut["gut_inflammation_risk"] = 4.0 - gut[inflam_cols].mean(axis=1)

    keep_gut = [
        "subject",
        "gut_missing",
        "Metabolic Fitness",
        "Butyrate Production Pathways",
        "Inflammatory Activity",
        "Active Microbial Diversity",
        "gut_metabolic_index",
        "gut_inflammation_risk",
    ]
    merged = bio.merge(gut[keep_gut], on="subject", how="left")

    # Microbioma (microbes.csv: 1.979 colunas binárias -> riqueza + táxons-chave)
    if os.path.exists(mic_path):
        mic = pd.read_csv(mic_path)
        mic.columns = [c.strip() for c in mic.columns]
        taxa_cols = [c for c in mic.columns if c != "subject"]
        mic_sub = pd.DataFrame({"subject": mic["subject"]})
        mic_sub["microbe_richness"] = mic[taxa_cols].sum(axis=1)
        for genus in KEY_MICROBE_GENERA:
            matching = [c for c in taxa_cols if genus.lower() in c.lower()]
            col_key = "has_" + genus.split()[0].lower()
            mic_sub[col_key] = (mic[matching].max(axis=1) > 0).astype(float) if matching else 0.0
        merged = merged.merge(mic_sub, on="subject", how="left")

    audit_info = {
        "n_subjects": len(merged),
        "group_counts": merged["clinical_group"].value_counts().to_dict(),
        "sentinel_errors_fixed": {
            "LDL_800": n_ldl_err,
            "VLDL_400": n_vldl_err,
            "Cho_HDL_400": n_ratio_err,
        },
        "gut_missing_subjects": merged.loc[merged["gut_missing"] == 1, "subject"].tolist(),
    }
    return merged.sort_values("subject").reset_index(drop=True), audit_info


def _normalize_meal_type(val: object) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    if "breakfast" in s:
        return "Breakfast"
    if "lunch" in s:
        return "Lunch"
    if "dinner" in s:
        return "Dinner"
    if "snack" in s:
        return "Snack"
    return s.capitalize()


def load_all_timeseries(
    cgmacros_dir: str, bio_df: pd.DataFrame
) -> Tuple[Dict[int, pd.DataFrame], pd.DataFrame]:
    """
    Carrega e harmoniza os 45 CSVs de séries temporais minuto a minuto.
    Retorna dicionário {subject_id: df_limpo} e DataFrame de auditoria de sensores por participante.
    """
    bmr_map = dict(zip(bio_df["subject"], bio_df["bmr_kcal"]))
    csv_files = sorted(glob.glob(os.path.join(cgmacros_dir, "CGMacros-*", "CGMacros-*.csv")))

    ts_dict: Dict[int, pd.DataFrame] = {}
    sensor_audit: List[Dict[str, object]] = []

    for fpath in csv_files:
        subj_dir = os.path.dirname(fpath)
        subj_id = int(os.path.basename(subj_dir).split("-")[1])
        raw = pd.read_csv(fpath)
        schema_sig = tuple(c.strip() for c in raw.columns if not c.strip().startswith("Unnamed"))

        col_map = {}
        for c in raw.columns:
            cs = c.strip().lower()
            if cs == "timestamp":
                col_map[c] = "Timestamp"
            elif cs == "libre gl":
                col_map[c] = "Libre GL"
            elif cs == "dexcom gl":
                col_map[c] = "Dexcom GL"
            elif cs == "hr":
                col_map[c] = "HR"
            elif "calories (activity)" in cs:
                col_map[c] = "Calories_Activity"
            elif cs == "mets":
                col_map[c] = "METs"
            elif cs == "intensity":
                col_map[c] = "Intensity"
            elif cs == "steps":
                col_map[c] = "Steps"
            elif cs == "meal type":
                col_map[c] = "Meal Type"
            elif cs == "calories":
                col_map[c] = "Calories"
            elif cs == "carbs":
                col_map[c] = "Carbs"
            elif cs == "protein":
                col_map[c] = "Protein"
            elif cs == "fat":
                col_map[c] = "Fat"
            elif cs == "fiber":
                col_map[c] = "Fiber"
            elif "amount consumed" in cs:
                col_map[c] = "Amount Consumed"
            elif "image path" in cs:
                col_map[c] = "Image path"

        df = raw.rename(columns=col_map).copy()
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values("Timestamp").reset_index(drop=True)

        df["Libre GL"] = pd.to_numeric(df.get("Libre GL"), errors="coerce")
        df["Dexcom GL"] = pd.to_numeric(df.get("Dexcom GL"), errors="coerce")
        df["HR"] = pd.to_numeric(df.get("HR"), errors="coerce")

        # Fusão calibrada dos dois sensores CGM (elimina degrau artificial quando Dexcom falha)
        both = df[["Libre GL", "Dexcom GL"]].dropna()
        if len(both) >= 30:
            sensor_corr = float(both["Libre GL"].corr(both["Dexcom GL"]))
            dex_minus_libre = float((both["Dexcom GL"] - both["Libre GL"]).median())
        else:
            sensor_corr = np.nan
            dex_minus_libre = 0.0

        libre_cal = df["Libre GL"] + 0.5 * dex_minus_libre
        dex_cal = df["Dexcom GL"] - 0.5 * dex_minus_libre
        consensus = pd.concat([libre_cal, dex_cal], axis=1).mean(axis=1)
        df["Glucose"] = consensus.interpolate(method="linear", limit=30).bfill(limit=15).ffill(limit=15)

        # Harmonização física de METs (escala x10 do CGMacros: 10 = 1.0 MET repouso) e Calories_Activity
        bmr_per_min = bmr_map.get(subj_id, 1500.0) / 1440.0
        has_native_mets = "METs" in df.columns and df["METs"].notna().any()
        if has_native_mets:
            df["METs"] = pd.to_numeric(df["METs"], errors="coerce")
            mets_median = df["METs"].dropna().quantile(0.10) if df["METs"].notna().any() else 10.0
            df["METs"] = df["METs"].fillna(mets_median).clip(10.0, 160.0)
        elif "Calories_Activity" in df.columns and df["Calories_Activity"].notna().any():
            ca = pd.to_numeric(df["Calories_Activity"], errors="coerce")
            rest_cal = float(ca[ca > 0].quantile(0.05)) if (ca > 0).any() else bmr_per_min
            rest_cal = max(rest_cal, 0.4)
            df["METs"] = (10.0 * ca / rest_cal).fillna(10.0).clip(10.0, 160.0)
        else:
            df["METs"] = 10.0

        if "Calories_Activity" in df.columns and df["Calories_Activity"].notna().any():
            ca = pd.to_numeric(df["Calories_Activity"], errors="coerce")
            df["Calories_Activity"] = ca.fillna((df["METs"] / 10.0) * bmr_per_min)
        else:
            df["Calories_Activity"] = (df["METs"] / 10.0) * bmr_per_min

        # Refeições e ajuste pela fração efetivamente consumida (Amount Consumed %)
        df["Meal_Category"] = df["Meal Type"].apply(_normalize_meal_type) if "Meal Type" in df.columns else None
        if "Amount Consumed" in df.columns:
            amt = pd.to_numeric(df["Amount Consumed"], errors="coerce").fillna(100.0).clip(0.0, 150.0) / 100.0
        else:
            amt = pd.Series(1.0, index=df.index)
        df["Amount_Consumed_Frac"] = amt

        for mcol in ["Calories", "Carbs", "Protein", "Fat", "Fiber"]:
            if mcol in df.columns:
                vals = pd.to_numeric(df[mcol], errors="coerce").fillna(0.0).clip(lower=0.0)
                df[f"{mcol}_Raw"] = vals
                df[mcol] = vals * np.where(df["Meal_Category"].notna(), amt, 1.0)
            else:
                df[f"{mcol}_Raw"] = 0.0
                df[mcol] = 0.0

        # Caminho completo das fotos de refeição verificadas em disco
        full_paths = []
        if "Image path" in df.columns:
            for ip in df["Image path"]:
                if pd.notna(ip) and str(ip).strip():
                    rel = str(ip).strip().replace("/", os.sep).replace("\\", os.sep)
                    cand = os.path.join(subj_dir, rel)
                    full_paths.append(cand if os.path.exists(cand) else None)
                else:
                    full_paths.append(None)
        else:
            full_paths = [None] * len(df)
        df["Photo_Path"] = full_paths

        df["date"] = df["Timestamp"].dt.date
        df["hour"] = df["Timestamp"].dt.hour + df["Timestamp"].dt.minute / 60.0

        ts_dict[subj_id] = df
        sensor_audit.append(
            {
                "subject": subj_id,
                "n_rows": len(df),
                "schema_cols": len(schema_sig),
                "has_native_mets": bool(has_native_mets),
                "libre_coverage_pct": round(df["Libre GL"].notna().mean() * 100.0, 2),
                "dexcom_coverage_pct": round(df["Dexcom GL"].notna().mean() * 100.0, 2),
                "sensor_corr": round(sensor_corr, 3) if pd.notna(sensor_corr) else np.nan,
                "dex_minus_libre_median": round(dex_minus_libre, 2),
                "n_meals": int(df["Meal_Category"].notna().sum()),
                "n_meals_with_photo": int((df["Meal_Category"].notna() & df["Photo_Path"].notna()).sum()),
            }
        )

    return ts_dict, pd.DataFrame(sensor_audit)


def build_meal_photo_catalog(ts_dict: Dict[int, pd.DataFrame], bio_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constrói o catálogo de refeições reais com fotos (apenas fotos de início da refeição,
    com macronutrientes registrados e arquivo .jpg existente) + resposta glicêmica pós-prandial (2h).
    """
    group_map = dict(zip(bio_df["subject"], bio_df["clinical_group"]))
    catalog_rows: List[Dict[str, object]] = []

    for subj_id, df in ts_dict.items():
        meal_indices = df.index[
            df["Meal_Category"].notna() & df["Photo_Path"].notna() & (df["Calories_Raw"] >= 40.0)
        ].tolist()

        for idx in meal_indices:
            row = df.loc[idx]
            # Curva glicêmica pós-prandial de 2 horas (120 min) após o início da refeição
            gl_pre = float(row["Glucose"]) if pd.notna(row["Glucose"]) else np.nan
            window = df.iloc[idx : min(len(df), idx + 120)]["Glucose"].dropna()
            if len(window) >= 30 and pd.notna(gl_pre):
                ppgr_delta_peak = float(window.max() - gl_pre)
                ppgr_iauc = float(np.maximum(window.values - gl_pre, 0.0).mean())
            else:
                ppgr_delta_peak = np.nan
                ppgr_iauc = np.nan

            # Atividade física pós-prandial nos 90 min seguintes
            act_win = df.iloc[idx : min(len(df), idx + 90)]["METs"].dropna()
            post_meal_mets = float(act_win.mean() / 10.0) if len(act_win) > 0 else 1.0

            cal = float(row["Calories_Raw"])
            carbs = float(row["Carbs_Raw"])
            prot = float(row["Protein_Raw"])
            fat = float(row["Fat_Raw"])
            fiber = float(row["Fiber_Raw"])

            catalog_rows.append(
                {
                    "subject": subj_id,
                    "clinical_group": group_map.get(subj_id, "Unknown"),
                    "timestamp": row["Timestamp"],
                    "hour": round(float(row["hour"]), 2),
                    "meal_category": row["Meal_Category"],
                    "calories": cal,
                    "carbs": carbs,
                    "net_carbs": max(carbs - fiber, 0.0),
                    "protein": prot,
                    "fat": fat,
                    "fiber": fiber,
                    "fiber_to_carb": fiber / max(carbs, 1.0),
                    "ppgr_delta_peak": ppgr_delta_peak,
                    "ppgr_iauc": ppgr_iauc,
                    "post_meal_mets": round(post_meal_mets, 2),
                    "photo_path": row["Photo_Path"],
                }
            )

    cat_df = pd.DataFrame(catalog_rows)
    return cat_df
