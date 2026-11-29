"""
Módulo de Recomendação Visual de Refeições Reais com Fotos (Ideia 1).
Utiliza KNN ponderado no espaço padronizado de macronutrientes para traduzir o vetor
numérico evoluído pelo Algoritmo Genético (D7..D9) em um cardápio concreto de Café da Manhã,
Almoço e Jantar com fotos reais (.jpg) do estudo CGMacros e baixa resposta glicêmica pós-prandial.
"""

from __future__ import annotations

from typing import Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


MEAL_SPLIT_RATIOS = {
    "Breakfast": {"early_carbs": 0.38, "late_carbs": 0.00, "protein": 0.28, "fat": 0.28, "fiber": 0.30},
    "Lunch":     {"early_carbs": 0.62, "late_carbs": 0.00, "protein": 0.42, "fat": 0.42, "fiber": 0.42},
    "Dinner":    {"early_carbs": 0.00, "late_carbs": 1.00, "protein": 0.30, "fat": 0.30, "fiber": 0.28},
}

MEAL_PT_LABELS = {
    "Breakfast": "Café da Manhã",
    "Lunch": "Almoço",
    "Dinner": "Jantar",
}


class MealPhotoMatcher:
    """Buscador KNN de pratos reais fotografados no CGMacros para compor o cardápio D7..D9."""

    FEATURE_COLS = ["net_carbs", "protein", "fat", "fiber", "calories"]
    FEATURE_WEIGHTS = np.array([1.5, 1.2, 0.9, 0.7, 1.8], dtype=float)

    def __init__(self, catalog_df: pd.DataFrame):
        clean = catalog_df.dropna(subset=["photo_path", "calories", "carbs", "protein", "fat", "fiber"]).copy()
        clean = clean[clean["meal_category"].isin(["Breakfast", "Lunch", "Dinner"])].copy()
        # Evita dezenas de cópias idênticas das refeições padronizadas de protocolo, mantendo variedade real
        clean["macro_sig"] = (
            clean["meal_category"].astype(str)
            + "_"
            + clean["calories"].round(0).astype(int).astype(str)
            + "_"
            + clean["carbs"].round(0).astype(int).astype(str)
            + "_"
            + clean["protein"].round(0).astype(int).astype(str)
        )
        # Ordena privilegiando menor pico pós-prandial observado quando há pratos com mesma assinatura nutricional
        clean["ppgr_sort"] = clean["ppgr_delta_peak"].fillna(clean["ppgr_delta_peak"].median())
        clean = (
            clean.sort_values("ppgr_sort")
            .groupby("macro_sig", as_index=False)
            .head(3)
            .reset_index(drop=True)
        )
        self.catalog = clean

        self.scalers: Dict[str, StandardScaler] = {}
        self.scaled_matrices: Dict[str, np.ndarray] = {}
        self.sub_catalogs: Dict[str, pd.DataFrame] = {}

        for cat in ["Breakfast", "Lunch", "Dinner"]:
            sub = self.catalog[self.catalog["meal_category"] == cat].reset_index(drop=True)
            sc = StandardScaler()
            mat = sc.fit_transform(sub[self.FEATURE_COLS].to_numpy(dtype=float)) * self.FEATURE_WEIGHTS
            self.sub_catalogs[cat] = sub
            self.scalers[cat] = sc
            self.scaled_matrices[cat] = mat

    def decompose_daily_plan_to_meals(self, day_action: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        """Divide as metas diárias do AG em metas por refeição (Café da Manhã, Almoço e Jantar)."""
        ec = float(day_action["early_carbs_g"])
        lc = float(day_action["late_carbs_g"])
        prot = float(day_action["protein_g"])
        fat = float(day_action["fat_g"])
        fib = float(day_action["fiber_g"])

        targets: Dict[str, Dict[str, float]] = {}
        for meal_cat, r in MEAL_SPLIT_RATIOS.items():
            m_carbs = r["early_carbs"] * ec + r["late_carbs"] * lc
            m_fib = min(r["fiber"] * fib, m_carbs * 0.85 + 3.0)
            m_net = max(m_carbs - m_fib, 0.0)
            m_prot = r["protein"] * prot
            m_fat = r["fat"] * fat
            m_cal = 4.0 * m_carbs + 4.0 * m_prot + 9.0 * m_fat
            targets[meal_cat] = {
                "carbs": m_carbs,
                "net_carbs": m_net,
                "protein": m_prot,
                "fat": m_fat,
                "fiber": m_fib,
                "calories": m_cal,
            }
        return targets

    def match_3day_menu(self, plan_days_df: pd.DataFrame) -> List[Dict[str, object]]:
        """
        Para os 3 dias recomendados (D7, D8, D9), seleciona 9 pratos reais distintos com fotos
        que melhor atendem às metas nutricionais de cada refeição.
        """
        used_photos: Set[str] = set()
        used_sigs: Set[str] = set()
        menu_items: List[Dict[str, object]] = []

        for d_offset, (_, day_row) in enumerate(plan_days_df.iterrows()):
            day_label = f"D{7 + d_offset}"
            meal_targets = self.decompose_daily_plan_to_meals(day_row.to_dict())

            for meal_cat in ["Breakfast", "Lunch", "Dinner"]:
                tgt = meal_targets[meal_cat]
                sub = self.sub_catalogs[meal_cat]
                sc = self.scalers[meal_cat]
                mat = self.scaled_matrices[meal_cat]

                q_vec = np.array(
                    [[tgt["net_carbs"], tgt["protein"], tgt["fat"], tgt["fiber"], tgt["calories"]]],
                    dtype=float,
                )
                q_scaled = sc.transform(q_vec) * self.FEATURE_WEIGHTS
                dists = np.linalg.norm(mat - q_scaled, axis=1)

                # Penaliza pratos cuja energia exija ajuste de porção extremo fora de [0.70x, 1.35x]
                cal_ratio = sub["calories"].to_numpy(dtype=float) / max(tgt["calories"], 80.0)
                portion_pen = np.where((cal_ratio < 0.70) | (cal_ratio > 1.35), 2.5 * np.abs(np.log(np.clip(cal_ratio, 0.2, 5.0))), 0.0)

                # Leve bônus para pratos com menor excursão glicêmica pós-prandial observada
                ppgr_norm = (sub["ppgr_sort"].to_numpy(dtype=float) - sub["ppgr_sort"].median()) / max(
                    sub["ppgr_sort"].std(), 10.0
                )
                scores = dists + portion_pen + 0.12 * np.clip(ppgr_norm, -1.5, 2.5)

                order = np.argsort(scores)
                chosen_idx = int(order[0])
                for cand_idx in order:
                    row_cand = sub.iloc[int(cand_idx)]
                    if (
                        row_cand["photo_path"] not in used_photos
                        and row_cand["macro_sig"] not in used_sigs
                    ):
                        chosen_idx = int(cand_idx)
                        break

                picked = sub.iloc[chosen_idx]
                used_photos.add(str(picked["photo_path"]))
                used_sigs.add(str(picked["macro_sig"]))

                portion_scale = float(
                    np.clip(tgt["calories"] / max(float(picked["calories"]), 50.0), 0.65, 1.35)
                )

                menu_items.append(
                    {
                        "day_label": day_label,
                        "meal_category": meal_cat,
                        "meal_pt": MEAL_PT_LABELS[meal_cat],
                        "target_calories": round(tgt["calories"], 0),
                        "target_carbs": round(tgt["carbs"], 1),
                        "target_protein": round(tgt["protein"], 1),
                        "target_fiber": round(tgt["fiber"], 1),
                        "matched_subject": int(picked["subject"]),
                        "matched_calories": round(float(picked["calories"]), 0),
                        "matched_carbs": round(float(picked["carbs"]), 1),
                        "matched_protein": round(float(picked["protein"]), 1),
                        "matched_fat": round(float(picked["fat"]), 1),
                        "matched_fiber": round(float(picked["fiber"]), 1),
                        "portion_scale": round(portion_scale, 2),
                        "observed_ppgr_delta": round(float(picked["ppgr_sort"]), 1),
                        "knn_distance": round(float(dists[chosen_idx]), 3),
                        "photo_path": str(picked["photo_path"]),
                    }
                )

        return menu_items
