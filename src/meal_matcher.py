"""
Traduz as metas numéricas geradas pelo Algoritmo Genético (D7..D9) em 9 pratos reais
fotografados do estudo CGMacros usando KNN (NearestNeighbors do scikit-learn).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# Proporção de cada refeição no dia (carboidratos noturnos vão 100% para o Jantar)
DIVISAO_REFEICOES = {
    "Breakfast": {"carbs_dia": 0.40, "carbs_noite": 0.00, "prot": 0.25, "gord": 0.25, "fibra": 0.25},
    "Lunch":     {"carbs_dia": 0.60, "carbs_noite": 0.00, "prot": 0.45, "gord": 0.45, "fibra": 0.45},
    "Dinner":    {"carbs_dia": 0.00, "carbs_noite": 1.00, "prot": 0.30, "gord": 0.30, "fibra": 0.30},
}

NOMES_REFEICAO_PT = {
    "Breakfast": "Café da Manhã",
    "Lunch": "Almoço",
    "Dinner": "Jantar",
}


class MealMatcherKNN:
    """Busca os pratos reais mais próximos de uma meta de macronutrientes usando KNN."""

    COLS_KNN = ["carbs", "protein", "fat", "fiber", "calories"]

    def __init__(self, catalog_df):
        df = catalog_df.dropna(subset=self.COLS_KNN + ["photo_path"]).copy()
        self.sub_catalogos = {}
        self.scalers = {}
        self.modelos_knn = {}

        for cat in ["Breakfast", "Lunch", "Dinner"]:
            sub = df[df["meal_category"] == cat].reset_index(drop=True)
            scaler = StandardScaler()
            X_sc = scaler.fit_transform(sub[self.COLS_KNN].to_numpy(dtype=float))

            knn = NearestNeighbors(n_neighbors=min(15, len(sub)), metric="euclidean")
            knn.fit(X_sc)

            self.sub_catalogos[cat] = sub
            self.scalers[cat] = scaler
            self.modelos_knn[cat] = knn

    def _metas_por_refeicao(self, row_dia):
        metas = {}
        for cat, p in DIVISAO_REFEICOES.items():
            carbs = p["carbs_dia"] * float(row_dia["carbs_dia_g"]) + p["carbs_noite"] * float(row_dia["carbs_noite_g"])
            prot = p["prot"] * float(row_dia["proteina_g"])
            gord = p["gord"] * float(row_dia["gordura_g"])
            fibra = p["fibra"] * float(row_dia["fibra_g"])
            kcal = 4.0 * carbs + 4.0 * prot + 9.0 * gord
            metas[cat] = {
                "carbs": carbs,
                "protein": prot,
                "fat": gord,
                "fiber": fibra,
                "calories": kcal,
            }
        return metas

    def recomendar_cardapio(self, plano_df):
        """Escolhe 9 pratos distintos (Café, Almoço e Jantar para D7, D8 e D9)."""
        fotos_usadas = set()
        cardapio = []

        for _, row_dia in plano_df.iterrows():
            day_label = row_dia["day_label"]
            metas = self._metas_por_refeicao(row_dia)

            for cat in ["Breakfast", "Lunch", "Dinner"]:
                m = metas[cat]
                sub = self.sub_catalogos[cat]
                q = np.array([[m["carbs"], m["protein"], m["fat"], m["fiber"], m["calories"]]], dtype=float)
                q_sc = self.scalers[cat].transform(q)

                _, indices = self.modelos_knn[cat].kneighbors(q_sc)
                candidatos = [sub.iloc[int(idx)] for idx in indices[0] if sub.iloc[int(idx)]["photo_path"] not in fotos_usadas]
                if candidatos:
                    # Escolhe entre os 4 vizinhos mais próximos o que teve menor pico glicêmico observado
                    top_k = candidatos[:4]
                    med_pico = float(sub["pico_pos_refeicao"].median())
                    top_k.sort(
                        key=lambda r: (
                            float(r["pico_pos_refeicao"]) if pd.notna(r["pico_pos_refeicao"]) else med_pico
                        )
                    )
                    escolhido = top_k[0]
                else:
                    escolhido = sub.iloc[int(indices[0][0])]

                fotos_usadas.add(escolhido["photo_path"])
                fator_porcao = float(np.clip(m["calories"] / max(float(escolhido["calories"]), 50.0), 0.70, 1.35))

                cardapio.append(
                    {
                        "day_label": day_label,
                        "meal_category": cat,
                        "meal_pt": NOMES_REFEICAO_PT[cat],
                        "meta_kcal": round(m["calories"], 0),
                        "meta_carbs": round(m["carbs"], 1),
                        "meta_prot": round(m["protein"], 1),
                        "meta_fibra": round(m["fiber"], 1),
                        "prato_sujeito": int(escolhido["subject"]),
                        "prato_kcal": round(float(escolhido["calories"]), 0),
                        "prato_carbs": round(float(escolhido["carbs"]), 1),
                        "prato_prot": round(float(escolhido["protein"]), 1),
                        "prato_fibra": round(float(escolhido["fiber"]), 1),
                        "fator_porcao": round(fator_porcao, 2),
                        "photo_path": str(escolhido["photo_path"]),
                    }
                )

        return cardapio
