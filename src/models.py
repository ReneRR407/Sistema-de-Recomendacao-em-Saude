"""
Módulo de Modelagem Preditiva e Simulador Fisiológico de Rollout (D7 -> D8 -> D9).
Conecta diretamente os conteúdos de:
  - DataCentric.ipynb: Imputação, Padronização sem data leakage, Regressão Linear/Ridge,
    Árvore de Decisão, Random Forest ("Juiz Independente") e Validação Cruzada por grupo.
  - 13_IAA_RNA.ipynb: Rede Neural Funcional Multi-Input / Multi-Output (Wide & Deep) em Keras,
    EarlyStopping, ModelCheckpoint, Curvas de Aprendizado e Busca de Hiperparâmetros.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras  # noqa: E402

from src.feature_engineering import (  # noqa: E402
    ACTION_COLS,
    ACTION_FEATURE_COLS,
    CONTEXT_FEATURE_COLS,
    compute_action_engineered_features,
)


@dataclass
class DualBranchPreprocessor:
    """Pré-processador sem vazamento (fit exclusivo no treino) para os ramos Contexto e Ação."""

    ctx_imputer: SimpleImputer
    ctx_scaler: StandardScaler
    act_imputer: SimpleImputer
    act_scaler: StandardScaler

    @classmethod
    def fit_from_df(cls, train_df: pd.DataFrame) -> "DualBranchPreprocessor":
        ctx_imp = SimpleImputer(strategy="median")
        ctx_sc = StandardScaler()
        act_imp = SimpleImputer(strategy="median")
        act_sc = StandardScaler()

        X_ctx = ctx_imp.fit_transform(train_df[CONTEXT_FEATURE_COLS].to_numpy(dtype=float))
        ctx_sc.fit(X_ctx)

        X_act = act_imp.fit_transform(train_df[ACTION_FEATURE_COLS].to_numpy(dtype=float))
        act_sc.fit(X_act)

        return cls(ctx_imp, ctx_sc, act_imp, act_sc)

    def transform_branches(
        self, ctx_arr_or_df: np.ndarray | pd.DataFrame, act_arr_or_df: np.ndarray | pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        c_raw = (
            ctx_arr_or_df[CONTEXT_FEATURE_COLS].to_numpy(dtype=float)
            if isinstance(ctx_arr_or_df, pd.DataFrame)
            else np.asarray(ctx_arr_or_df, dtype=float)
        )
        a_raw = (
            act_arr_or_df[ACTION_FEATURE_COLS].to_numpy(dtype=float)
            if isinstance(act_arr_or_df, pd.DataFrame)
            else np.asarray(act_arr_or_df, dtype=float)
        )
        X_ctx = self.ctx_scaler.transform(self.ctx_imputer.transform(c_raw))
        X_act = self.act_scaler.transform(self.act_imputer.transform(a_raw))
        return X_ctx, X_act

    def transform_concat(self, df: pd.DataFrame) -> np.ndarray:
        X_ctx, X_act = self.transform_branches(df, df)
        return np.hstack([X_ctx, X_act])


def build_wide_deep_keras_model(
    n_context: int,
    n_action: int,
    n_units_ctx: int = 24,
    n_units_act: int = 20,
    n_units_fusion: int = 16,
    activation: str = "relu",
    l2_reg: float = 3e-3,
    dropout_rate: float = 0.20,
    learning_rate: float = 2.5e-3,
    seed: int = 42,
) -> keras.Model:
    """
    Constrói a Rede Neural Funcional Multi-Input e Multi-Output (Wide & Deep) inspirada diretamente
    nas topologias avançadas do notebook 13_IAA_RNA.ipynb:
      - input_context: Perfil clínico + Saúde intestinal/Microbioma + Histórico D1..D6 + Estado (t-1, t-2)
      - input_action:  Comportamento alimentar/crononutrição + Atividade pós-prandial + Interações
      - gl_delta_out:  Saída principal (variação da glicose média do dia t em relação à basal D1..D6)
      - p95_delta_out: Saída auxiliar (variação do pico pós-prandial P95 do dia t)
    """
    keras.utils.set_random_seed(seed)
    reg = keras.regularizers.l2(l2_reg)

    input_ctx = keras.layers.Input(shape=(n_context,), name="input_context")
    input_act = keras.layers.Input(shape=(n_action,), name="input_action")

    # Ramo A: codificação não-linear do contexto fisiológico e estado dinâmico
    h_ctx = keras.layers.Dense(n_units_ctx, activation=activation, kernel_regularizer=reg, name="ctx_dense")(
        input_ctx
    )
    h_ctx = keras.layers.Dropout(dropout_rate, name="ctx_drop")(h_ctx)

    # Ramo B: codificação não-linear da intervenção comportamental e crononutrição
    h_act = keras.layers.Dense(n_units_act, activation=activation, kernel_regularizer=reg, name="act_dense")(
        input_act
    )
    h_act = keras.layers.Dropout(dropout_rate, name="act_drop")(h_act)

    # Camada profunda de fusão multimodal
    merged_deep = keras.layers.Concatenate(name="multimodal_concat")([h_ctx, h_act])
    h_fusion = keras.layers.Dense(
        n_units_fusion, activation=activation, kernel_regularizer=reg, name="fusion_dense"
    )(merged_deep)

    # Atalho Wide & Deep: concatena representação profunda com entradas diretas para preservar sensibilidade linear
    wide_deep = keras.layers.Concatenate(name="wide_deep_skip")([h_fusion, input_ctx, input_act])

    out_gl = keras.layers.Dense(1, activation="linear", kernel_regularizer=reg, name="gl_delta")(wide_deep)
    out_p95 = keras.layers.Dense(1, activation="linear", kernel_regularizer=reg, name="p95_delta")(wide_deep)

    model = keras.models.Model(inputs=[input_ctx, input_act], outputs=[out_gl, out_p95], name="CGMacros_WideDeep")
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        loss={"gl_delta": "mse", "p95_delta": "mse"},
        loss_weights={"gl_delta": 0.80, "p95_delta": 0.20},
        optimizer=optimizer,
    )
    return model


class WideDeepEnsemblePredictor:
    """
    Comitê (Deep Ensemble) de Redes Neurais Wide & Deep treinadas em folds/sementes distintas.
    Retorna tanto a predição média (reduzindo variância em dados pequenos, N=45) quanto o desvio
    padrão epistêmico entre as redes (usado para evitar extrapolação fora de distribuição no AG).
    """

    def __init__(self, preproc: DualBranchPreprocessor, models: List[keras.Model], histories: List[Dict]):
        self.preproc = preproc
        self.models = models
        self.histories = histories
        # Pesos extraídos para inferência matricial ultrarrápida durante milhares de avaliações do AG
        self._fast_weights = [self._extract_numpy_weights(m) for m in models]

    @staticmethod
    def _act_fn(x: np.ndarray, name: str) -> np.ndarray:
        if name == "relu":
            return np.maximum(x, 0.0)
        elif name == "elu":
            return np.where(x >= 0.0, x, np.expm1(x))
        elif name == "tanh":
            return np.tanh(x)
        return x

    @staticmethod
    def _extract_numpy_weights(model: keras.Model) -> Dict[str, object]:
        ctx_l = model.get_layer("ctx_dense")
        act_l = model.get_layer("act_dense")
        fus_l = model.get_layer("fusion_dense")
        gl_l = model.get_layer("gl_delta")
        p95_l = model.get_layer("p95_delta")
        act_name = ctx_l.get_config()["activation"]
        return {
            "act_name": act_name,
            "ctx_W": ctx_l.get_weights()[0],
            "ctx_b": ctx_l.get_weights()[1],
            "act_W": act_l.get_weights()[0],
            "act_b": act_l.get_weights()[1],
            "fus_W": fus_l.get_weights()[0],
            "fus_b": fus_l.get_weights()[1],
            "gl_W": gl_l.get_weights()[0],
            "gl_b": gl_l.get_weights()[1],
            "p95_W": p95_l.get_weights()[0],
            "p95_b": p95_l.get_weights()[1],
        }

    def predict_branches_scaled(
        self, X_ctx_scaled: np.ndarray, X_act_scaled: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Inferência determinística exata (idêntica a model.predict em modo eval, sem overhead de grafo TF)
        para lotes arbitrários. Retorna (gl_delta_mean, p95_delta_mean, gl_delta_epistemic_std).
        """
        gl_preds = []
        p95_preds = []
        for w in self._fast_weights:
            aname = str(w["act_name"])
            h_ctx = self._act_fn(X_ctx_scaled @ w["ctx_W"] + w["ctx_b"], aname)
            h_act = self._act_fn(X_act_scaled @ w["act_W"] + w["act_b"], aname)
            merged = np.hstack([h_ctx, h_act])
            h_fus = self._act_fn(merged @ w["fus_W"] + w["fus_b"], aname)
            wide_deep = np.hstack([h_fus, X_ctx_scaled, X_act_scaled])
            gl_p = (wide_deep @ w["gl_W"] + w["gl_b"]).ravel()
            p95_p = (wide_deep @ w["p95_W"] + w["p95_b"]).ravel()
            gl_preds.append(gl_p)
            p95_preds.append(p95_p)

        gl_stack = np.vstack(gl_preds)
        p95_stack = np.vstack(p95_preds)
        return gl_stack.mean(axis=0), p95_stack.mean(axis=0), gl_stack.std(axis=0)

    def predict_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_ctx, X_act = self.preproc.transform_branches(df, df)
        return self.predict_branches_scaled(X_ctx, X_act)


def evaluate_classical_and_datacentric_cv(
    train_trans_valid: pd.DataFrame,
    train_trans_unfiltered: Optional[pd.DataFrame] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Avalia modelos clássicos via StratifiedGroupKFold (sem vazamento entre participantes)
    e demonstra o ganho real da filtragem Data-Centric de dias subnotificados.
    Retorna métricas tanto no delta glicêmico quanto na glicose diária reconstruída (mg/dL).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    feature_cols = CONTEXT_FEATURE_COLS + ACTION_FEATURE_COLS

    X_raw = train_trans_valid[feature_cols].to_numpy(dtype=float)
    y_delta = train_trans_valid["target_gl_delta"].to_numpy(dtype=float)
    base_gl = train_trans_valid["base_gl_mean"].to_numpy(dtype=float)
    y_abs = train_trans_valid["target_gl_mean"].to_numpy(dtype=float)
    groups = train_trans_valid["subject"].to_numpy()
    strata = train_trans_valid["clinical_group"].to_numpy()

    candidates = {
        "Baseline Persistência (Média D1..D6)": None,
        "LinearRegression (OLS)": Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LinearRegression())]
        ),
        "Ridge Regression (L2)": Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=25.0))]
        ),
        "DecisionTreeRegressor (Sem Poda)": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", DecisionTreeRegressor(random_state=random_state)),
            ]
        ),
        "RandomForestRegressor (Juiz)": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                (
                    "m",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=5,
                        min_samples_leaf=5,
                        max_features=0.55,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "GradientBoostingRegressor": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                (
                    "m",
                    GradientBoostingRegressor(
                        n_estimators=80,
                        max_depth=2,
                        learning_rate=0.04,
                        min_samples_leaf=8,
                        subsample=0.8,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    rows = []
    for name, pipe in candidates.items():
        fold_rmses = []
        train_rmses = []
        oof_pred_delta = np.zeros_like(y_delta)

        for tr_idx, va_idx in sgkf.split(X_raw, strata, groups):
            if pipe is None:
                pred_va = np.zeros(len(va_idx))
                pred_tr = np.zeros(len(tr_idx))
            else:
                pipe.fit(X_raw[tr_idx], y_delta[tr_idx])
                pred_va = pipe.predict(X_raw[va_idx])
                pred_tr = pipe.predict(X_raw[tr_idx])

            oof_pred_delta[va_idx] = pred_va
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_delta[va_idx], pred_va))))
            train_rmses.append(float(np.sqrt(mean_squared_error(y_delta[tr_idx], pred_tr))))

        oof_abs = base_gl + oof_pred_delta
        rows.append(
            {
                "Modelo": name,
                "Train_RMSE_mgdL": round(float(np.mean(train_rmses)), 2),
                "CV_RMSE_Mean_mgdL": round(float(np.mean(fold_rmses)), 2),
                "CV_RMSE_Std_mgdL": round(float(np.std(fold_rmses)), 2),
                "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, oof_abs)), 2),
                "OOF_R2_Global": round(float(r2_score(y_abs, oof_abs)), 3),
                "OOF_R2_Delta": round(float(r2_score(y_delta, oof_pred_delta)), 3),
            }
        )

    # Ablação Data-Centric: mesmo Ridge/RF treinado sem filtrar dias com refeições subnotificadas
    if train_trans_unfiltered is not None:
        oof_unf = np.zeros_like(y_delta)
        fold_unf = []
        for tr_idx, va_idx in sgkf.split(X_raw, strata, groups):
            tr_subjs = set(groups[tr_idx])
            unf_tr = train_trans_unfiltered[train_trans_unfiltered["subject"].isin(tr_subjs)]
            pipe_unf = Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=25.0))]
            )
            pipe_unf.fit(
                unf_tr[feature_cols].to_numpy(dtype=float),
                unf_tr["target_gl_delta"].to_numpy(dtype=float),
            )
            p_va = pipe_unf.predict(X_raw[va_idx])
            oof_unf[va_idx] = p_va
            fold_unf.append(float(np.sqrt(mean_squared_error(y_delta[va_idx], p_va))))

        rows.append(
            {
                "Modelo": "Ablação Sem Filtro Data-Centric (Ridge)",
                "Train_RMSE_mgdL": np.nan,
                "CV_RMSE_Mean_mgdL": round(float(np.mean(fold_unf)), 2),
                "CV_RMSE_Std_mgdL": round(float(np.std(fold_unf)), 2),
                "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, base_gl + oof_unf)), 2),
                "OOF_R2_Global": round(float(r2_score(y_abs, base_gl + oof_unf)), 3),
                "OOF_R2_Delta": round(float(r2_score(y_delta, oof_unf)), 3),
            }
        )

    return pd.DataFrame(rows)


def search_and_train_wide_deep_ensemble(
    train_df: pd.DataFrame,
    model_save_dir: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[WideDeepEnsemblePredictor, Dict[str, object], pd.DataFrame]:
    """
    Realiza busca de hiperparâmetros via Validação Cruzada Estratificada por Participante
    (conectando RandomizedSearchCV do 13_IAA_RNA.ipynb) e treina o Comitê Wide & Deep final,
    salvando o melhor modelo Keras em disco.
    """
    os.makedirs(model_save_dir, exist_ok=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    groups = train_df["subject"].to_numpy()
    strata = train_df["clinical_group"].to_numpy()
    y_gl = train_df["target_gl_delta"].to_numpy(dtype=float)
    y_p95 = train_df["target_p95_delta"].to_numpy(dtype=float)
    y_abs = train_df["target_gl_mean"].to_numpy(dtype=float)
    base_gl = train_df["base_gl_mean"].to_numpy(dtype=float)

    # Grade enxuta e diversificada de topologias/hiperparâmetros (testando ativações dos slides!)
    hp_grid = [
        {"n_units_ctx": 20, "n_units_act": 16, "n_units_fusion": 12, "activation": "relu", "l2_reg": 1.5e-2, "dropout_rate": 0.25, "learning_rate": 2.5e-3},
        {"n_units_ctx": 28, "n_units_act": 20, "n_units_fusion": 16, "activation": "elu",  "l2_reg": 2.0e-2, "dropout_rate": 0.25, "learning_rate": 2.0e-3},
        {"n_units_ctx": 16, "n_units_act": 12, "n_units_fusion": 10, "activation": "tanh", "l2_reg": 2.5e-2, "dropout_rate": 0.20, "learning_rate": 2.0e-3},
        {"n_units_ctx": 32, "n_units_act": 24, "n_units_fusion": 16, "activation": "relu", "l2_reg": 8.0e-3, "dropout_rate": 0.30, "learning_rate": 3.0e-3},
    ]

    hp_results = []
    best_cv_rmse = float("inf")
    best_hp = hp_grid[0]
    best_oof_pred = np.zeros_like(y_gl)

    splits = list(sgkf.split(train_df, strata, groups))

    for hp_idx, hp in enumerate(hp_grid):
        oof_gl = np.zeros_like(y_gl)
        fold_rmses = []

        for fold_i, (tr_idx, va_idx) in enumerate(splits):
            sub_tr = train_df.iloc[tr_idx]
            sub_va = train_df.iloc[va_idx]
            prep = DualBranchPreprocessor.fit_from_df(sub_tr)
            Xc_tr, Xa_tr = prep.transform_branches(sub_tr, sub_tr)
            Xc_va, Xa_va = prep.transform_branches(sub_va, sub_va)

            model = build_wide_deep_keras_model(
                n_context=Xc_tr.shape[1],
                n_action=Xa_tr.shape[1],
                seed=random_state + 100 * hp_idx + fold_i,
                **hp,
            )
            es = keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=18, restore_best_weights=True, verbose=0
            )
            model.fit(
                [Xc_tr, Xa_tr],
                {"gl_delta": y_gl[tr_idx], "p95_delta": y_p95[tr_idx]},
                validation_data=([Xc_va, Xa_va], {"gl_delta": y_gl[va_idx], "p95_delta": y_p95[va_idx]}),
                epochs=140,
                batch_size=24,
                callbacks=[es],
                verbose=0,
            )
            preds = model([Xc_va, Xa_va], training=False)
            p_gl = np.asarray(preds[0]).ravel()
            oof_gl[va_idx] = p_gl
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_gl[va_idx], p_gl))))
            keras.backend.clear_session()

        mean_rmse = float(np.mean(fold_rmses))
        hp_results.append(
            {
                "config_id": hp_idx + 1,
                **hp,
                "CV_RMSE_Mean_mgdL": round(mean_rmse, 2),
                "CV_RMSE_Std_mgdL": round(float(np.std(fold_rmses)), 2),
                "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, base_gl + oof_gl)), 2),
                "OOF_R2_Global": round(float(r2_score(y_abs, base_gl + oof_gl)), 3),
                "OOF_R2_Delta": round(float(r2_score(y_gl, oof_gl)), 3),
            }
        )
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_hp = hp
            best_oof_pred = oof_gl.copy()

    # Treina o Comitê Final (5 redes com validação interna por fold sobre o preproc global do treino)
    global_preproc = DualBranchPreprocessor.fit_from_df(train_df)
    Xc_all, Xa_all = global_preproc.transform_branches(train_df, train_df)

    ensemble_models: List[keras.Model] = []
    histories: List[Dict] = []
    best_val_loss = float("inf")
    best_single_idx = 0

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        m = build_wide_deep_keras_model(
            n_context=Xc_all.shape[1],
            n_action=Xa_all.shape[1],
            seed=random_state + 500 + fold_i,
            **best_hp,
        )
        es = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=22, restore_best_weights=True, verbose=0
        )
        hist = m.fit(
            [Xc_all[tr_idx], Xa_all[tr_idx]],
            {"gl_delta": y_gl[tr_idx], "p95_delta": y_p95[tr_idx]},
            validation_data=(
                [Xc_all[va_idx], Xa_all[va_idx]],
                {"gl_delta": y_gl[va_idx], "p95_delta": y_p95[va_idx]},
            ),
            epochs=160,
            batch_size=24,
            callbacks=[es],
            verbose=0,
        )
        min_vl = float(np.min(hist.history["val_loss"]))
        if min_vl < best_val_loss:
            best_val_loss = min_vl
            best_single_idx = fold_i
        ensemble_models.append(m)
        histories.append(hist.history)

    keras_path = os.path.join(model_save_dir, "wide_deep_cgmacros.keras")
    ensemble_models[best_single_idx].save(keras_path)

    predictor = WideDeepEnsemblePredictor(global_preproc, ensemble_models, histories)
    summary = {
        "best_hyperparams": best_hp,
        "CV_RMSE_Mean_mgdL": round(best_cv_rmse, 2),
        "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, base_gl + best_oof_pred)), 2),
        "OOF_R2_Global": round(float(r2_score(y_abs, base_gl + best_oof_pred)), 3),
        "OOF_R2_Delta": round(float(r2_score(y_gl, best_oof_pred)), 3),
        "saved_keras_model": keras_path,
    }
    return predictor, summary, pd.DataFrame(hp_results)


class IndependentTreeJudge:
    """
    Juiz Independente baseado em árvores (RandomForest MultiOutput) treinado separadamente
    da Rede Neural para auditar se os planos evoluídos pelo AG reduzem a glicose de forma
    consistente entre famílias de modelos distintas (prevenindo Reward Hacking).
    """

    def __init__(self, preproc: DualBranchPreprocessor, rf_multi: MultiOutputRegressor):
        self.preproc = preproc
        self.rf_multi = rf_multi

    @classmethod
    def fit(cls, train_df: pd.DataFrame, save_dir: str, random_state: int = 42) -> "IndependentTreeJudge":
        os.makedirs(save_dir, exist_ok=True)
        preproc = DualBranchPreprocessor.fit_from_df(train_df)
        X_all = preproc.transform_concat(train_df)
        Y_all = train_df[["target_gl_delta", "target_p95_delta"]].to_numpy(dtype=float)

        base_rf = RandomForestRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=5,
            max_features=0.55,
            random_state=random_state,
        )
        multi_rf = MultiOutputRegressor(base_rf)
        multi_rf.fit(X_all, Y_all)

        judge = cls(preproc, multi_rf)
        with open(os.path.join(save_dir, "rf_independent_judge.pkl"), "wb") as f:
            pickle.dump(judge, f)
        return judge

    def predict_branches_scaled(
        self, X_ctx_scaled: np.ndarray, X_act_scaled: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_concat = np.hstack([X_ctx_scaled, X_act_scaled])
        preds = self.rf_multi.predict(X_concat)
        return preds[:, 0], preds[:, 1]

    def predict_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X_ctx, X_act = self.preproc.transform_branches(df, df)
        return self.predict_branches_scaled(X_ctx, X_act)


def simulate_3day_rollout_batch(
    patient_window: Dict[str, object],
    plans_batch: np.ndarray,
    predictor: WideDeepEnsemblePredictor | IndependentTreeJudge,
) -> Dict[str, np.ndarray]:
    """
    Simula de forma vetorizada o horizonte de 3 dias consecutivos (D7 -> D8 -> D9) para um lote
    de B cromossomos candidatos de formato (B, 3, 7), utilizando EXCLUSIVAMENTE o perfil do paciente
    e os dias observados D1..D6 como condição inicial.

    Retorna dicionário com matrizes (B, 3) para gl_mean, gl_p95 e gl_epistemic_std em [D7, D8, D9].
    """
    B = plans_batch.shape[0]
    prof = patient_window["profile_row"]
    base = patient_window["baseline_d1_d6"]
    d16 = patient_window["days_d1_d6"].sort_values("day_idx")

    d5 = d16.iloc[-2]
    d6 = d16.iloc[-1]

    base_gl_mean = float(base["base_gl_mean"])
    base_gl_p95 = float(base["base_gl_p95"])

    # Vetor base de contexto estático para o paciente (repetido B vezes)
    static_ctx = np.array(
        [
            float(prof["Age"]),
            1.0 if str(prof["Gender"]).upper().startswith("M") else 0.0,
            float(prof["BMI"]),
            float(prof["bmr_kcal"]),
            float(prof["A1c PDL (Lab)"]),
            float(prof["Fasting GLU - PDL (Lab)"]),
            float(prof["homa_ir"]),
            float(prof["tg_hdl_ratio"]),
            float(prof["gut_metabolic_index"]) if pd.notna(prof["gut_metabolic_index"]) else np.nan,
            float(prof["gut_inflammation_risk"]) if pd.notna(prof["gut_inflammation_risk"]) else np.nan,
            float(prof["Butyrate Production Pathways"]) if pd.notna(prof["Butyrate Production Pathways"]) else np.nan,
            float(prof["microbe_richness"]) if pd.notna(prof["microbe_richness"]) else np.nan,
            base_gl_mean,
            float(base["base_gl_intraday_std"]),
            base_gl_p95,
            float(base["base_tir_70_140"]),
            float(base["base_gl_entropy"]),
            float(base["base_gl_fft_low"]),
            float(base["base_gl_slope"]),
            # 5 posições dinâmicas: prev1_gl_delta, prev2_gl_delta, prev1_p95_delta, prev1_late_carbs, prev1_active_min
            float(d6["gl_mean"] - base_gl_mean),
            float(d5["gl_mean"] - base_gl_mean),
            float(d6["gl_p95"] - base_gl_p95),
            float(d6["late_carbs_g"]),
            float(d6["active_minutes"]),
        ],
        dtype=float,
    )
    ctx_mat = np.tile(static_ctx, (B, 1))

    bmr_vec = np.full(B, float(prof["bmr_kcal"]))
    a1c_vec = np.full(B, float(prof["A1c PDL (Lab)"]))
    gut_val = float(prof["gut_metabolic_index"]) if pd.notna(prof["gut_metabolic_index"]) else 2.0
    gut_vec = np.full(B, gut_val)
    hab_carbs_vec = np.full(B, float(base["hab_net_carbs_g"]))
    hab_prot_vec = np.full(B, float(base["hab_protein_g"]))
    hab_act_vec = np.full(B, float(base["hab_active_minutes"]))

    gl_traj = np.zeros((B, 3), dtype=float)
    p95_traj = np.zeros((B, 3), dtype=float)
    std_traj = np.zeros((B, 3), dtype=float)

    for step in range(3):
        day_actions_df = pd.DataFrame(plans_batch[:, step, :], columns=ACTION_COLS)
        act_eng_df = compute_action_engineered_features(
            day_actions_df,
            bmr_kcal=bmr_vec,
            a1c=a1c_vec,
            gut_metabolic=gut_vec,
            base_carbs=hab_carbs_vec,
            base_prot=hab_prot_vec,
            base_act=hab_act_vec,
        )

        Xc_sc, Xa_sc = predictor.preproc.transform_branches(
            ctx_mat, act_eng_df[ACTION_FEATURE_COLS].to_numpy(dtype=float)
        )
        if isinstance(predictor, WideDeepEnsemblePredictor):
            gl_delta, p95_delta, gl_std = predictor.predict_branches_scaled(Xc_sc, Xa_sc)
        else:
            gl_delta, p95_delta = predictor.predict_branches_scaled(Xc_sc, Xa_sc)
            gl_std = np.zeros(B, dtype=float)

        gl_day = np.clip(base_gl_mean + gl_delta, 50.0, 380.0)
        p95_day = np.maximum(base_gl_p95 + p95_delta, gl_day + 5.0)

        gl_traj[:, step] = gl_day
        p95_traj[:, step] = p95_day
        std_traj[:, step] = gl_std

        # Propaga estado dinâmico para o dia seguinte (D7 -> D8 -> D9)
        ctx_mat[:, -4] = ctx_mat[:, -5]                      # prev2_gl_delta <- antigo prev1_gl_delta
        ctx_mat[:, -5] = gl_day - base_gl_mean               # prev1_gl_delta <- novo delta previsto
        ctx_mat[:, -3] = p95_day - base_gl_p95               # prev1_p95_delta <- novo pico previsto
        ctx_mat[:, -2] = plans_batch[:, step, 1]             # prev1_late_carbs_g <- jantar do dia atual
        ctx_mat[:, -1] = plans_batch[:, step, 5]             # prev1_active_minutes <- atividade do dia atual

    return {
        "gl_mean_traj": gl_traj,
        "gl_p95_traj": p95_traj,
        "gl_std_traj": std_traj,
        "d9_gl_mean": gl_traj[:, 2],
        "d9_gl_p95": p95_traj[:, 2],
        "d9_gl_std": std_traj[:, 2],
    }
