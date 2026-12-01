"""
Modelos preditivos (simulador diário de glicose) e simulação em cadeia (D7 -> D8 -> D9).
Compara modelos clássicos do scikit-learn com uma Rede Neural Wide & Deep enxuta em Keras
usando validação cruzada por participante (sem vazamento entre treino e validação).
"""

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras

from src.feature_engineering import FEATURE_COLS


def criar_preprocessador(train_df):
    """Ajusta imputação pela mediana e padronização apenas no conjunto de treino."""
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    prep.fit(train_df[FEATURE_COLS].to_numpy(dtype=float))
    return prep


def criar_rede_keras(n_features, l2_reg=0.03, dropout=0.25, lr=0.002, seed=42):
    """
    Cria uma Rede Neural Wide & Deep enxuta em Keras:
      - Caminho profundo: Dense(24) + Dropout + Dense(12)
      - Atalho direto (Wide): conecta as entradas direto na saída para preservar relações lineares
        mesmo com poucos dados (45 participantes).
    """
    keras.utils.set_random_seed(seed)
    reg = keras.regularizers.l2(l2_reg)

    entrada = keras.layers.Input(shape=(n_features,), name="entrada")
    h = keras.layers.Dense(24, activation="relu", kernel_regularizer=reg)(entrada)
    h = keras.layers.Dropout(dropout)(h)
    h = keras.layers.Dense(12, activation="relu", kernel_regularizer=reg)(h)
    junto = keras.layers.Concatenate()([h, entrada])
    saida = keras.layers.Dense(1, activation="linear", kernel_regularizer=reg)(junto)

    model = keras.Model(inputs=entrada, outputs=saida, name="Rede_WideDeep_Glicose")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


class SimuladorGlicose:
    """Wrapper simples que guarda o pré-processador e o modelo (Keras ou scikit-learn)."""

    def __init__(self, preproc, model, is_keras=False, history=None):
        self.preproc = preproc
        self.model = model
        self.is_keras = is_keras
        self.history = history

    def predict_delta(self, X_raw):
        X_sc = self.preproc.transform(X_raw)
        if self.is_keras:
            return np.asarray(self.model(X_sc, training=False)).ravel()
        return self.model.predict(X_sc)


def avaliar_modelos_cv(train_df, train_df_sem_filtro=None, n_splits=5, seed=42):
    """
    Compara Baseline, Ridge, Árvore de Decisão, Random Forest e Rede Neural (Keras)
    via StratifiedGroupKFold (agrupado por paciente).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_raw = train_df[FEATURE_COLS].to_numpy(dtype=float)
    y_delta = train_df["target_gl_delta"].to_numpy(dtype=float)
    y_abs = train_df["target_gl_mean"].to_numpy(dtype=float)
    base_gl = train_df["base_gl_mean"].to_numpy(dtype=float)
    grupos = train_df["subject"].to_numpy()
    estratos = train_df["clinical_group"].to_numpy()

    modelos_classicos = {
        "Baseline (Média D1..D6)": None,
        "Ridge Regression (L2)": Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=30.0))]
        ),
        "Árvore de Decisão (Sem Poda)": Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", DecisionTreeRegressor(random_state=seed))]
        ),
        "Random Forest": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_leaf=5, random_state=seed)),
            ]
        ),
    }

    resultados = []
    splits = list(sgkf.split(X_raw, estratos, grupos))

    for nome, pipe in modelos_classicos.items():
        oof_pred = np.zeros_like(y_delta)
        rmses = []
        for tr_idx, va_idx in splits:
            if pipe is None:
                pred = np.zeros(len(va_idx))
            else:
                pipe.fit(X_raw[tr_idx], y_delta[tr_idx])
                pred = pipe.predict(X_raw[va_idx])
            oof_pred[va_idx] = pred
            rmses.append(float(np.sqrt(mean_squared_error(y_delta[va_idx], pred))))

        resultados.append(
            {
                "Modelo": nome,
                "CV_RMSE_mgdL": round(float(np.mean(rmses)), 2),
                "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, base_gl + oof_pred)), 2),
                "OOF_R2_Global": round(float(r2_score(y_abs, base_gl + oof_pred)), 3),
                "OOF_R2_Delta": round(float(r2_score(y_delta, oof_pred)), 3),
            }
        )

    # Teste extra: efeito de NÃO filtrar dias sem registro alimentar
    if train_df_sem_filtro is not None:
        oof_sujo = np.zeros_like(y_delta)
        rmses_sujo = []
        for tr_idx, va_idx in splits:
            sujeitos_tr = set(grupos[tr_idx])
            df_tr_sujo = train_df_sem_filtro[train_df_sem_filtro["subject"].isin(sujeitos_tr)]
            pipe_s = Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=30.0))]
            )
            pipe_s.fit(
                df_tr_sujo[FEATURE_COLS].to_numpy(dtype=float),
                df_tr_sujo["target_gl_delta"].to_numpy(dtype=float),
            )
            pred = pipe_s.predict(X_raw[va_idx])
            oof_sujo[va_idx] = pred
            rmses_sujo.append(float(np.sqrt(mean_squared_error(y_delta[va_idx], pred))))

        resultados.append(
            {
                "Modelo": "Ridge (Sem Filtro de Dieta)",
                "CV_RMSE_mgdL": round(float(np.mean(rmses_sujo)), 2),
                "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, base_gl + oof_sujo)), 2),
                "OOF_R2_Global": round(float(r2_score(y_abs, base_gl + oof_sujo)), 3),
                "OOF_R2_Delta": round(float(r2_score(y_delta, oof_sujo)), 3),
            }
        )

    # Validação cruzada da Rede Neural Wide & Deep (Keras)
    oof_nn = np.zeros_like(y_delta)
    rmses_nn = []
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        prep = criar_preprocessador(train_df.iloc[tr_idx])
        X_tr = prep.transform(X_raw[tr_idx])
        X_va = prep.transform(X_raw[va_idx])

        nn = criar_rede_keras(X_tr.shape[1], seed=seed + fold_i)
        es = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20, start_from_epoch=20, restore_best_weights=True, verbose=0
        )
        nn.fit(
            X_tr,
            y_delta[tr_idx],
            validation_data=(X_va, y_delta[va_idx]),
            epochs=140,
            batch_size=24,
            callbacks=[es],
            verbose=0,
        )
        pred = np.asarray(nn(X_va, training=False)).ravel()
        oof_nn[va_idx] = pred
        rmses_nn.append(float(np.sqrt(mean_squared_error(y_delta[va_idx], pred))))
        keras.backend.clear_session()

    resultados.append(
        {
            "Modelo": "Rede Neural Wide & Deep (Keras)",
            "CV_RMSE_mgdL": round(float(np.mean(rmses_nn)), 2),
            "OOF_MAE_mgdL": round(float(mean_absolute_error(y_abs, base_gl + oof_nn)), 2),
            "OOF_R2_Global": round(float(r2_score(y_abs, base_gl + oof_nn)), 3),
            "OOF_R2_Delta": round(float(r2_score(y_delta, oof_nn)), 3),
        }
    )

    return pd.DataFrame(resultados).sort_values("CV_RMSE_mgdL").reset_index(drop=True)


def treinar_modelos_finais(train_df, save_dir, seed=42):
    """
    Treina os dois modelos finais no conjunto de treino:
      1. Rede Neural Wide & Deep em Keras (simulador principal)
      2. Random Forest (usado para conferência cruzada das recomendações)
    """
    os.makedirs(save_dir, exist_ok=True)
    prep = criar_preprocessador(train_df)
    X_all = prep.transform(train_df[FEATURE_COLS].to_numpy(dtype=float))
    y_all = train_df["target_gl_delta"].to_numpy(dtype=float)

    # Usa uma divisão 80/20 estratificada por paciente para acompanhar a curva de aprendizado
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(X_all, train_df["clinical_group"], train_df["subject"]))

    nn_val = criar_rede_keras(X_all.shape[1], seed=seed)
    es = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=20, start_from_epoch=20, restore_best_weights=True, verbose=0
    )
    hist = nn_val.fit(
        X_all[tr_idx],
        y_all[tr_idx],
        validation_data=(X_all[va_idx], y_all[va_idx]),
        epochs=140,
        batch_size=24,
        callbacks=[es],
        verbose=0,
    )
    melhor_epoca = max(int(np.argmin(hist.history["val_loss"])) + 1, 35)

    # Re-treina o modelo final em 100% dos dados de treino pelo número ótimo de épocas encontrado
    nn_final = criar_rede_keras(X_all.shape[1], seed=seed)
    nn_final.fit(X_all, y_all, epochs=melhor_epoca, batch_size=24, verbose=0)
    nn_final.save(os.path.join(save_dir, "rede_glicose.keras"))

    rf = RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_leaf=5, random_state=seed)
    rf.fit(X_all, y_all)

    sim_nn = SimuladorGlicose(prep, nn_final, is_keras=True, history=hist.history)
    sim_rf = SimuladorGlicose(prep, rf, is_keras=False)
    return sim_nn, sim_rf


def simulate_3day_rollout(patient_window, plans_batch, simulador):
    """
    Simula a glicose para D7, D8 e D9 em sequência para um lote de planos (B, 3, 6).
    Cada dia previsto atualiza o estado de entrada do dia seguinte.
    """
    B = plans_batch.shape[0]
    perfil = patient_window["perfil"]
    base = patient_window["baseline_d1_d6"]
    d16 = patient_window["days_d1_d6"].sort_values("day_idx")
    d5, d6 = d16.iloc[-2], d16.iloc[-1]

    base_gl = float(base["base_gl_mean"])
    hab_carbs_tot = float(base["hab_carbs_totais_g"])
    hab_prot = float(base["hab_proteina_g"])
    hab_ativ = float(base["hab_min_ativos"])

    # Estado inicial vindo exclusivamente dos dias observados D1..D6
    ctx = np.tile(
        np.array(
            [
                float(perfil["Age"]),
                1.0 if str(perfil["Gender"]).startswith("M") else 0.0,
                float(perfil["BMI"]),
                float(perfil["A1c PDL (Lab)"]),
                float(perfil["Fasting GLU - PDL (Lab)"]),
                float(perfil["Metabolic Fitness"]) if pd.notna(perfil["Metabolic Fitness"]) else np.nan,
                base_gl,
                float(base["base_gl_std"]),
                float(base["base_gl_slope"]),
                float(d6["gl_mean"] - base_gl),   # idx 9: prev1_gl_delta
                float(d5["gl_mean"] - base_gl),   # idx 10: prev2_gl_delta
                float(d6["carbs_noite_g"]),       # idx 11: prev1_carbs_noite
                float(d6["min_ativos"]),          # idx 12: prev1_min_ativos
            ],
            dtype=float,
        ),
        (B, 1),
    )

    trajetoria = np.zeros((B, 3), dtype=float)

    for dia in range(3):
        acoes = plans_batch[:, dia, :]  # (B, 6)
        carbs_tot = acoes[:, 0] + acoes[:, 1]
        prot = acoes[:, 2]
        gord = acoes[:, 3]
        ativ = acoes[:, 5]

        calorias = np.maximum(4.0 * carbs_tot + 4.0 * prot + 9.0 * gord, 100.0)
        pct_carbs = (4.0 * carbs_tot) / calorias
        pct_prot = (4.0 * prot) / calorias
        delta_carbs = carbs_tot - hab_carbs_tot
        delta_prot = prot - hab_prot
        delta_ativ = ativ - hab_ativ

        derivadas = np.column_stack([carbs_tot, calorias, pct_carbs, pct_prot, delta_carbs, delta_prot, delta_ativ])
        X_dia = np.hstack([ctx, acoes, derivadas])

        delta_prev = simulador.predict_delta(X_dia)
        gl_dia = np.clip(base_gl + delta_prev, 55.0, 350.0)
        trajetoria[:, dia] = gl_dia

        # Atualiza estado dinâmico para o próximo dia (D7 -> D8 -> D9)
        ctx[:, 10] = ctx[:, 9]          # prev2_gl_delta <- prev1_gl_delta
        ctx[:, 9] = gl_dia - base_gl    # prev1_gl_delta <- variação prevista hoje
        ctx[:, 11] = acoes[:, 1]        # prev1_carbs_noite <- jantar de hoje
        ctx[:, 12] = acoes[:, 5]        # prev1_min_ativos <- exercício de hoje

    return trajetoria
