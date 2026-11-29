"""
Módulo de Visualização Científica e Painéis Explicativos do Projeto Final.
Gera todos os gráficos analíticos Data-Centric, avaliação de Redes Neurais, evolução do AG,
Fronteira de Pareto (Ideia 2), Crononutrição (Ideia 3), Personalização Clínica/Microbioma (Ideia 5)
e o Cardápio Visual com Fotos Reais de Pratos do CGMacros (Ideia 1).
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src.data_loader import CLINICAL_GROUP_PT
from src.genetic_recommender import GARecommendationResult


PALETTE_GROUPS = {
    "Healthy": "#2a9d8f",
    "Pre-Diabetes": "#e9c46a",
    "Type 2 Diabetes": "#e76f51",
}
PALETTE_GROUPS_PT = {
    "Saudável": "#2a9d8f",
    "Pré-Diabetes": "#e09f3e",
    "Diabetes Tipo 2": "#d62828",
}


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.dpi"] = 160
    plt.rcParams["axes.titlesize"] = 11.5
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def plot_datacentric_audit(
    bio_df: pd.DataFrame,
    sensor_audit: pd.DataFrame,
    daily_df: pd.DataFrame,
    save_path: str | None = None,
) -> plt.Figure:
    """Figura 1: Auditoria Data-Centric ( Estratificação HbA1c, Viés Libre vs Dexcom e Distribuições )."""
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (A) Estratificação clínica HbA1c vs Glicemia de Jejum + HOMA-IR
    ax = axes[0]
    for grp, color in PALETTE_GROUPS.items():
        sub = bio_df[bio_df["clinical_group"] == grp]
        lbl = f"{CLINICAL_GROUP_PT[grp]} (n={len(sub)})"
        sizes = np.clip(sub["homa_ir"].fillna(2.0) * 18.0 + 35.0, 35.0, 240.0)
        ax.scatter(
            sub["A1c PDL (Lab)"],
            sub["Fasting GLU - PDL (Lab)"],
            s=sizes,
            c=color,
            alpha=0.85,
            edgecolors="black",
            linewidth=0.7,
            label=lbl,
        )
    ax.axvline(5.7, color="#e09f3e", linestyle="--", linewidth=1.2, label="Limiar Pré-DM (5,7%)")
    ax.axvline(6.5, color="#d62828", linestyle="--", linewidth=1.2, label="Limiar DM2 (6,5%)")
    ax.set_xlabel("HbA1c Laboratorial (%)")
    ax.set_ylabel("Glicemia de Jejum (mg/dL)")
    ax.set_title("(A) Estratificação Clínica (45 Participantes)")
    ax.legend(fontsize=8, loc="upper left")

    # (B) Auditoria de Viés Sistemático entre Sensores (Dexcom GL - Libre GL)
    ax = axes[1]
    merged_s = sensor_audit.merge(bio_df[["subject", "clinical_group_pt"]], on="subject")
    sns.histplot(
        data=merged_s,
        x="dex_minus_libre_median",
        hue="clinical_group_pt",
        palette=PALETTE_GROUPS_PT,
        bins=14,
        multiple="stack",
        ax=ax,
    )
    if ax.get_legend() is not None:
        ax.get_legend().set_title("Grupo Clínico")
    med_bias = float(sensor_audit["dex_minus_libre_median"].median())
    ax.axvline(med_bias, color="black", linestyle="--", linewidth=1.5)
    ax.text(
        med_bias + 1.5,
        ax.get_ylim()[1] * 0.82,
        f"Mediana: +{med_bias:.1f} mg/dL\n(r mediano = {sensor_audit['sensor_corr'].median():.2f})",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.set_xlabel("Diferença Mediana: Dexcom GL − Libre GL (mg/dL)")
    ax.set_ylabel("Nº de Participantes")
    ax.set_title("(B) Viés entre Sensores CGM (Fusão Calibrada)")

    # (C) Distribuição de Calorias Registradas mostrando dias subnotificados (<500 kcal)
    ax = axes[2]
    ax.hist(
        daily_df.loc[daily_df["diet_logged_valid"] == 1, "logged_calories"],
        bins=24,
        color="#2a9d8f",
        alpha=0.85,
        edgecolor="white",
        label=f"Dias válidos (n={int((daily_df['diet_logged_valid']==1).sum())})",
    )
    ax.hist(
        daily_df.loc[daily_df["diet_logged_valid"] == 0, "logged_calories"],
        bins=10,
        color="#e76f51",
        alpha=0.85,
        edgecolor="white",
        label=f"Subnotificados (n={int((daily_df['diet_logged_valid']==0).sum())})",
    )
    ax.axvline(500, color="#d62828", linestyle="--", linewidth=1.4, label="Corte Data-Centric (500 kcal)")
    ax.set_xlabel("Ingestão Calórica Diária Registrada (kcal)")
    ax.set_ylabel("Nº de Dias Participante")
    ax.set_title("(C) Higiene Data-Centric de Registros Alimentares")
    ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_physiological_correlations(
    trans_df: pd.DataFrame, daily_df: pd.DataFrame, save_path: str | None = None
) -> plt.Figure:
    """Figura 2: Correlações com Variação Glicêmica Intra-Sujeito + Saúde Intestinal."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0))

    # (A) Correlações de Pearson com target_gl_delta
    feat_labels = {
        "prev1_gl_delta": "Inércia Glicêmica Ontem (GL t-1)",
        "base_gl_slope": "Tendência Glicêmica (D1..D6)",
        "prev2_gl_delta": "Inércia Glicêmica Anteontem (GL t-2)",
        "carb_cal_share": "% Calorias de Carboidratos",
        "ir_x_glycemic_pressure": "Resistência Insulínica × Pressão Glicêmica",
        "base_gl_fft_low": "Energia Espectral Baixa Freq. (FFT)",
        "post_meal_active_min": "Minutos Ativos Pós-Refeição (90 min)",
        "delta_act": "Aumento de Atividade vs. D1..D6",
        "protein_g": "Ingestão de Proteína Diária (g)",
        "delta_prot": "Aumento de Proteína vs. D1..D6",
        "prot_cal_share": "% Calorias de Proteínas",
    }
    cols = [c for c in feat_labels if c in trans_df.columns]
    corrs = trans_df[cols].corrwith(trans_df["target_gl_delta"]).sort_values()

    ax = axes[0]
    colors = ["#2a9d8f" if v < 0 else "#e76f51" for v in corrs.values]
    y_names = [feat_labels[c] for c in corrs.index]
    ax.barh(y_names, corrs.values, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Correlação de Pearson com Δ Glicose Diária (mg/dL)")
    ax.set_title("(A) Fatores que Reduzem (Verde) vs. Elevam (Coral) a Glicose")

    # (B) Perfil Glicêmico e Saúde Metabólica Intestinal (Viome)
    ax = axes[1]
    subj_agg = (
        daily_df.groupby(["subject", "clinical_group_pt", "Metabolic Fitness"], dropna=True)["gl_p95"]
        .mean()
        .reset_index()
    )
    subj_agg["Metabolic_Fitness_Label"] = subj_agg["Metabolic Fitness"].map(
        {1.0: "1 - Não Ótimo", 2.0: "2 - Médio", 3.0: "3 - Bom"}
    )
    sns.boxplot(
        data=subj_agg,
        x="clinical_group_pt",
        y="gl_p95",
        hue="Metabolic_Fitness_Label",
        order=["Saudável", "Pré-Diabetes", "Diabetes Tipo 2"],
        palette="YlGnBu",
        ax=ax,
    )
    ax.set_xlabel("Grupo Clínico")
    ax.set_ylabel("Pico Glicêmico Pós-Prandial Médio P95 (mg/dL)")
    ax.set_title("(B) Interação Perfil Clínico × Saúde Metabólica Intestinal (Viome)")
    ax.legend(title="Viome Metabolic Fitness", fontsize=8, title_fontsize=8.5)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_model_evaluation(
    cv_table: pd.DataFrame,
    nn_cv_rmse: float,
    histories: List[Dict],
    test_df: pd.DataFrame,
    nn_test_pred_delta: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Figura 3: Comparação de Modelos (CV), Curvas de Aprendizado Keras e Predição em Teste."""
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))

    # (A) Comparação de CV_RMSE entre modelos clássicos, ablação Data-Centric e Wide & Deep RNA
    ax = axes[0]
    plot_df = cv_table[cv_table["Modelo"] != "LinearRegression (OLS)"].copy()
    nn_row = pd.DataFrame(
        [{"Modelo": "Wide & Deep RNA (Multi-Input)", "CV_RMSE_Mean_mgdL": nn_cv_rmse}]
    )
    plot_df = pd.concat([plot_df[["Modelo", "CV_RMSE_Mean_mgdL"]], nn_row], ignore_index=True)
    plot_df = plot_df.sort_values("CV_RMSE_Mean_mgdL", ascending=False)

    bar_colors = [
        "#1d3557" if "Wide & Deep" in m else ("#2a9d8f" if "RandomForest" in m else "#a8dadc")
        for m in plot_df["Modelo"]
    ]
    bars = ax.barh(plot_df["Modelo"], plot_df["CV_RMSE_Mean_mgdL"], color=bar_colors, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, plot_df["CV_RMSE_Mean_mgdL"]):
        ax.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, max(plot_df["CV_RMSE_Mean_mgdL"]) * 1.18)
    ax.set_xlabel("RMSE de Validação Cruzada por Participante (mg/dL)")
    ax.set_title("(A) Desempenho em GroupKFold (Menor = Melhor)")

    # (B) Curvas de Aprendizado da Rede Neural Wide & Deep (Treino vs Validação)
    ax = axes[1]
    min_len = min(len(h["loss"]) for h in histories)
    tr_mat = np.array([h["loss"][:min_len] for h in histories])
    va_mat = np.array([h["val_loss"][:min_len] for h in histories])
    epochs = np.arange(1, min_len + 1)

    ax.plot(epochs, tr_mat.mean(axis=0), label="Loss Treino (Média Folds)", color="#1d3557", linewidth=2.0)
    ax.fill_between(
        epochs,
        tr_mat.mean(axis=0) - tr_mat.std(axis=0),
        tr_mat.mean(axis=0) + tr_mat.std(axis=0),
        color="#1d3557",
        alpha=0.15,
    )
    ax.plot(epochs, va_mat.mean(axis=0), label="Loss Validação (EarlyStopping)", color="#e76f51", linewidth=2.0)
    ax.fill_between(
        epochs,
        va_mat.mean(axis=0) - va_mat.std(axis=0),
        va_mat.mean(axis=0) + va_mat.std(axis=0),
        color="#e76f51",
        alpha=0.15,
    )
    ax.set_xlabel("Épocas de Treinamento")
    ax.set_ylabel(" Perda Composta MSE (0.8·GL + 0.2·P95)")
    ax.set_title("(B) Curvas de Aprendizado Wide & Deep RNA")
    ax.legend(fontsize=8.5)

    # (C) Predito vs Real nos 12 Participantes Inéditos de Teste
    ax = axes[2]
    y_true = test_df["target_gl_mean"].to_numpy(dtype=float)
    y_pred = test_df["base_gl_mean"].to_numpy(dtype=float) + nn_test_pred_delta
    for grp, color in PALETTE_GROUPS.items():
        mask = (test_df["clinical_group"] == grp).to_numpy()
        ax.scatter(
            y_true[mask],
            y_pred[mask],
            c=color,
            s=52,
            alpha=0.85,
            edgecolors="black",
            linewidth=0.6,
            label=CLINICAL_GROUP_PT[grp],
        )
    lims = [min(y_true.min(), y_pred.min()) - 6, max(y_true.max(), y_pred.max()) + 6]
    ax.plot(lims, lims, "k--", linewidth=1.2, label="Identidade (Perfeito)")
    rmse_te = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae_te = float(np.mean(np.abs(y_true - y_pred)))
    r2_te = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    ax.text(
        0.05,
        0.80,
        f"Teste (12 Pacientes Inéditos)\nRMSE = {rmse_te:.2f} mg/dL\nMAE  = {mae_te:.2f} mg/dL\nR²   = {r2_te:.3f}",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9),
    )
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Glicose Diária Real (mg/dL)")
    ax.set_ylabel("Glicose Diária Prevista RNA (mg/dL)")
    ax.set_title("(C) Generalização em Pacientes Nunca Vistos")
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_reward_hacking_comparison(
    res_unconstrained: GARecommendationResult,
    res_clinical: GARecommendationResult,
    save_path: str | None = None,
) -> plt.Figure:
    """Figura 4: Convergência Evolutiva do AG e Comparação AG Sem Restrições vs AG Clínico Humanizado."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.8))

    # (A) Curva de Evolução do Fitness (padrão clássico dos slides de AG!)
    ax = axes[0]
    gens = np.arange(1, len(res_clinical.fitness_history) + 1)
    ax.plot(
        gens,
        res_clinical.fitness_history,
        color="#1d3557",
        linewidth=2.3,
        label="Melhor Fitness da Geração (Elitismo)",
    )
    ax.plot(
        gens,
        res_clinical.mean_fitness_history,
        color="#457b9d",
        linestyle="--",
        linewidth=1.5,
        label="Fitness Médio da População",
    )
    ax.set_xlabel("Gerações do Algoritmo Genético")
    ax.set_ylabel("Valor da Função de Fitness Clínica")
    ax.set_title(f"(A) Convergência Evolutiva do AG (Participante #{res_clinical.subject:02d})")
    ax.legend(fontsize=9)

    # (B) Comparativo nutricional e de segurança: AG Ingênuo (Reward Hacking) vs AG Clínico
    ax = axes[1]
    u_df = res_unconstrained.best_plan_df
    c_df = res_clinical.best_plan_df

    metrics_names = [
        "Calorias/dia\n(÷10 kcal)",
        "Carboidratos\nTotais (g)",
        "Proteína\nDiária (g)",
        "Fibra\nDiária (g)",
        "Atividade\n(min/dia)",
        "Incerteza OOD\nRNA (×10)",
    ]
    u_vals = [
        u_df["calories_kcal"].mean() / 10.0,
        u_df["total_carbs_g"].mean(),
        u_df["protein_g"].mean(),
        u_df["fiber_g"].mean(),
        u_df["active_minutes"].mean(),
        res_unconstrained.recommended_pred_d9_std * 10.0,
    ]
    c_vals = [
        c_df["calories_kcal"].mean() / 10.0,
        c_df["total_carbs_g"].mean(),
        c_df["protein_g"].mean(),
        c_df["fiber_g"].mean(),
        c_df["active_minutes"].mean(),
        res_clinical.recommended_pred_d9_std * 10.0,
    ]

    x = np.arange(len(metrics_names))
    w = 0.36
    ax.bar(x - w / 2, u_vals, width=w, color="#e63946", edgecolor="black", label="AG Sem Restrições (Reward Hacking)")
    ax.bar(x + w / 2, c_vals, width=w, color="#2a9d8f", edgecolor="black", label="AG Clínico Humanizado (Proposto)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=8.5)
    ax.set_ylabel("Magnitude Média em D7..D9")
    ax.set_title("(B) Por que Restrições Fisiológicas São Essenciais na IA em Saúde")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_pareto_effort_modes(
    results_df: pd.DataFrame, save_path: str | None = None
) -> plt.Figure:
    """Figura 5: Fronteira de Pareto dos 3 Níveis de Esforço (Ideia 2) e Auditoria pelo Juiz RF."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0))

    # (A) Fronteira Esforço Comportamental x Redução de Glicose em D9 por Grupo Clínico
    ax = axes[0]
    grp_agg = (
        results_df.groupby(["clinical_group", "mode"], as_index=False)[["effort", "reduction_nn_mgdL"]]
        .mean()
    )
    mode_order = ["suave", "equilibrado", "intenso"]
    markers = {"suave": "o", "equilibrado": "s", "intenso": "D"}

    offsets_by_group = {
        "Type 2 Diabetes": (-28, 9),
        "Healthy": (7, -12),
        "Pre-Diabetes": (7, 7),
    }

    for grp, color in PALETTE_GROUPS.items():
        sub = grp_agg[grp_agg["clinical_group"] == grp].set_index("mode").loc[mode_order].reset_index()
        ax.plot(
            sub["effort"],
            sub["reduction_nn_mgdL"],
            color=color,
            linewidth=2.2,
            label=CLINICAL_GROUP_PT[grp],
        )
        xy_off = offsets_by_group.get(grp, (5, 6))
        for _, r in sub.iterrows():
            ax.scatter(
                r["effort"],
                r["reduction_nn_mgdL"],
                color=color,
                marker=markers[r["mode"]],
                s=95,
                edgecolors="black",
                zorder=5,
            )
            ax.annotate(
                r["mode"].capitalize(),
                (r["effort"], r["reduction_nn_mgdL"]),
                textcoords="offset points",
                xytext=xy_off,
                fontsize=8,
                fontweight="bold",
            )
    ax.set_xlabel("Índice de Esforço de Mudança de Hábito (0 = Hábito Atual D1..D6)")
    ax.set_ylabel("Redução Prevista da Glicose em D9 (mg/dL)")
    ax.set_title("(A) Fronteira de Pareto: Esforço × Redução Glicêmica (Ideia 2)")
    ax.legend(fontsize=8.5)

    # (B) Validação Cruzada de Modelos: Redução na RNA vs Redução no Juiz Independente (Random Forest)
    ax = axes[1]
    eq_df = results_df[results_df["mode"] == "equilibrado"].copy()
    x_pos = np.arange(len(eq_df))
    w = 0.36
    eq_df = eq_df.sort_values(["clinical_group", "subj"])
    labels = [f"#{int(s):02d}\n({CLINICAL_GROUP_PT[g][:4]})" for s, g in zip(eq_df["subj"], eq_df["clinical_group"])]

    ax.bar(
        x_pos - w / 2,
        eq_df["delta_nn"],
        width=w,
        color="#1d3557",
        edgecolor="black",
        label="Δ D9 Wide & Deep RNA (Otimizador)",
    )
    ax.bar(
        x_pos + w / 2,
        eq_df["delta_rf_judge"],
        width=w,
        color="#2a9d8f",
        edgecolor="black",
        label="Δ D9 Random Forest (Juiz Independente)",
    )
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Variação Glicêmica em D9 vs. Hábito D1..D6 (mg/dL)")
    ax.set_title("(B) Auditoria Anti-Reward-Hacking nos 12 Pacientes de Teste")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_representative_trajectories(
    case_windows: List[Dict[str, object]],
    case_results: List[GARecommendationResult],
    save_path: str | None = None,
) -> plt.Figure:
    """Figura 6: Trajetórias Completas D1..D6 (Observado) -> D7..D9 (Habitual vs Recomendado AG)."""
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), sharey=False)

    for ax, win, res in zip(axes, case_windows, case_results):
        d16 = win["days_d1_d6"].sort_values("day_idx")
        d79 = win["days_d7_d9"].sort_values("day_idx")

        days_hist = d16["day_idx"].to_numpy()
        gl_hist = d16["gl_mean"].to_numpy()
        days_fut = np.array([6, 7, 8, 9])

        hab_line = np.concatenate([[gl_hist[-1]], res.habitual_traj_d7_d9])
        rec_line = np.concatenate([[gl_hist[-1]], res.pred_traj_d7_d9])

        ax.axvspan(1, 6, color="#edf2f4", alpha=0.75, label="Janela Lida (D1..D6)")
        ax.axhspan(80, 140, color="#2a9d8f", alpha=0.08)
        ax.axvline(6.0, color="#495057", linestyle=":", linewidth=1.3)

        ax.plot(days_hist, gl_hist, "o-", color="#1d3557", linewidth=2.2, label="Observado Real (D1..D6)")
        ax.plot(
            d79["day_idx"].to_numpy(),
            d79["gl_mean"].to_numpy(),
            "x:",
            color="#adb5bd",
            linewidth=1.4,
            markersize=7,
            label="Observado Real (D7..D9)",
        )
        ax.plot(days_fut, hab_line, "s--", color="#e76f51", linewidth=2.0, label="Previsto s/ Intervenção")
        ax.plot(days_fut, rec_line, "D-", color="#2a9d8f", linewidth=2.5, label="Recomendado AG (D7..D9)")
        ax.scatter(
            [9],
            [res.judge_recommended_d9_gl],
            marker="*",
            s=170,
            color="#ffb703",
            edgecolors="black",
            zorder=6,
            label="Validação Juiz RF (D9)",
        )

        drop_val = res.recommended_pred_d9_gl - res.habitual_pred_d9_gl
        grp_pt = CLINICAL_GROUP_PT[res.clinical_group]
        a1c = win["profile_row"]["A1c PDL (Lab)"]
        ax.set_title(f"Participante #{res.subject:02d} — {grp_pt} (HbA1c {a1c:.1f}%)\nΔ D9 = {drop_val:+.1f} mg/dL")
        ax.set_xlabel("Dia de Monitoramento Contínuo")
        ax.set_ylabel("Glicose Média Diária (mg/dL)")
        ax.set_xticks(range(1, 10))
        ax.set_xticklabels([f"D{i}" for i in range(1, 10)])
        ax.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_visual_meal_plan(
    rec_result: GARecommendationResult,
    menu_items: List[Dict[str, object]],
    patient_window: Dict[str, object],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Figura 7 (Ideia 1 + Ideia 3): Painel Visual 3x3 com as FOTOS REAIS das refeições do CGMacros
    selecionadas pelo KNN para D7, D8 e D9, junto às metas de caminhada pós-prandial e glicose prevista!
    """
    set_plot_style()
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.2))
    grp_pt = CLINICAL_GROUP_PT[rec_result.clinical_group]
    a1c = patient_window["profile_row"]["A1c PDL (Lab)"]

    fig.suptitle(
        f"Cardápio Visual Personalizado (D7..D9) — Participante #{rec_result.subject:02d} ({grp_pt}, HbA1c {a1c:.1f}%)\n"
        f"Glicose Basal D1..D6: {rec_result.baseline_d1_d6_gl:.1f} mg/dL  →  Glicose Prevista D9: "
        f"{rec_result.recommended_pred_d9_gl:.1f} mg/dL (Juiz RF: {rec_result.judge_recommended_d9_gl:.1f} mg/dL)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    plan_df = rec_result.best_plan_df.set_index("day_label")
    day_labels = ["D7", "D8", "D9"]
    meal_cats = ["Breakfast", "Lunch", "Dinner"]

    lookup = {(m["day_label"], m["meal_category"]): m for m in menu_items}

    for r_idx, d_lbl in enumerate(day_labels):
        d_row = plan_df.loc[d_lbl]
        for c_idx, m_cat in enumerate(meal_cats):
            ax = axes[r_idx, c_idx]
            item = lookup[(d_lbl, m_cat)]
            try:
                with Image.open(item["photo_path"]) as im:
                    im_rgb = im.convert("RGB")
                    # Recorte central quadrado para apresentação uniforme
                    w, h = im_rgb.size
                    side = min(w, h)
                    left = (w - side) // 2
                    top = (h - side) // 2
                    im_crop = im_rgb.crop((left, top, left + side, top + side)).resize((320, 320))
                    ax.imshow(im_crop)
            except Exception:
                ax.text(0.5, 0.5, "Imagem indisponível", ha="center", va="center")

            ax.set_xticks([])
            ax.set_yticks([])
            title_prefix = f"{d_lbl} • {item['meal_pt']}"
            if c_idx == 2:
                title_prefix += f" (GL prev: {d_row['pred_gl_mean']:.1f})"
            ax.set_title(title_prefix, fontsize=10, fontweight="bold", pad=4)

            caption = (
                f"Meta: {item['target_calories']:.0f} kcal | C:{item['target_carbs']:.0f}g "
                f"P:{item['target_protein']:.0f}g Fib:{item['target_fiber']:.0f}g\n"
                f"Prato (#{item['matched_subject']:02d}, porção {item['portion_scale']:.2f}x): "
                f"{item['matched_calories']:.0f} kcal | C:{item['matched_carbs']:.0f}g P:{item['matched_protein']:.0f}g"
            )
            if c_idx == 1:
                caption += f"\nCaminhada pós-refeição dia: {d_row['post_meal_active_min']:.0f} min (Total ativo: {d_row['active_minutes']:.0f} min)"
            ax.set_xlabel(caption, fontsize=7.8, labelpad=4)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig
