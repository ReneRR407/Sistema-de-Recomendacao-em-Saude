"""
Gráficos principais do projeto (5 figuras limpas e diretas para apresentação):
  1. Exploração e limpeza dos dados (grupos, sensores e dias válidos)
  2. Comparação de modelos, curva de aprendizado da Rede Neural e teste
  3. Evolução do Algoritmo Genético e efeito das restrições de saúde
  4. Trajetórias D1..D9 para 3 pacientes (Saudável, Pré-Diabetes, Diabetes Tipo 2)
  5. Cardápio visual de 3 dias com fotos reais escolhidas pelo KNN
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image

from src.data_loader import GRUPOS_PT


CORES_GRUPOS = {
    "Healthy": "#2a9d8f",
    "Pre-Diabetes": "#e9c46a",
    "Type 2 Diabetes": "#e76f51",
}


def _configurar_estilo():
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150


def _salvar(fig, save_path):
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")


def plot_exploracao_dados(bio_df, resumo_sensores, daily_df, save_path=None):
    """Figura 1: Grupos clínicos, diferença entre sensores CGM e filtro de dias sem dieta."""
    _configurar_estilo()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # (A) Grupos clínicos por HbA1c e glicemia de jejum
    ax = axes[0]
    for grp, cor in CORES_GRUPOS.items():
        sub = bio_df[bio_df["clinical_group"] == grp]
        ax.scatter(
            sub["A1c PDL (Lab)"],
            sub["Fasting GLU - PDL (Lab)"],
            color=cor,
            s=65,
            edgecolors="black",
            linewidth=0.6,
            label=f"{GRUPOS_PT[grp]} (n={len(sub)})",
        )
    ax.axvline(5.7, color="#e09f3e", linestyle="--", linewidth=1.2)
    ax.axvline(6.5, color="#d62828", linestyle="--", linewidth=1.2)
    ax.set_xlabel("HbA1c (%)")
    ax.set_ylabel("Glicemia de Jejum (mg/dL)")
    ax.set_title("Grupos Clínicos (45 Participantes)")
    ax.legend(fontsize=8)

    # (B) Diferença entre os sensores Dexcom e Libre
    ax = axes[1]
    diffs = resumo_sensores["dex_minus_libre_median"].dropna()
    ax.hist(diffs, bins=12, color="#457b9d", edgecolor="white")
    med = float(diffs.median())
    ax.axvline(med, color="black", linestyle="--", linewidth=1.5, label=f"Mediana: +{med:.1f} mg/dL")
    ax.set_xlabel("Dexcom GL − Libre GL (mg/dL)")
    ax.set_ylabel("Participantes")
    ax.set_title("Diferença entre Sensores CGM")
    ax.legend(fontsize=8.5)

    # (C) Dias válidos vs. dias com subnotificação alimentar (< 500 kcal)
    ax = axes[2]
    ax.hist(
        daily_df.loc[daily_df["diet_valid"] == 1, "logged_calories"],
        bins=22,
        color="#2a9d8f",
        alpha=0.85,
        edgecolor="white",
        label=f"Dias válidos (n={int((daily_df['diet_valid'] == 1).sum())})",
    )
    ax.hist(
        daily_df.loc[daily_df["diet_valid"] == 0, "logged_calories"],
        bins=10,
        color="#e76f51",
        alpha=0.85,
        edgecolor="white",
        label=f"Sem registro completo (n={int((daily_df['diet_valid'] == 0).sum())})",
    )
    ax.axvline(500, color="#d62828", linestyle="--", linewidth=1.3, label="Corte (500 kcal)")
    ax.set_xlabel("Calorias Registradas no Dia (kcal)")
    ax.set_ylabel("Nº de Dias")
    ax.set_title("Filtro de Dias com Dieta Válida")
    ax.legend(fontsize=8)

    fig.tight_layout()
    _salvar(fig, save_path)
    return fig


def plot_avaliacao_modelos(cv_df, history_nn, test_df, pred_delta_nn, save_path=None):
    """Figura 2: Comparação dos modelos na CV, curva de aprendizado e teste nos 12 pacientes."""
    _configurar_estilo()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # (A) Comparação de RMSE na validação cruzada por participante
    ax = axes[0]
    df_ord = cv_df.sort_values("CV_RMSE_mgdL", ascending=False)
    cores = ["#1d3557" if "Rede Neural" in m else "#a8dadc" for m in df_ord["Modelo"]]
    barras = ax.barh(df_ord["Modelo"], df_ord["CV_RMSE_mgdL"], color=cores, edgecolor="black", linewidth=0.6)
    for b, val in zip(barras, df_ord["CV_RMSE_mgdL"]):
        ax.text(val + 0.15, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5)
    ax.set_xlim(0, df_ord["CV_RMSE_mgdL"].max() * 1.18)
    ax.set_xlabel("RMSE na Validação Cruzada (mg/dL)")
    ax.set_title("Comparação de Modelos (Menor = Melhor)")

    # (B) Curva de aprendizado da Rede Neural
    ax = axes[1]
    epocas = range(1, len(history_nn["loss"]) + 1)
    ax.plot(epocas, history_nn["loss"], label="Treino", color="#1d3557", linewidth=2)
    ax.plot(epocas, history_nn["val_loss"], label="Validação", color="#e76f51", linewidth=2)
    ax.set_xlabel("Épocas")
    ax.set_ylabel("Erro Quadrático Médio (MSE)")
    ax.set_title("Curva de Aprendizado (Rede Neural Keras)")
    ax.legend(fontsize=8.5)

    # (C) Glicose real vs. prevista nos 12 pacientes inéditos
    ax = axes[2]
    y_true = test_df["target_gl_mean"].to_numpy(dtype=float)
    y_pred = test_df["base_gl_mean"].to_numpy(dtype=float) + pred_delta_nn
    for grp, cor in CORES_GRUPOS.items():
        m = (test_df["clinical_group"] == grp).to_numpy()
        ax.scatter(y_true[m], y_pred[m], color=cor, s=50, edgecolors="black", linewidth=0.5, label=GRUPOS_PT[grp])

    lims = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
    ax.plot(lims, lims, "k--", linewidth=1.1)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ax.text(
        0.05,
        0.82,
        f"Teste (12 pacientes)\nMAE  = {mae:.2f} mg/dL\nRMSE = {rmse:.2f} mg/dL",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
    )
    ax.set_xlabel("Glicose Real (mg/dL)")
    ax.set_ylabel("Glicose Prevista (mg/dL)")
    ax.set_title("Generalização nos 12 Pacientes de Teste")
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    _salvar(fig, save_path)
    return fig


def plot_evolucao_ag(res_sem_rest, res_com_rest, save_path=None):
    """Figura 3: Convergência do AG e comparação entre AG sem restrições vs. com restrições."""
    _configurar_estilo()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.5))

    # (A) Convergência do fitness nas gerações
    ax = axes[0]
    gens = range(1, len(res_com_rest.best_history) + 1)
    ax.plot(gens, res_com_rest.best_history, color="#1d3557", linewidth=2.2, label="Melhor indivíduo (Elitismo)")
    ax.plot(gens, res_com_rest.mean_history, color="#457b9d", linestyle="--", label="Média da população")
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness")
    ax.set_title(f"Evolução do Algoritmo Genético (Paciente #{res_com_rest.subject:02d})")
    ax.legend(fontsize=8.5)

    # (B) Comparação de médias em D7..D9: sem restrições vs. com restrições
    ax = axes[1]
    u = res_sem_rest.plano_df
    c = res_com_rest.plano_df
    metricas = ["Calorias\n(÷10 kcal)", "Carboidratos\nTotais (g)", "Proteína\n(g)", "Fibra\n(g)", "Atividade\n(min/dia)"]
    vals_u = [u["calorias_kcal"].mean() / 10, u["carbs_totais_g"].mean(), u["proteina_g"].mean(), u["fibra_g"].mean(), u["min_ativos"].mean()]
    vals_c = [c["calorias_kcal"].mean() / 10, c["carbs_totais_g"].mean(), c["proteina_g"].mean(), c["fibra_g"].mean(), c["min_ativos"].mean()]

    x = np.arange(len(metricas))
    w = 0.36
    ax.bar(x - w / 2, vals_u, width=w, color="#e63946", edgecolor="black", label="AG Sem Restrições")
    ax.bar(x + w / 2, vals_c, width=w, color="#2a9d8f", edgecolor="black", label="AG Com Restrições (Proposto)")
    ax.set_xticks(x)
    ax.set_xticklabels(metricas, fontsize=8.5)
    ax.set_ylabel("Média em D7..D9")
    ax.set_title("Importância das Restrições de Saúde no AG")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    _salvar(fig, save_path)
    return fig


def plot_trajetorias_pacientes(janelas_casos, resultados_casos, save_path=None):
    """Figura 4: Trajetória D1..D6 (real) -> D7..D9 (hábito mantido vs. recomendado pelo AG)."""
    _configurar_estilo()
    fig, axes = plt.subplots(1, len(janelas_casos), figsize=(15.5, 4.5))
    if len(janelas_casos) == 1:
        axes = [axes]

    for ax, win, res in zip(axes, janelas_casos, resultados_casos):
        d16 = win["days_d1_d6"].sort_values("day_idx")
        dias_hist = d16["day_idx"].to_numpy()
        gl_hist = d16["gl_mean"].to_numpy()
        dias_fut = np.array([6, 7, 8, 9])

        linha_hab = np.concatenate([[gl_hist[-1]], res.habitual_traj])
        linha_rec = np.concatenate([[gl_hist[-1]], res.rec_traj])

        ax.axvspan(1, 6, color="#edf2f4", alpha=0.8)
        ax.axvline(6.0, color="#495057", linestyle=":", linewidth=1.2)
        ax.plot(dias_hist, gl_hist, "o-", color="#1d3557", linewidth=2.0, label="Lido (D1..D6)")
        ax.plot(dias_fut, linha_hab, "s--", color="#e76f51", linewidth=1.8, label="Sem intervenção")
        ax.plot(dias_fut, linha_rec, "D-", color="#2a9d8f", linewidth=2.3, label="Recomendado (AG)")
        ax.scatter([9], [res.rec_d9_rf], marker="*", s=160, color="#ffb703", edgecolors="black", zorder=6, label="Conferência RF (D9)")

        delta = res.rec_d9_nn - res.habitual_d9_nn
        ax.set_title(f"Paciente #{res.subject:02d} — {res.clinical_group_pt}\nVariação em D9: {delta:+.1f} mg/dL")
        ax.set_xlabel("Dia")
        ax.set_ylabel("Glicose Média (mg/dL)")
        ax.set_xticks(range(1, 10))
        ax.set_xticklabels([f"D{i}" for i in range(1, 10)])
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    _salvar(fig, save_path)
    return fig


def plot_cardapio_visual(resultado_ag, cardapio, save_path=None):
    """Figura 5: Painel 3x3 com fotos reais das 9 refeições recomendadas pelo KNN."""
    _configurar_estilo()
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5))
    fig.suptitle(
        f"Cardápio Sugerido (D7..D9) — Paciente #{resultado_ag.subject:02d} ({resultado_ag.clinical_group_pt})\n"
        f"Glicose D1..D6: {resultado_ag.base_gl_d1_d6:.1f} mg/dL  →  Prevista em D9: {resultado_ag.rec_d9_nn:.1f} mg/dL",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    plano_idx = resultado_ag.plano_df.set_index("day_label")
    lookup = {(item["day_label"], item["meal_category"]): item for item in cardapio}

    for r, dia in enumerate(["D7", "D8", "D9"]):
        row_dia = plano_idx.loc[dia]
        for c, cat in enumerate(["Breakfast", "Lunch", "Dinner"]):
            ax = axes[r, c]
            item = lookup[(dia, cat)]
            try:
                with Image.open(item["photo_path"]) as im:
                    im_rgb = im.convert("RGB")
                    w, h = im_rgb.size
                    lado = min(w, h)
                    crop = im_rgb.crop(((w - lado) // 2, (h - lado) // 2, (w + lado) // 2, (h + lado) // 2))
                    ax.imshow(crop.resize((300, 300)))
            except Exception:
                ax.text(0.5, 0.5, "Foto indisponível", ha="center", va="center")

            ax.set_xticks([])
            ax.set_yticks([])
            titulo = f"{dia} • {item['meal_pt']}"
            if c == 2:
                titulo += f" (GL prev: {row_dia['pred_gl_mean']:.1f})"
            ax.set_title(titulo, fontsize=9.5, fontweight="bold")

            legenda = (
                f"Meta: {item['meta_kcal']:.0f} kcal | C:{item['meta_carbs']:.0f}g P:{item['meta_prot']:.0f}g\n"
                f"Prato (#{item['prato_sujeito']:02d}, {item['fator_porcao']:.2f}x): "
                f"{item['prato_kcal']:.0f} kcal | C:{item['prato_carbs']:.0f}g P:{item['prato_prot']:.0f}g"
            )
            if c == 1:
                legenda += f"\nAtividade física do dia: {row_dia['min_ativos']:.0f} min"
            ax.set_xlabel(legenda, fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _salvar(fig, save_path)
    return fig
