"""
TP3_hybride/tp3_wavelet_copula.py
====================================
NIVEAU AVANCÉ — Pipeline complet Wavelet-Copula.

Objectifs :
    1. Décomposer MODWT les rendements de 2 actifs
    2. Estimer une copule de Clayton par niveau de décomposition
    3. Visualiser lambda_L(j) croissant avec l'horizon
    4. Comparer avec la copule sur données brutes

Fonctions :
    tp3_1_pipeline_wavelet_copula()  — Pipeline complet MODWT + Copule
    tp3_2_lambda_par_niveau()        — Graphique λ_L par niveau
    tp3_3_compare_brut_vs_filtre()   — Brut vs filtré par niveau
    run_tp3_hybride()                — Lance tout
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize
import pywt
import warnings
warnings.filterwarnings('ignore')

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_tp_dataset
from TP2_copules.tp2_niveau2_estimation import _loglik_clayton, _loglik_gumbel, _loglik_gaussian


# ─────────────────────────────────────────────
# UTILITAIRES
# ─────────────────────────────────────────────

def _decompose_level(series: np.ndarray, wavelet: str, level: int,
                      target_level: int) -> np.ndarray:
    """Retourne la composante D_{target_level} de la décomposition DWT."""
    n      = len(series)
    coeffs = pywt.wavedec(series, wavelet, level=level, mode='periodization')
    c_zero = [np.zeros_like(c) for c in coeffs]
    idx    = level - target_level + 1   # index dans coeffs
    if idx < 0 or idx >= len(coeffs):
        return np.zeros(n)
    c_zero[idx] = coeffs[idx]
    return pywt.waverec(c_zero, wavelet, mode='periodization')[:n]


def _pseudo_obs(x: np.ndarray, y: np.ndarray) -> tuple:
    """Pseudo-observations uniformes sur (0,1) pour un couple (x,y)."""
    n  = len(x)
    ux = stats.rankdata(x) / (n + 1)
    vy = stats.rankdata(y) / (n + 1)
    return ux, vy


def _estimate_clayton(u: np.ndarray, v: np.ndarray) -> dict:
    """Estime la copule Clayton par MLE. Retourne alpha et lambda_L."""
    try:
        res = optimize.minimize(
            _loglik_clayton, [1.0], args=(u, v),
            method='L-BFGS-B', bounds=[(0.01, 20)],
            options={'maxiter': 300}
        )
        alpha   = res.x[0]
        lambda_L = 2 ** (-1 / alpha)
        ll      = -res.fun
        return {'alpha': alpha, 'lambda_L': lambda_L, 'loglik': ll,
                'converged': res.success}
    except Exception:
        return {'alpha': np.nan, 'lambda_L': np.nan,
                'loglik': np.nan, 'converged': False}


# ─────────────────────────────────────────────
# EXERCICE 1 — Pipeline complet Wavelet-Copula
# ─────────────────────────────────────────────

def tp3_1_pipeline_wavelet_copula(
        dataset: str = "sp500_gold",
        start: str = "2005-01-01",
        end: str = "2023-12-31",
        wavelet: str = 'db4',
        max_level: int = 5,
        save_fig: bool = False,
        figname: str = "tp3_1_wavelet_copula_pipeline.png"
) -> pd.DataFrame:
    """
    Pipeline complet Wavelet-Copula :
        1. Télécharger les données (yfinance)
        2. Décomposer les deux actifs par MODWT à J niveaux
        3. Transformer chaque niveau en pseudo-observations
        4. Estimer une copule Clayton par niveau
        5. Visualiser α_j et λ_L(j) en fonction de l'horizon

    Réplique la méthodologie de Reboredo & Rivera-Castro (2014).

    Retourne
    --------
    pd.DataFrame — alpha_j et lambda_L_j pour chaque niveau
    """
    print(f"\n[Téléchargement] {dataset} ({start} → {end})")
    df = get_tp_dataset(dataset, start=start, end=end)
    df = df.dropna()
    n  = len(df)

    r1 = df.iloc[:, 0].values
    r2 = df.iloc[:, 1].values
    a1 = df.columns[0].replace('r_', '')
    a2 = df.columns[1].replace('r_', '')

    # Estimation sur données brutes (référence)
    u_raw, v_raw = _pseudo_obs(r1, r2)
    raw_est = _estimate_clayton(u_raw, v_raw)

    print(f"\n  Actifs : {a1} et {a2}  |  N = {n}  |  Ondelette : {wavelet}")
    print(f"  Estimation copule sur données BRUTES :")
    print(f"    α = {raw_est['alpha']:.4f}  |  λ_L = {raw_est['lambda_L']:.4f}")

    # Estimation par niveau
    levels = list(range(1, max_level + 1))
    rows   = []

    print(f"\n  Estimation par niveau de décomposition :")
    print(f"  {'Niveau':10s}  {'Horizon':20s}  {'α_j':>8s}  {'λ_L_j':>8s}")
    print("  " + "-"*55)

    horizon_labels = {
        1: "2–4 jours (HFT)",
        2: "4–8 jours (momentum)",
        3: "8–16 jours (rééquil.)",
        4: "16–32 jours (mensuel)",
        5: "32–64 jours (trimestr.)",
        6: "64–128 jours (semestr.)",
    }

    for j in levels:
        d1_j = _decompose_level(r1, wavelet, max_level, j)
        d2_j = _decompose_level(r2, wavelet, max_level, j)

        # Vérifier variance non nulle
        if np.var(d1_j) < 1e-14 or np.var(d2_j) < 1e-14:
            continue

        uj, vj = _pseudo_obs(d1_j, d2_j)
        est_j  = _estimate_clayton(uj, vj)
        hor    = horizon_labels.get(j, f"~{2**j}-{2**(j+1)} jours")

        rows.append({
            'Niveau': f'D{j}',
            'Horizon': hor,
            'alpha': est_j['alpha'],
            'lambda_L': est_j['lambda_L'],
            'loglik': est_j['loglik'],
            'converged': est_j['converged']
        })
        print(f"  D{j:9s}  {hor:20s}  "
              f"{est_j['alpha']:>8.4f}  {est_j['lambda_L']:>8.4f}")

    result_df = pd.DataFrame(rows).set_index('Niveau')

    # Référence brute
    print(f"\n  {'RAW':10s}  {'Données brutes':20s}  "
          f"{raw_est['alpha']:>8.4f}  {raw_est['lambda_L']:>8.4f}")

    # ── Visualisation ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Pipeline Wavelet-Copula — {a1} / {a2}\n"
        f"Ondelette : {wavelet}  |  {start} → {end}  |  N={n}",
        fontsize=12, fontweight='bold'
    )

    x     = range(len(result_df))
    xlbls = [f"D{j}\n({horizon_labels.get(j,'').split('(')[0].strip()})"
             for j in levels if f'D{j}' in result_df.index]

    # Alpha par niveau
    axes[0].bar(x, result_df['alpha'].values, color='#c00000', alpha=0.75)
    axes[0].axhline(raw_est['alpha'], color='black', lw=2,
                     linestyle='--', label=f"α brut = {raw_est['alpha']:.3f}")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(xlbls, fontsize=9)
    axes[0].set_title("Paramètre α_j (Clayton) par niveau\n"
                       "Plus α est grand → plus la dépendance est forte",
                       fontweight='bold')
    axes[0].set_ylabel("α_j")
    axes[0].legend()
    axes[0].grid(True, alpha=0.2, axis='y')

    for i, v in enumerate(result_df['alpha'].values):
        axes[0].text(i, v + 0.05, f"{v:.3f}", ha='center',
                      va='bottom', fontsize=9, fontweight='bold')

    # Lambda_L par niveau
    axes[1].bar(x, result_df['lambda_L'].values, color='#7030a0', alpha=0.75)
    axes[1].axhline(raw_est['lambda_L'], color='black', lw=2,
                     linestyle='--',
                     label=f"λ_L brut = {raw_est['lambda_L']:.3f}")
    axes[1].axhline(0.5, color='red', lw=1.5, linestyle=':',
                     alpha=0.7, label='Seuil systémique = 0.5')
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(xlbls, fontsize=9)
    axes[1].set_title("λ_L(j) = Probabilité de double krach\npar niveau d'ondelette",
                       fontweight='bold')
    axes[1].set_ylabel("λ_L(j)")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.2, axis='y')

    for i, v in enumerate(result_df['lambda_L'].values):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha='center',
                      va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*55)
    print("INTERPRÉTATION FINANCIÈRE")
    print("="*55)
    if len(result_df) > 1:
        min_l = result_df['lambda_L'].idxmin()
        max_l = result_df['lambda_L'].idxmax()
        print(f"  λ_L MINIMUM : {min_l} ({result_df.loc[min_l,'Horizon']})")
        print(f"  λ_L MAXIMUM : {max_l} ({result_df.loc[max_l,'Horizon']})")
        trend = "CROÎT avec l'horizon" if (
            result_df['lambda_L'].iloc[-1] > result_df['lambda_L'].iloc[0]
        ) else "DÉCROÎT avec l'horizon"
        print(f"\n  La dépendance de queue {trend}")
        print("  → Contagion plus forte sur cycles longs que sur bruit court terme")

    return result_df


# ─────────────────────────────────────────────
# EXERCICE 2 — Comparaison brut vs filtré
# ─────────────────────────────────────────────

def tp3_2_compare_brut_vs_filtre(
        dataset: str = "sp500_gold",
        start: str = "2005-01-01",
        end: str = "2023-12-31",
        target_level: int = 3,
        wavelet: str = 'db4',
        save_fig: bool = False,
        figname: str = "tp3_2_brut_vs_filtre.png"
) -> None:
    """
    Compare le nuage de rangs des données brutes
    avec le nuage de rangs du niveau D_{target_level}.

    Montre comment le filtrage MODWT "purifie" la dépendance
    en isolant un seul horizon temporel.
    """
    print(f"\n[Téléchargement] {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)
    df = df.dropna()
    n  = len(df)

    r1 = df.iloc[:, 0].values
    r2 = df.iloc[:, 1].values
    a1 = df.columns[0].replace('r_', '')
    a2 = df.columns[1].replace('r_', '')

    # Pseudo-obs brutes
    u_raw, v_raw = _pseudo_obs(r1, r2)

    # Composante D_j
    max_lev = max(target_level + 1, 5)
    d1_j = _decompose_level(r1, wavelet, max_lev, target_level)
    d2_j = _decompose_level(r2, wavelet, max_lev, target_level)
    uj, vj = _pseudo_obs(d1_j, d2_j)

    # Estimations
    raw_est = _estimate_clayton(u_raw, v_raw)
    flt_est = _estimate_clayton(uj, vj)

    horizon_labels = {1:"2-4j",2:"4-8j",3:"8-16j",4:"16-32j",5:"32-64j"}
    hor = horizon_labels.get(target_level, f"~{2**target_level}j")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(
        f"Nuage de Rangs : Données Brutes vs Niveau D{target_level} ({hor})\n"
        f"Actifs : {a1} / {a2}  |  {start} → {end}",
        fontsize=12, fontweight='bold'
    )

    def plot_scatter(ax, u, v, est, title, color):
        ax.scatter(u, v, alpha=0.25, s=5, color=color)
        q = 0.05
        ax.add_patch(plt.Rectangle((0,0), q, q, color='red', alpha=0.35))
        ax.add_patch(plt.Rectangle((1-q,1-q), q, q, color='green', alpha=0.35))
        ax.set_title(
            f"{title}\n"
            f"α={est['alpha']:.3f}  λ_L={est['lambda_L']:.3f}",
            fontweight='bold'
        )
        ax.set_xlabel("u")
        ax.set_ylabel("v")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(True, alpha=0.15)

    plot_scatter(axes[0], u_raw, v_raw, raw_est,
                  f"Données BRUTES\n(mélange de tous les horizons)",
                  '#1f4e79')
    plot_scatter(axes[1], uj, vj, flt_est,
                  f"Niveau D{target_level} ({hor}) après MODWT\n"
                  f"(dépendance purifiée à cet horizon)",
                  '#c00000')

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n  Données brutes  : α={raw_est['alpha']:.4f}  "
          f"λ_L={raw_est['lambda_L']:.4f}")
    print(f"  Niveau D{target_level} ({hor}): α={flt_est['alpha']:.4f}  "
          f"λ_L={flt_est['lambda_L']:.4f}")


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────

def run_tp3_hybride(save_all: bool = False) -> None:
    print("\n" + "="*65)
    print("  TP3 HYBRIDE — WAVELET-COPULA (Niveau Recherche)")
    print("="*65)

    print("\n>>> EXERCICE 1 : Pipeline complet S&P 500 / Gold")
    result = tp3_1_pipeline_wavelet_copula(
        dataset="sp500_gold",
        start="2005-01-01", end="2023-12-31",
        wavelet='db4', max_level=5,
        save_fig=save_all, figname="tp3_1_pipeline.png"
    )
    print("\n  Résultat complet :")
    print(result[['alpha', 'lambda_L', 'Horizon']].to_string())

    print("\n>>> EXERCICE 2 : Brut vs Filtré — Niveau D3")
    tp3_2_compare_brut_vs_filtre(
        dataset="sp500_gold",
        start="2005-01-01", end="2023-12-31",
        target_level=3, wavelet='db4',
        save_fig=save_all, figname="tp3_2_brut_vs_filtre.png"
    )

    print("\n>>> [Bonus] S&P 500 / CAC 40 — Contagion transatlantique")
    tp3_1_pipeline_wavelet_copula(
        dataset="sp500_cac",
        start="2005-01-01", end="2023-12-31",
        wavelet='db4', max_level=5,
        save_fig=save_all, figname="tp3_bonus_sp_cac.png"
    )

    print("\n" + "="*65)
    print("  TP3 HYBRIDE TERMINÉ — Vous êtes prêt à publier !")
    print("="*65)


if __name__ == "__main__":
    run_tp3_hybride(save_all=False)
