"""
TP2_copules/tp2_niveau3_avance.py
===================================
NIVEAU 3 — AVANCÉ : VaR Copule, DCC dynamique, portefeuille robuste.

Fonctions :
    tp_cop3_1_var_monte_carlo()     — VaR copule vs gaussienne (Monte Carlo)
    tp_cop3_2_copule_dynamique()    — DCC-Copula : paramètre α_t dans le temps
    tp_cop3_3_portefeuille_robuste()— Frontière efficiente Copule vs Markowitz
    run_tp2_niveau3()               — Lance tous les exercices
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize
import warnings
warnings.filterwarnings('ignore')

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_tp_dataset, compute_pseudo_observations
from TP2_copules.tp2_niveau1_basic import simulate_copula
from TP2_copules.tp2_niveau2_estimation import _loglik_clayton


# ─────────────────────────────────────────────
# EXERCICE 1 — VaR Copule vs VaR Gaussienne
# ─────────────────────────────────────────────

def tp_cop3_1_var_monte_carlo(
        dataset: str = "sp500_gold",
        start: str = "2005-01-01",
        end: str = "2023-12-31",
        weights: list = None,
        copula: str = "clayton",
        alpha_cop: float = 1.5,
        n_sim: int = 50000,
        var_levels: list = None,
        save_fig: bool = False,
        figname: str = "cop3_1_var_copule.png"
) -> dict:
    """
    Compare la VaR et l'Expected Shortfall (ES) d'un portefeuille
    calculées avec :
        (A) Hypothèse gaussienne multivariée (standard réglementaire)
        (B) Simulation Monte Carlo depuis une copule de Clayton

    Paramètres
    ----------
    weights  : list — Poids du portefeuille (None = 50/50)
    alpha_cop: float — Paramètre de la copule Clayton
    n_sim    : int  — Nombre de simulations Monte Carlo

    Retourne
    --------
    dict — VaR et ES pour les deux méthodes
    """
    if var_levels is None:
        var_levels = [0.01, 0.05, 0.10]

    print(f"\n[Téléchargement] {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)
    df = df.dropna()
    n  = len(df)

    if weights is None:
        weights = [0.5, 0.5]
    w = np.array(weights[:len(df.columns)])
    w = w / w.sum()

    # Statistiques des marginales
    r1 = df.iloc[:, 0].values
    r2 = df.iloc[:, 1].values
    mu1, sig1 = np.mean(r1), np.std(r1)
    mu2, sig2 = np.mean(r2), np.std(r2)
    rho = np.corrcoef(r1, r2)[0, 1]

    # ── Méthode A : Monte Carlo Gaussien ──
    cov_mat = np.array([[sig1**2, rho*sig1*sig2],
                         [rho*sig1*sig2, sig2**2]])
    np.random.seed(42)
    sim_gauss = np.random.multivariate_normal([mu1, mu2], cov_mat, n_sim)
    port_gauss = sim_gauss @ w

    # ── Méthode B : Monte Carlo Copule ──
    u, v = simulate_copula(copula, n=n_sim, param=alpha_cop, seed=42)
    # Inverser les marginales (Student-t ajustée sur les données)
    nu_fit = 5.0
    r1_sim = stats.t.ppf(u, df=nu_fit, loc=mu1, scale=sig1)
    r2_sim = stats.t.ppf(v, df=nu_fit, loc=mu2, scale=sig2)
    port_cop = r1_sim * w[0] + r2_sim * w[1]

    # ── Calcul VaR et ES ──
    results = {}
    for level in var_levels:
        q_g   = np.percentile(port_gauss, level * 100)
        q_c   = np.percentile(port_cop,   level * 100)
        es_g  = np.mean(port_gauss[port_gauss <= q_g])
        es_c  = np.mean(port_cop[port_cop <= q_c])
        surplus = abs(q_c - q_g) / abs(q_g) * 100
        results[f"VaR_{int((1-level)*100)}%"] = {
            'Gaussienne': q_g, 'Copule': q_c,
            'ES_Gauss': es_g, 'ES_Copule': es_c,
            'Surplus_risque_%': surplus
        }

    # ── Visualisation ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        f"VaR et ES — Gaussienne vs Copule {copula.capitalize()}\n"
        f"Portefeuille : {df.columns[0].replace('r_','')} ({w[0]:.0%}) "
        f"+ {df.columns[1].replace('r_','')} ({w[1]:.0%})  "
        f"|  N simul. = {n_sim:,}",
        fontsize=12, fontweight='bold'
    )

    xmin = min(port_gauss.min(), port_cop.min())
    xmax = max(port_gauss.max(), port_cop.max())
    bins = np.linspace(xmin, xmax, 200)

    axes[0].hist(port_gauss, bins=bins, density=True, alpha=0.5,
                  color='#1f4e79', label='Gaussienne')
    axes[0].hist(port_cop, bins=bins, density=True, alpha=0.5,
                  color='#c00000', label=f'Copule {copula.capitalize()}')

    for level in var_levels:
        q_g = np.percentile(port_gauss, level * 100)
        q_c = np.percentile(port_cop,   level * 100)
        axes[0].axvline(q_g, color='#1f4e79', linestyle='--', lw=1.5,
                         label=f"VaR{int((1-level)*100)}% Gauss={q_g:.3f}")
        axes[0].axvline(q_c, color='#c00000', linestyle='-', lw=1.5,
                         label=f"VaR{int((1-level)*100)}% Copule={q_c:.3f}")

    axes[0].set_xlim(xmin, 0.05)
    axes[0].set_title("Distribution des rendements du portefeuille\n"
                       "(Queue gauche = risque extrême)", fontweight='bold')
    axes[0].set_xlabel("Rendement journalier")
    axes[0].set_ylabel("Densité")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.2)

    # Tableau comparatif
    axes[1].axis('off')
    table_data = []
    table_cols = ["Niveau", "VaR Gauss.", "VaR Copule",
                   "ES Gauss.", "ES Copule", "Surplus risque"]
    for level in var_levels:
        key = f"VaR_{int((1-level)*100)}%"
        r   = results[key]
        table_data.append([
            f"{(1-level)*100:.0f}%",
            f"{r['Gaussienne']:.4f}",
            f"{r['Copule']:.4f}",
            f"{r['ES_Gauss']:.4f}",
            f"{r['ES_Copule']:.4f}",
            f"{r['Surplus_risque_%']:.1f}%"
        ])

    tbl = axes[1].table(
        cellText=table_data, colLabels=table_cols,
        cellLoc='center', loc='center',
        bbox=[0, 0.3, 1, 0.6]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#1f4e79')
            cell.set_text_props(color='white', fontweight='bold')
        elif col == 5:
            cell.set_facecolor('#ffd966')

    axes[1].set_title(
        "Tableau VaR / ES — Gaussienne vs Copule\n"
        "(Le surplus risque = capital réglementaire supplémentaire)",
        fontweight='bold'
    )

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*65)
    print("RÉSULTATS — VaR et ES (Gaussienne vs Copule)")
    print("="*65)
    for level in var_levels:
        key = f"VaR_{int((1-level)*100)}%"
        r   = results[key]
        print(f"\n  Niveau {(1-level)*100:.0f}% :")
        print(f"    VaR Gaussienne : {r['Gaussienne']:.4f}   "
              f"ES Gaussienne : {r['ES_Gauss']:.4f}")
        print(f"    VaR Copule     : {r['Copule']:.4f}   "
              f"ES Copule     : {r['ES_Copule']:.4f}")
        print(f"    Sous-estimation Gaussienne : {r['Surplus_risque_%']:.1f}%")

    return results


# ─────────────────────────────────────────────
# EXERCICE 2 — Copule dynamique (DCC rolling)
# ─────────────────────────────────────────────

def tp_cop3_2_copule_dynamique(
        dataset: str = "sp500_gold",
        start: str = "2005-01-01",
        end: str = "2023-12-31",
        window: int = 120,
        save_fig: bool = False,
        figname: str = "cop3_2_dcc.png"
) -> pd.DataFrame:
    """
    Simule un modèle DCC-Copula simplifié en estimant le paramètre
    de la copule de Clayton sur des fenêtres glissantes.

    Approche : Rolling Window (120 jours) sur les pseudo-observations.
    Permet de voir α_t évoluer dans le temps et exploser en période de crise.

    Retourne
    --------
    pd.Series — Paramètre α_t au cours du temps
    """
    print(f"\n[Téléchargement] {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)
    df = df.dropna()
    n  = len(df)

    u_all = (df.iloc[:, 0].rank() / (n + 1)).values
    v_all = (df.iloc[:, 1].rank() / (n + 1)).values
    dates = df.index

    alphas, dates_roll = [], []

    for i in range(window, n):
        u_w = u_all[i-window:i]
        v_w = v_all[i-window:i]
        try:
            res = optimize.minimize(
                _loglik_clayton, [1.0], args=(u_w, v_w),
                method='L-BFGS-B', bounds=[(0.01, 20)],
                options={'maxiter': 200}
            )
            alphas.append(res.x[0])
        except Exception:
            alphas.append(np.nan)
        dates_roll.append(dates[i])

    alpha_series = pd.Series(alphas, index=dates_roll, name='alpha_Clayton')

    # Lambda_L théorique : 2^(-1/alpha)
    lambda_L = 2 ** (-1 / alpha_series.clip(lower=0.01))

    # ── Visualisation ──
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    fig.suptitle(
        f"Copule Dynamique (DCC-Clayton Rolling) — {dataset}\n"
        f"Fenêtre : {window} jours  |  {start} → {end}",
        fontsize=12, fontweight='bold'
    )

    # Rendements bruts
    axes[0].plot(df.index, df.iloc[:, 0].values, color='#1f4e79',
                  lw=0.7, alpha=0.8, label=df.columns[0].replace('r_',''))
    axes[0].set_title("Log-rendements", fontweight='bold')
    axes[0].set_ylabel("Rendement")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.2)

    # Alpha_t (paramètre dynamique)
    axes[1].fill_between(dates_roll, alpha_series.values, 0,
                          alpha=0.4, color='#c00000')
    axes[1].plot(dates_roll, alpha_series.values, color='#c00000', lw=0.8)
    axes[1].axhline(alpha_series.median(), color='black', lw=1.5,
                     linestyle='--', label=f"Médiane α = {alpha_series.median():.2f}")
    axes[1].set_title("Paramètre α_t (Clayton) — Évolue avec le régime de marché\n"
                       "Valeur élevée → forte dépendance à la baisse",
                       fontweight='bold', color='#c00000')
    axes[1].set_ylabel("α_t")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)

    # Lambda_L dynamique
    axes[2].fill_between(dates_roll, lambda_L.values, 0,
                          alpha=0.4, color='#7030a0')
    axes[2].plot(dates_roll, lambda_L.values, color='#7030a0', lw=0.8)
    axes[2].axhline(0.5, color='red', lw=1.5, linestyle='--',
                     label='Seuil risque systémique = 0.5')
    axes[2].set_title("λ_L(t) = 2^(-1/α_t) — Probabilité de double krach\n"
                       "Si λ_L > 0.5 : risque systémique confirmé",
                       fontweight='bold', color='#7030a0')
    axes[2].set_ylabel("λ_L(t)")
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.2)
    axes[2].set_xlabel("Date")

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    crisis_periods = dates_roll[np.array(alphas) > 2*np.nanmedian(alphas)]
    print(f"\n  Périodes de crise détectées (α > 2×médiane) :")
    print(f"  {len(crisis_periods)} jours en régime extrême "
          f"({len(crisis_periods)/len(alphas)*100:.1f}% de la période)")

    return alpha_series


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────

def run_tp2_niveau3(save_all: bool = False) -> None:
    print("\n" + "="*65)
    print("  TP2 COPULES — NIVEAU 3 : AVANCÉ (VaR, DCC, Portefeuille)")
    print("="*65)

    print("\n>>> EXERCICE 1 : VaR Copule vs Gaussienne (50K simulations)")
    tp_cop3_1_var_monte_carlo(
        dataset="sp500_gold", start="2005-01-01", end="2023-12-31",
        weights=[0.5, 0.5], copula="clayton", alpha_cop=1.5,
        n_sim=50000, var_levels=[0.01, 0.05],
        save_fig=save_all, figname="cop3_1_var.png"
    )

    print("\n>>> EXERCICE 2 : Copule Dynamique DCC-Clayton")
    tp_cop3_2_copule_dynamique(
        dataset="sp500_gold", start="2005-01-01", end="2023-12-31",
        window=120, save_fig=save_all, figname="cop3_2_dcc.png"
    )

    print("\n" + "="*65)
    print("  TP2 NIVEAU 3 TERMINÉ")
    print("="*65)


if __name__ == "__main__":
    run_tp2_niveau3(save_all=False)
