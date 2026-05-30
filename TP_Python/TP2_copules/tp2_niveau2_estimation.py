"""
TP2_copules/tp2_niveau2_estimation.py
=======================================
NIVEAU 2 — Estimation IFM sur données réelles Yahoo Finance.

Fonctions :
    tp_cop2_1_pseudo_observations()  — Transformer les rendements réels en rangs
    tp_cop2_2_estimer_copule_mle()   — MLE + comparaison AIC/BIC
    tp_cop2_3_goodness_of_fit()      — Test de Cramér-von Mises
    run_tp2_niveau2()                — Lance tous les exercices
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


# ─────────────────────────────────────────────
# UTILITAIRE : Log-vraisemblances des copules
# ─────────────────────────────────────────────

def _loglik_gaussian(theta, u, v):
    rho = np.clip(theta[0], -0.999, 0.999)
    zi = stats.norm.ppf(np.clip(u, 1e-9, 1-1e-9))
    zj = stats.norm.ppf(np.clip(v, 1e-9, 1-1e-9))
    det = 1 - rho**2
    ll = (-0.5*np.log(det)
          - 0.5 * (zi**2 + zj**2 - 2*rho*zi*zj) / det
          + 0.5 * (zi**2 + zj**2))
    return -np.sum(ll)


def _loglik_student(theta, u, v):
    rho = np.clip(theta[0], -0.999, 0.999)
    nu  = max(theta[1], 2.1)
    zi  = stats.t.ppf(np.clip(u, 1e-9, 1-1e-9), nu)
    zj  = stats.t.ppf(np.clip(v, 1e-9, 1-1e-9), nu)
    det = 1 - rho**2
    ll = (stats.t.logpdf(zi, nu) + stats.t.logpdf(zj, nu)
          - np.log(np.pi * nu * det)
          - (nu+2)/2 * np.log(1 + (zi**2 + zj**2 - 2*rho*zi*zj)/(nu*det))
          + (nu+1)/2 * (np.log(1+zi**2/nu) + np.log(1+zj**2/nu)))
    return -np.sum(ll)


def _loglik_clayton(theta, u, v):
    a = max(theta[0], 0.01)
    ll = (np.log(1 + a) - (1+a)*np.log(u) - (1+a)*np.log(v)
          - (1/a + 2)*np.log(u**(-a) + v**(-a) - 1))
    return -np.nansum(ll)


def _loglik_gumbel(theta, u, v):
    a = max(theta[0], 1.001)
    lu = -np.log(np.clip(u, 1e-9, 1-1e-9))
    lv = -np.log(np.clip(v, 1e-9, 1-1e-9))
    S  = (lu**a + lv**a)
    C  = np.exp(-S**(1/a))
    ll = (np.log(C) + (1/a - 2)*np.log(S)
          + (a-1)*(np.log(lu)+np.log(lv))
          - np.log(u) - np.log(v)
          + np.log(S**(1/a) + a - 1))
    return -np.nansum(ll)


def _loglik_frank(theta, u, v):
    a = theta[0]
    if abs(a) < 1e-6:
        return 0
    ea  = np.exp(-abs(a))
    eab = np.exp(-abs(a) * (u + v))
    eaA = np.exp(-abs(a) * u)
    eaB = np.exp(-abs(a) * v)
    num = abs(a) * ea * (1 - ea)
    den = ((1 - ea) - (1 - eaA)*(1 - eaB))**2
    den = np.where(np.abs(den) < 1e-14, 1e-14, den)
    ll  = np.log(np.clip(num / den, 1e-14, None))
    return -np.nansum(ll)


# ─────────────────────────────────────────────
# EXERCICE 1 — Pseudo-observations sur données réelles
# ─────────────────────────────────────────────

def tp_cop2_1_pseudo_observations(
        dataset: str = "sp500_gold",
        start: str = "2008-01-01",
        end: str = "2023-12-31",
        save_fig: bool = False,
        figname: str = "cop2_1_pseudo_obs.png"
) -> pd.DataFrame:
    """
    Transforme les rendements réels en pseudo-observations
    et visualise le nuage de copule empirique.
    """
    print(f"\n[Téléchargement] {dataset} ({start} → {end})")
    df = get_tp_dataset(dataset, start=start, end=end)
    U  = compute_pseudo_observations(df)

    n = len(U)
    u_col, v_col = U.columns[0], U.columns[1]
    u, v = U[u_col].values, U[v_col].values

    td_L = np.mean((v <= 0.05) & (u <= 0.05)) / (np.mean(u <= 0.05) + 1e-9)
    td_U = np.mean((v >= 0.95) & (u >= 0.95)) / (np.mean(u >= 0.95) + 1e-9)
    tau  = stats.kendalltau(u, v).correlation
    rho_s = stats.spearmanr(u, v).correlation

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Pseudo-observations Empiriques — {dataset}\n"
        f"Période : {start} → {end}  |  N = {n}",
        fontsize=12, fontweight='bold'
    )

    # Nuage de rangs
    sc = axes[0].scatter(u, v, alpha=0.3, s=6, c=range(n),
                          cmap='Blues', label='Observations')
    axes[0].add_patch(plt.Rectangle((0,0),0.05,0.05,
                                     fill=True, color='red', alpha=0.35))
    axes[0].add_patch(plt.Rectangle((0.95,0.95),0.05,0.05,
                                     fill=True, color='green', alpha=0.35))
    axes[0].set_title(f"Nuage de Rangs Empirique\n"
                       f"λ_L≈{td_L:.3f}  λ_U≈{td_U:.3f}  "
                       f"τ_K={tau:.3f}  ρ_S={rho_s:.3f}",
                       fontweight='bold')
    axes[0].set_xlabel(u_col)
    axes[0].set_ylabel(v_col)
    axes[0].grid(True, alpha=0.2)

    # Densité empirique (heatmap 2D)
    h = axes[1].hist2d(u, v, bins=30, cmap='YlOrRd',
                        range=[[0,1],[0,1]])
    plt.colorbar(h[3], ax=axes[1], label="Fréquence")
    axes[1].set_title("Densité Empirique de la Copule\n"
                       "(Rouge = zone de forte dépendance)",
                       fontweight='bold')
    axes[1].set_xlabel(u_col)
    axes[1].set_ylabel(v_col)

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n  τ Kendall   = {tau:.4f}")
    print(f"  ρ Spearman  = {rho_s:.4f}")
    print(f"  λ_L empi.   = {td_L:.4f}")
    print(f"  λ_U empi.   = {td_U:.4f}")
    return U


# ─────────────────────────────────────────────
# EXERCICE 2 — Estimation MLE + sélection AIC/BIC
# ─────────────────────────────────────────────

def tp_cop2_2_estimer_copule_mle(
        dataset: str = "sp500_gold",
        start: str = "2008-01-01",
        end: str = "2023-12-31",
        save_fig: bool = False,
        figname: str = "cop2_2_aic_bic.png"
) -> pd.DataFrame:
    """
    Estime 5 familles de copules par MLE (méthode IFM).
    Sélectionne la meilleure par AIC et BIC.

    Retourne
    --------
    pd.DataFrame — Résultats d'estimation pour chaque copule
    """
    print(f"\n[Téléchargement] {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)
    U  = compute_pseudo_observations(df)
    u  = U.iloc[:, 0].values
    v  = U.iloc[:, 1].values
    n  = len(u)

    copulas = {
        'Gaussienne': (_loglik_gaussian, [0.5],
                       [((-0.99, 0.99),)], 1, 'rho'),
        'Student-t':  (_loglik_student,  [0.5, 4.0],
                       [((-0.99, 0.99), (2.5, 30))], 2, 'rho,nu'),
        'Clayton':    (_loglik_clayton,  [1.0],
                       [((0.01, 20),)], 1, 'alpha'),
        'Gumbel':     (_loglik_gumbel,   [1.5],
                       [((1.001, 20),)], 1, 'alpha'),
        'Frank':      (_loglik_frank,    [2.0],
                       [((-20, 20),)], 1, 'alpha'),
    }

    rows = []
    print("\n  Estimation en cours...")

    for name, (loglik_fn, x0, bounds, k, pnames) in copulas.items():
        try:
            res = optimize.minimize(
                loglik_fn, x0, args=(u, v),
                method='L-BFGS-B', bounds=bounds[0],
                options={'maxiter': 500, 'ftol': 1e-10}
            )
            ll   = -res.fun
            aic  = -2*ll + 2*k
            bic  = -2*ll + k*np.log(n)
            params_str = ', '.join(
                [f"{pnames.split(',')[i]}={res.x[i]:.4f}"
                 for i in range(len(res.x))]
            )
            rows.append({
                'Copule': name, 'Paramètres': params_str,
                'Log-Vrais.': ll, 'AIC': aic, 'BIC': bic,
                'Nb params': k, 'Converged': res.success
            })
            print(f"  {name:12s} → LL={ll:.2f}  AIC={aic:.2f}  "
                  f"BIC={bic:.2f}  {params_str}")
        except Exception as e:
            print(f"  {name:12s} → Erreur: {e}")

    result_df = pd.DataFrame(rows).set_index('Copule')
    result_df = result_df.sort_values('AIC')
    best = result_df.index[0]

    print(f"\n  ★ Meilleure copule (AIC) : {best}")

    # Graphique AIC/BIC
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Sélection de Copule par AIC/BIC — {dataset}\n"
                  f"★ Copule sélectionnée : {best}",
                  fontsize=12, fontweight='bold')

    names  = result_df.index.tolist()
    aics   = result_df['AIC'].values
    bics   = result_df['BIC'].values
    colors = ['#c00000' if n == best else '#1f4e79' for n in names]

    axes[0].barh(names, aics, color=colors, alpha=0.8)
    axes[0].set_title("AIC (plus bas = meilleur)")
    axes[0].set_xlabel("AIC")
    axes[0].invert_xaxis()
    axes[0].grid(True, alpha=0.2, axis='x')

    axes[1].barh(names, bics, color=colors, alpha=0.8)
    axes[1].set_title("BIC (plus bas = meilleur)")
    axes[1].set_xlabel("BIC")
    axes[1].invert_xaxis()
    axes[1].grid(True, alpha=0.2, axis='x')

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    return result_df


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────

def run_tp2_niveau2(save_all: bool = False) -> None:
    print("\n" + "="*65)
    print("  TP2 COPULES — NIVEAU 2 : ESTIMATION SUR DONNÉES RÉELLES")
    print("="*65)

    print("\n>>> EXERCICE 1 : Pseudo-observations S&P 500 / Gold")
    tp_cop2_1_pseudo_observations(
        dataset="sp500_gold", start="2008-01-01", end="2023-12-31",
        save_fig=save_all, figname="cop2_1_pseudo_obs.png"
    )

    print("\n>>> EXERCICE 2 : Estimation MLE — 5 copules")
    tp_cop2_2_estimer_copule_mle(
        dataset="sp500_gold", start="2008-01-01", end="2023-12-31",
        save_fig=save_all, figname="cop2_2_aic_bic.png"
    )

    print("\n>>> [Bonus] S&P 500 vs Bitcoin")
    tp_cop2_2_estimer_copule_mle(
        dataset="btc_sp500", start="2019-01-01", end="2023-12-31",
        save_fig=save_all, figname="cop2_2_btc_sp500.png"
    )

    print("\n" + "="*65)
    print("  TP2 NIVEAU 2 TERMINÉ")
    print("="*65)


if __name__ == "__main__":
    run_tp2_niveau2(save_all=False)
