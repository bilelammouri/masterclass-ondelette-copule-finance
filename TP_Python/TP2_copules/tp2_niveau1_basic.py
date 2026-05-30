"""
TP2_copules/tp2_niveau1_basic.py
==================================
NIVEAU 1 — BASIC : Intuition et visualisation des copules.

Objectifs pédagogiques :
    1. Visualiser un nuage de rangs et identifier une copule
    2. Simuler depuis les 4 familles (Gaussienne, Student, Clayton, Gumbel)
    3. Visualiser la dépendance de queue graphiquement
    4. Comparer les copules sur un même nuage de points

Données : Synthétiques (pas d'internet requis)
Fonctions :
    tp_cop1_1_nuage_rangs()         — Nuage de rangs pour données synthétiques
    tp_cop1_2_simuler_copules()     — Simuler et visualiser les 4 familles
    tp_cop1_3_dependance_queue()    — Visualiser lambda_L et lambda_U
    tp_cop1_4_quiz_identification() — Quiz interactif : identifier la copule
    run_tp2_niveau1()               — Lance tous les exercices du niveau 1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import generate_bivariate_returns


# ──────────────────────────────────────────────────────────────
# UTILITAIRES INTERNES — Simulation de copules
# ──────────────────────────────────────────────────────────────

def _simulate_gaussian_copula(n: int, rho: float,
                                seed: int = 42) -> tuple:
    np.random.seed(seed)
    cov = np.array([[1, rho], [rho, 1]])
    z = np.random.multivariate_normal([0, 0], cov, n)
    u = stats.norm.cdf(z[:, 0])
    v = stats.norm.cdf(z[:, 1])
    return np.clip(u, 1e-6, 1-1e-6), np.clip(v, 1e-6, 1-1e-6)


def _simulate_student_copula(n: int, rho: float,
                               nu: float = 4, seed: int = 42) -> tuple:
    np.random.seed(seed)
    cov = np.array([[1, rho], [rho, 1]])
    z   = np.random.multivariate_normal([0, 0], cov, n)
    w   = np.random.chisquare(nu, n) / nu
    zt  = z / np.sqrt(w)[:, None]
    u   = stats.t.cdf(zt[:, 0], nu)
    v   = stats.t.cdf(zt[:, 1], nu)
    return np.clip(u, 1e-6, 1-1e-6), np.clip(v, 1e-6, 1-1e-6)


def _simulate_clayton_copula(n: int, alpha: float,
                               seed: int = 42) -> tuple:
    np.random.seed(seed)
    alpha = max(alpha, 0.01)
    gamma = np.random.gamma(1 / alpha, 1, n)
    e1    = np.random.exponential(1, n)
    e2    = np.random.exponential(1, n)
    u = (1 + e1 / gamma) ** (-1 / alpha)
    v = (1 + e2 / gamma) ** (-1 / alpha)
    return np.clip(u, 1e-6, 1-1e-6), np.clip(v, 1e-6, 1-1e-6)


def _simulate_gumbel_copula(n: int, alpha: float,
                              seed: int = 42) -> tuple:
    np.random.seed(seed)
    alpha = max(alpha, 1.0)
    # Simulation via loi stable de Lévy
    from scipy.stats import levy_stable
    beta_stable = 1.0
    scale = (np.cos(np.pi / (2 * alpha))) ** alpha
    s = levy_stable.rvs(1/alpha, beta_stable,
                         loc=0, scale=scale, size=n)
    e1 = np.random.exponential(1, n)
    e2 = np.random.exponential(1, n)
    u = np.exp(-(e1 / s) ** (1/alpha))
    v = np.exp(-(e2 / s) ** (1/alpha))
    return np.clip(u, 1e-6, 1-1e-6), np.clip(v, 1e-6, 1-1e-6)


def _simulate_frank_copula(n: int, alpha: float,
                             seed: int = 42) -> tuple:
    np.random.seed(seed)
    p = np.random.uniform(0, 1, n)
    q = np.random.uniform(0, 1, n)
    if abs(alpha) < 1e-6:
        return p, q
    ea = np.exp(-abs(alpha))
    v_num = q * (ea - 1)
    v_den = np.exp(-abs(alpha) * p) * (q - 1) + 1 - q
    v_den = np.where(np.abs(v_den) < 1e-12, 1e-12, v_den)
    v = -np.log(1 + v_num / v_den) / abs(alpha)
    v = np.clip(v, 1e-6, 1-1e-6)
    u = np.clip(p, 1e-6, 1-1e-6)
    return u, v


def simulate_copula(copula: str, n: int,
                     param: float, nu: float = 4,
                     seed: int = 42) -> tuple:
    """
    Interface unifiée de simulation de copules.

    Paramètres
    ----------
    copula : str   — "gaussian", "student", "clayton", "gumbel", "frank"
    n      : int   — Nombre d'observations
    param  : float — Paramètre principal (rho ou alpha)
    nu     : float — Degrés de liberté (Student uniquement)
    seed   : int   — Reproductibilité

    Retourne
    --------
    u, v : np.array — Pseudo-observations dans (0,1)
    """
    dispatch = {
        "gaussian": lambda: _simulate_gaussian_copula(n, param, seed),
        "student":  lambda: _simulate_student_copula(n, param, nu, seed),
        "clayton":  lambda: _simulate_clayton_copula(n, param, seed),
        "gumbel":   lambda: _simulate_gumbel_copula(n, param, seed),
        "frank":    lambda: _simulate_frank_copula(n, param, seed),
    }
    if copula not in dispatch:
        raise ValueError(f"Copule '{copula}' inconnue. Choisir : {list(dispatch)}")
    return dispatch[copula]()


def compute_tail_dependence_empirical(u: np.ndarray,
                                       v: np.ndarray,
                                       q: float = 0.05) -> dict:
    """
    Calcule empiriquement les coefficients de queue.

    lambda_L = P(V <= q | U <= q)
    lambda_U = P(V > 1-q | U > 1-q)
    """
    n    = len(u)
    mask_L = u <= q
    mask_U = u >= 1 - q

    lambda_L = np.sum((v <= q) & mask_L) / (np.sum(mask_L) + 1e-9)
    lambda_U = np.sum((v >= 1-q) & mask_U) / (np.sum(mask_U) + 1e-9)
    rho_s    = stats.spearmanr(u, v).correlation
    tau_k    = stats.kendalltau(u, v).correlation

    return {
        'lambda_L': lambda_L,
        'lambda_U': lambda_U,
        'spearman_rho': rho_s,
        'kendall_tau': tau_k
    }


# ──────────────────────────────────────────────────────────────
# EXERCICE 1 — Nuage de rangs et transformation
# ──────────────────────────────────────────────────────────────

def tp_cop1_1_nuage_rangs(
        copula: str = "clayton",
        n: int = 500,
        param: float = 2.0,
        marginal: str = "t",
        save_fig: bool = False,
        figname: str = "cop1_1_nuage_rangs.png"
) -> None:
    """
    Visualise la transformation des rendements bruts vers
    les pseudo-observations (rangs) et le nuage de copule.

    Étapes illustrées :
        1. Distribution brute des rendements (histogrammes)
        2. Nuage de points brut (rendements)
        3. Nuage après transformation en rangs (copule)
    """
    u, v, r1, r2 = generate_bivariate_returns(
        n=n, copula_type=copula, param=param,
        marginal=marginal, seed=42
    )

    fig = plt.figure(figsize=(16, 6))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    colors = {'clayton': '#c00000', 'gumbel': '#538135',
               'gaussian': '#1f4e79', 'student': '#7030a0', 'frank': '#c55a11'}
    clr = colors.get(copula, '#1f4e79')

    # ── Panneau 1 : Histogrammes marginaux ──
    ax1 = fig.add_subplot(gs[0])
    ax1.hist(r1, bins=40, color='#1f4e79', alpha=0.6, density=True, label='r_A')
    ax1.hist(r2, bins=40, color='#c00000', alpha=0.5, density=True, label='r_B')
    x_grid = np.linspace(min(r1.min(), r2.min()), max(r1.max(), r2.max()), 100)
    if marginal == 't':
        ax1.plot(x_grid, stats.t.pdf(x_grid, df=5) * 0.010, 'k--',
                  label=f'Student t(5)')
    ax1.set_title("Étape 1 : Distributions marginales brutes\n"
                   "(chaque actif a sa propre distribution)", fontweight='bold')
    ax1.set_xlabel("Rendement")
    ax1.set_ylabel("Densité")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.2)

    # ── Panneau 2 : Nuage brut ──
    ax2 = fig.add_subplot(gs[1])
    ax2.scatter(r1, r2, alpha=0.35, s=8, color=clr)
    ax2.set_title("Étape 2 : Nuage de points brut\n"
                   "(difficile à interpréter — différentes unités)", fontweight='bold')
    ax2.set_xlabel(f"r_A")
    ax2.set_ylabel(f"r_B")
    ax2.grid(True, alpha=0.2)

    # Corrélation de Pearson
    rho_p = np.corrcoef(r1, r2)[0, 1]
    ax2.text(0.05, 0.95, f"Pearson ρ = {rho_p:.3f}",
              transform=ax2.transAxes, fontsize=9,
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
              va='top')

    # ── Panneau 3 : Nuage de rangs (copule) ──
    ax3 = fig.add_subplot(gs[2])
    ax3.scatter(u, v, alpha=0.35, s=8, color=clr)
    ax3.set_xlim(-0.02, 1.02)
    ax3.set_ylim(-0.02, 1.02)

    # Zones de queue
    q = 0.05
    rect_L = plt.Rectangle((0, 0), q, q, fill=True,
                             color='red', alpha=0.25)
    rect_U = plt.Rectangle((1-q, 1-q), q, q, fill=True,
                             color='green', alpha=0.25)
    ax3.add_patch(rect_L)
    ax3.add_patch(rect_U)

    td = compute_tail_dependence_empirical(u, v, q=q)
    ax3.text(0.02, 0.14,
              f"λ_L = {td['lambda_L']:.3f}\n(q={q})",
              transform=ax3.transAxes, fontsize=8, color='red',
              bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.7))
    ax3.text(0.65, 0.82,
              f"λ_U = {td['lambda_U']:.3f}\n(q={q})",
              transform=ax3.transAxes, fontsize=8, color='green',
              bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.7))

    ax3.set_title(f"Étape 3 : Nuage de rangs (Copule {copula.capitalize()})\n"
                   f"Tau Kendall = {td['kendall_tau']:.3f}  "
                   f"| ρ Spearman = {td['spearman_rho']:.3f}",
                   fontweight='bold')
    ax3.set_xlabel("u = Rang(r_A) ∈ [0,1]")
    ax3.set_ylabel("v = Rang(r_B) ∈ [0,1]")
    ax3.grid(True, alpha=0.2)

    fig.suptitle(
        f"Transformation des Rendements vers l'Espace de Copule\n"
        f"Copule simulée : {copula.capitalize()}  |  α/ρ = {param}  "
        f"|  Marginales : {marginal}  |  N = {n}",
        fontsize=12, fontweight='bold'
    )

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*55)
    print(f"RÉSULTATS — Copule {copula.capitalize()} (param={param})")
    print("="*55)
    print(f"  Corrélation de Pearson : {rho_p:.3f}")
    print(f"  Tau de Kendall         : {td['kendall_tau']:.3f}")
    print(f"  Rho de Spearman        : {td['spearman_rho']:.3f}")
    print(f"  Lambda_L (dép. basse)  : {td['lambda_L']:.3f}")
    print(f"  Lambda_U (dép. haute)  : {td['lambda_U']:.3f}")


# ──────────────────────────────────────────────────────────────
# EXERCICE 2 — Comparer les 4 familles de copules
# ──────────────────────────────────────────────────────────────

def tp_cop1_2_simuler_copules(
        n: int = 800,
        param: float = 2.0,
        save_fig: bool = False,
        figname: str = "cop1_2_familles.png"
) -> dict:
    """
    Simule et compare les 4 familles de copules côte à côte.
    Permet une identification visuelle directe des caractéristiques.

    Retourne les statistiques de queue pour chaque famille.
    """
    copulas = [
        ("gaussian", 0.65, "Gaussienne\n(ρ=0.65)  λ_L=λ_U=0"),
        ("student",  0.65, "Student-t\n(ρ=0.65, ν=4)  λ_L=λ_U>0"),
        ("clayton",  2.0,  "Clayton\n(α=2)  λ_L>0, λ_U=0"),
        ("gumbel",   2.0,  "Gumbel\n(α=2)  λ_L=0, λ_U>0"),
    ]
    colors = ['#1f4e79', '#7030a0', '#c00000', '#538135']

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    fig.suptitle(
        f"Les 4 Familles de Copules — N={n} simulations par famille\n"
        "Observez la répartition dans les coins : signature de la copule",
        fontsize=13, fontweight='bold'
    )

    results = {}
    for ax, (cop, p, title), clr in zip(axes, copulas, colors):
        # Simuler
        u, v = simulate_copula(cop, n=n, param=p, seed=42)
        td = compute_tail_dependence_empirical(u, v, q=0.05)
        results[cop] = td

        # Nuage principal
        ax.scatter(u, v, alpha=0.25, s=5, color=clr)

        # Zones de queue
        q = 0.05
        ax.add_patch(plt.Rectangle((0, 0), q, q, fill=True,
                                    color='red', alpha=0.35))
        ax.add_patch(plt.Rectangle((1-q, 1-q), q, q, fill=True,
                                    color='green', alpha=0.35))

        # KDE de densité (niveaux)
        try:
            from scipy.stats import gaussian_kde
            xy  = np.vstack([u, v])
            kde = gaussian_kde(xy, bw_method=0.08)
            ug  = np.linspace(0.01, 0.99, 40)
            vg  = np.linspace(0.01, 0.99, 40)
            UG, VG = np.meshgrid(ug, vg)
            Z = kde(np.vstack([UG.ravel(), VG.ravel()])).reshape(UG.shape)
            ax.contour(UG, VG, Z, levels=5, colors='white', alpha=0.5,
                        linewidths=0.7)
        except Exception:
            pass

        # Annotations
        ax.text(0.02, 0.15,
                 f"λ_L = {td['lambda_L']:.3f}",
                 transform=ax.transAxes, fontsize=9, color='darkred',
                 fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8))
        ax.text(0.65, 0.82,
                 f"λ_U = {td['lambda_U']:.3f}",
                 transform=ax.transAxes, fontsize=9, color='darkgreen',
                 fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.8))
        ax.text(0.5, 0.02,
                 f"τ_K = {td['kendall_tau']:.3f}",
                 transform=ax.transAxes, fontsize=8, ha='center',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

        ax.set_title(title, fontsize=10, fontweight='bold', color=clr)
        ax.set_xlabel("u")
        ax.set_ylabel("v")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(True, alpha=0.15)

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*60)
    print("TABLEAU COMPARATIF DES FAMILLES DE COPULES")
    print("="*60)
    print(f"  {'Copule':12s}  {'λ_L':>8s}  {'λ_U':>8s}  "
           f"{'τ_Kendall':>12s}  {'ρ_Spearman':>12s}")
    print("-"*60)
    for cop, td in results.items():
        print(f"  {cop:12s}  {td['lambda_L']:>8.3f}  {td['lambda_U']:>8.3f}  "
               f"{td['kendall_tau']:>12.3f}  {td['spearman_rho']:>12.3f}")

    return results


# ──────────────────────────────────────────────────────────────
# EXERCICE 3 — Dépendance de queue : impact du paramètre α
# ──────────────────────────────────────────────────────────────

def tp_cop1_3_impact_parametre(
        copula: str = "clayton",
        params: list = None,
        n: int = 600,
        save_fig: bool = False,
        figname: str = "cop1_3_parametre.png"
) -> None:
    """
    Visualise l'impact du paramètre de la copule sur la forme du nuage
    et sur le coefficient de dépendance de queue.

    Permet de comprendre intuitivement le calibrage de la copule.
    """
    if params is None:
        if copula == "clayton":
            params = [0.3, 1.0, 2.0, 5.0]
        elif copula == "gumbel":
            params = [1.1, 1.5, 2.0, 4.0]
        elif copula == "gaussian":
            params = [0.0, 0.3, 0.65, 0.9]
        elif copula == "student":
            params = [0.3, 0.5, 0.7, 0.9]
        else:
            params = [0.5, 1.0, 2.0, 4.0]

    colors_seq = ['#d9e8f5', '#6baed6', '#2171b5', '#08306b']

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    fig.suptitle(
        f"Impact du Paramètre sur la Copule {copula.capitalize()}\n"
        "Plus le paramètre est grand, plus la dépendance est forte",
        fontsize=13, fontweight='bold'
    )

    q = 0.05
    lambda_Ls = []
    lambda_Us = []

    for ax, p, clr in zip(axes, params, colors_seq):
        u, v = simulate_copula(copula, n=n, param=p, seed=42)
        td   = compute_tail_dependence_empirical(u, v, q=q)
        lambda_Ls.append(td['lambda_L'])
        lambda_Us.append(td['lambda_U'])

        ax.scatter(u, v, alpha=0.3, s=6, color=clr)
        ax.add_patch(plt.Rectangle((0, 0), q, q,
                                    fill=True, color='red', alpha=0.35))
        ax.add_patch(plt.Rectangle((1-q, 1-q), q, q,
                                    fill=True, color='green', alpha=0.35))

        par_name = "ρ" if copula in ("gaussian", "student") else "α"
        ax.set_title(
            f"{par_name} = {p}  |  λ_L={td['lambda_L']:.3f}  "
            f"λ_U={td['lambda_U']:.3f}  τ_K={td['kendall_tau']:.3f}",
            fontsize=9
        )
        ax.set_xlabel("u")
        ax.set_ylabel("v")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(True, alpha=0.15)

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    # Courbe Lambda_L vs param
    fig2, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(params, lambda_Ls, 'o-', color='#c00000', lw=2,
             markersize=10, label='λ_L (dép. queue basse)')
    ax.plot(params, lambda_Us, 's--', color='#538135', lw=2,
             markersize=10, label='λ_U (dép. queue haute)')
    ax.set_xlabel("Valeur du paramètre")
    ax.set_ylabel("Coefficient de dépendance de queue")
    ax.set_title(f"λ_L et λ_U en fonction du paramètre — {copula.capitalize()}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────

def run_tp2_niveau1(save_all: bool = False) -> None:
    """Lance tous les exercices TP2 Niveau 1 (Basic — synthétique)."""
    print("\n" + "="*65)
    print("  TP2 COPULES — NIVEAU 1 : BASIC (Données Synthétiques)")
    print("="*65)

    print("\n>>> EXERCICE 1 : Nuage de rangs — Copule de Clayton")
    tp_cop1_1_nuage_rangs(
        copula="clayton", n=600, param=2.5,
        marginal="t", save_fig=save_all,
        figname="cop1_1_nuage_clayton.png"
    )

    print("\n>>> EXERCICE 2 : Comparaison des 4 familles")
    tp_cop1_2_simuler_copules(
        n=800, param=2.0,
        save_fig=save_all, figname="cop1_2_familles.png"
    )

    print("\n>>> EXERCICE 3 : Impact du paramètre α (Clayton)")
    tp_cop1_3_impact_parametre(
        copula="clayton", params=[0.3, 1.0, 2.5, 5.0],
        n=600, save_fig=save_all,
        figname="cop1_3_param_clayton.png"
    )

    print("\n  [Bonus] Impact paramètre ρ (Gaussienne)")
    tp_cop1_3_impact_parametre(
        copula="gaussian", params=[0.0, 0.3, 0.65, 0.9],
        n=600, save_fig=save_all,
        figname="cop1_3_param_gaussian.png"
    )

    print("\n" + "="*65)
    print("  TP2 NIVEAU 1 TERMINÉ — Passez au Niveau 2 (estimation réelle)")
    print("="*65)


if __name__ == "__main__":
    run_tp2_niveau1(save_all=False)
