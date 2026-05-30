"""
TP1_ondelettes/tp1_niveau2_finance.py
=======================================
NIVEAU 2 — INTERMÉDIAIRE : Ondelettes sur données financières réelles.

Objectifs pédagogiques :
    1. Décomposer MODWT des rendements réels (S&P 500, Gold, Oil)
    2. Analyser la variance par niveau (Quels horizons dominent ?)
    3. Calculer le hedge ratio multi-échelle (Wavelet Optimal Hedge)
    4. Détecter les régimes de crise (2008, 2020) par niveau

Données : Yahoo Finance (yfinance) — GRATUIT
Fonctions :
    tp2_1_modwt_rendements()     — Décomposition MODWT sur données réelles
    tp2_2_variance_par_niveau()  — Analyse de variance multi-résolution
    tp2_3_hedge_ratio_echelle()  — Hedge ratio par niveau de décomposition
    tp2_4_detection_crise()      — Énergie ondelette et régimes de marché
    run_tp1_niveau2()            — Lance tous les exercices niveau 2
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pywt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_tp_dataset, describe_returns


# ──────────────────────────────────────────────────────────────
# UTILITAIRE INTERNE : Approximation MODWT
# ──────────────────────────────────────────────────────────────

def _modwt_approx(series: np.ndarray,
                   wavelet: str = 'db4',
                   level: int = 5) -> dict:
    """
    Applique la DWT standard de pywt et retourne les composantes
    à la même longueur que l'original (approximation du MODWT).
    Utilise la reconstruction partielle par niveau.

    PyWavelets ne supporte pas directement le MODWT, mais cette
    approche donne des résultats équivalents pour l'analyse financière.
    """
    n = len(series)
    coeffs = pywt.wavedec(series, wavelet=wavelet, level=level,
                           mode='periodization')

    components = {}
    c_zero = [np.zeros_like(c) for c in coeffs]

    # Approximation A_J
    ca = c_zero.copy()
    ca[0] = coeffs[0]
    components[f'A{level}'] = pywt.waverec(ca, wavelet,
                                             mode='periodization')[:n]

    # Détails D1 à D_J
    for j in range(1, level + 1):
        cd = c_zero.copy()
        cd[j] = coeffs[j]
        components[f'D{level-j+1}'] = pywt.waverec(
            cd, wavelet, mode='periodization')[:n]

    return components


def _get_horizon_label(j: int, freq: str = 'daily') -> str:
    """Retourne l'horizon financier correspondant au niveau j."""
    if freq == 'daily':
        horizons = {
            1: "D1: 2-4 jours (HFT/bruit)",
            2: "D2: 4-8 jours (momentum court)",
            3: "D3: 8-16 jours (rééquilibrage)",
            4: "D4: 16-32 jours (cycle mensuel)",
            5: "D5: 32-64 jours (trimestriel)",
            6: "D6: 64-128 jours (semestriel)",
        }
    return horizons.get(j, f"D{j}: ~{2**j}-{2**(j+1)} jours")


# ──────────────────────────────────────────────────────────────
# EXERCICE 1 — Décomposition MODWT sur données financières réelles
# ──────────────────────────────────────────────────────────────

def tp2_1_modwt_rendements(
        dataset: str = "sp500_gold",
        start: str = "2008-01-01",
        end: str = "2023-12-31",
        actif: str = None,
        wavelet: str = 'db4',
        level: int = 5,
        save_fig: bool = False,
        figname: str = "tp2_1_modwt_reel.png"
) -> dict:
    """
    Décompose les log-rendements réels d'un actif financier
    en J niveaux DWT et visualise chaque horizon de temps.

    Paramètres
    ----------
    dataset : str — Dataset prédéfini (cf. data_loader.get_tp_dataset)
    start   : str — Date de début
    end     : str — Date de fin
    actif   : str — Colonne à analyser (None = première colonne)
    wavelet : str — Famille d'ondelette
    level   : int — Nombre de niveaux

    Retourne
    --------
    dict avec composantes MODWT et statistiques
    """
    print(f"\n[Téléchargement] Dataset : {dataset} ({start} → {end})")
    df = get_tp_dataset(dataset, start=start, end=end)

    if actif is None:
        actif = df.columns[0]
    series = df[actif].dropna().values
    dates  = df[actif].dropna().index
    n      = len(series)

    print(f"  Actif analysé : {actif}  |  N = {n} observations")

    # Décomposition
    components = _modwt_approx(series, wavelet=wavelet, level=level)

    # Statistiques descriptives des rendements bruts
    st = stats.describe(series)
    print(f"\n  Statistiques {actif} :")
    print(f"    Rendement annualisé : {np.mean(series)*252:.2%}")
    print(f"    Volatilité ann.     : {np.std(series)*np.sqrt(252):.2%}")
    print(f"    Skewness            : {st.skewness:.3f}")
    print(f"    Kurtosis excès      : {st.kurtosis:.3f}")

    # ── Visualisation ──
    order = [f'D{j}' for j in range(1, level+1)] + [f'A{level}']
    n_plots = len(order) + 1

    fig, axes = plt.subplots(n_plots, 1, figsize=(16, 2.4*n_plots),
                              sharex=True)
    fig.suptitle(
        f"Décomposition MODWT — {actif}  |  {wavelet}  |  J={level}\n"
        f"Période : {start} → {end}  |  N={n} observations",
        fontsize=12, fontweight='bold'
    )

    colors = ['#1f4e79', '#c00000', '#c55a11', '#ffd966',
              '#538135', '#7030a0', '#2e75b6']

    # Rendements originaux
    axes[0].plot(dates, series, color=colors[0], lw=0.7, alpha=0.9)
    axes[0].fill_between(dates, series, 0, alpha=0.2, color=colors[0])
    axes[0].axhline(0, color='black', lw=0.5, linestyle=':')
    axes[0].set_title(f"Rendements bruts : {actif}", fontweight='bold',
                       color=colors[0])
    axes[0].set_ylabel("log-ret")
    axes[0].grid(True, alpha=0.25)

    for i, key in enumerate(order):
        comp = components.get(key, np.zeros(n))
        ax   = axes[i + 1]
        clr  = colors[(i + 1) % len(colors)]

        ax.plot(dates[:len(comp)], comp[:len(dates)], color=clr, lw=0.7)
        ax.fill_between(dates[:len(comp)], comp[:len(dates)], 0,
                         alpha=0.2, color=clr)
        ax.axhline(0, color='black', lw=0.4, linestyle=':')

        if key.startswith('D'):
            j    = int(key[1:])
            lbl  = _get_horizon_label(j)
            vexp = np.var(comp) / np.var(series) * 100
            ax.set_title(f"{lbl}  —  Var. expliquée : {vexp:.1f}%",
                          fontsize=9, color=clr)
        else:
            ax.set_title(f"A{level} — Tendance de fond (fondamentaux)",
                          fontsize=9, color=clr)

        ax.set_ylabel("Amplit.")
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()

    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    return {'actif': actif, 'components': components,
            'series': series, 'dates': dates}


# ──────────────────────────────────────────────────────────────
# EXERCICE 2 — Analyse de variance par niveau
# ──────────────────────────────────────────────────────────────

def tp2_2_variance_par_niveau(
        dataset: str = "multi_assets",
        start: str = "2005-01-01",
        end: str = "2023-12-31",
        wavelet: str = 'db4',
        level: int = 5,
        save_fig: bool = False,
        figname: str = "tp2_2_variance_niveaux.png"
) -> pd.DataFrame:
    """
    Calcule et visualise la décomposition de variance par niveau
    pour plusieurs actifs financiers.

    Question pédagogique :
        "Quelle proportion de la volatilité d'un actif est due
         aux oscillations court-terme vs long-terme ?"

    Retourne
    --------
    pd.DataFrame — Variance (%) par actif et par niveau
    """
    print(f"\n[Téléchargement] Dataset : {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)

    results = {}
    level_labels = {
        f'D{j}': _get_horizon_label(j).split(':')[1].strip()
        for j in range(1, level + 1)
    }
    level_labels[f'A{level}'] = 'Fondamental (>64j)'

    for col in df.columns:
        series = df[col].dropna().values
        comp   = _modwt_approx(series, wavelet=wavelet, level=level)
        total_var = np.var(series)

        results[col] = {
            key: np.var(c) / total_var * 100
            for key, c in comp.items()
        }

    var_df = pd.DataFrame(results).T
    order  = [f'D{j}' for j in range(1, level+1)] + [f'A{level}']
    var_df = var_df[order]

    print("\n  Décomposition de variance (%) :")
    print(var_df.round(1).to_string())

    # ── Graphique en barres empilées ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Barres empilées
    colors_stack = ['#c00000', '#c55a11', '#ffd966', '#538135',
                     '#2e75b6', '#7030a0', '#1f4e79']

    bottom = np.zeros(len(df.columns))
    actifs_labels = [c.replace('r_', '') for c in df.columns]

    for j_idx, col_key in enumerate(order):
        vals = var_df[col_key].values
        clr  = colors_stack[j_idx % len(colors_stack)]
        lbl  = level_labels.get(col_key, col_key)
        axes[0].bar(actifs_labels, vals, bottom=bottom,
                     color=clr, label=lbl, alpha=0.85)
        bottom += vals

    axes[0].set_title("Décomposition de Variance par Horizon\n"
                       "(lecture : chaque couleur = 1 niveau d'ondelette)",
                       fontweight='bold')
    axes[0].set_ylabel("Variance expliquée (%)")
    axes[0].set_xlabel("Actif")
    axes[0].legend(loc='lower right', fontsize=7)
    axes[0].set_ylim(0, 110)
    axes[0].grid(True, alpha=0.2, axis='y')

    # Heatmap
    import matplotlib.colors as mcolors
    im = axes[1].imshow(var_df.values.T, aspect='auto',
                         cmap='YlOrRd', vmin=0, vmax=40)
    axes[1].set_xticks(range(len(actifs_labels)))
    axes[1].set_xticklabels(actifs_labels, rotation=30, ha='right', fontsize=8)
    axes[1].set_yticks(range(len(order)))
    axes[1].set_yticklabels([level_labels.get(k, k) for k in order], fontsize=8)
    axes[1].set_title("Heatmap — Variance (%) par actif et niveau",
                       fontweight='bold')
    plt.colorbar(im, ax=axes[1], label="Variance (%)")

    for i in range(var_df.shape[0]):
        for j in range(var_df.shape[1]):
            val = var_df.iloc[i, j]
            axes[1].text(i, j, f"{val:.0f}", ha='center',
                          va='center', fontsize=7,
                          color='white' if val > 25 else 'black')

    fig.suptitle(f"Analyse de Variance Multi-Niveaux — {wavelet} J={level}\n"
                  f"Période : {start} → {end}",
                  fontsize=12, fontweight='bold')
    plt.tight_layout()

    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    return var_df


# ──────────────────────────────────────────────────────────────
# EXERCICE 3 — Hedge Ratio Multi-Échelle
# ──────────────────────────────────────────────────────────────

def tp2_3_hedge_ratio_echelle(
        dataset: str = "sp500_gold",
        start: str = "2008-01-01",
        end: str = "2023-12-31",
        wavelet: str = 'db4',
        level: int = 5,
        save_fig: bool = False,
        figname: str = "tp2_3_hedge_ratio.png"
) -> pd.DataFrame:
    """
    Calcule le hedge ratio optimal à chaque niveau d'ondelette.
    Réplique la méthodologie de Gençay et al. (2005) :

        h_j = Cov(D_j^A, D_j^B) / Var(D_j^B)

    Paramètres
    ----------
    dataset : str — "sp500_gold" pour répliquer le cas classique

    Interprétation :
        h < 0 : actif de couverture (Gold contre S&P)
        h ≈ 0 : pas de couverture nécessaire à cet horizon
        h > 1 : sur-couverture

    Retourne
    --------
    pd.DataFrame — Hedge ratios par niveau et valeur globale
    """
    print(f"\n[Téléchargement] Dataset : {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)
    df = df.dropna()

    col_a, col_b = df.columns[0], df.columns[1]
    r_a = df[col_a].values
    r_b = df[col_b].values

    # Hedge ratio global (classique)
    h_global = np.cov(r_a, r_b)[0, 1] / np.var(r_b)

    # Hedge ratios par niveau
    comp_a = _modwt_approx(r_a, wavelet=wavelet, level=level)
    comp_b = _modwt_approx(r_b, wavelet=wavelet, level=level)

    keys    = [f'D{j}' for j in range(1, level+1)] + [f'A{level}']
    hedges  = {}
    correls = {}

    for key in keys:
        da = comp_a[key]
        db = comp_b[key]
        n  = min(len(da), len(db))
        cov_matrix = np.cov(da[:n], db[:n])
        hedges[key]  = cov_matrix[0, 1] / (cov_matrix[1, 1] + 1e-12)
        correls[key] = cov_matrix[0, 1] / (
            np.sqrt(cov_matrix[0, 0] * cov_matrix[1, 1]) + 1e-12
        )

    results = pd.DataFrame({
        'Hedge Ratio': hedges,
        'Corrélation': correls
    })

    # ── Visualisation ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        f"Hedge Ratio Multi-Échelle — {col_a.replace('r_','')} / {col_b.replace('r_','')}\n"
        f"Ondelette : {wavelet}  |  Période : {start} → {end}",
        fontsize=12, fontweight='bold'
    )

    x_pos   = range(len(keys))
    x_label = [k + f"\n({_get_horizon_label(int(k[1:])).split('(')[1][:-1] if k.startswith('D') else 'macro'})"
               for k in keys]

    # Hedge ratio
    bars = axes[0].bar(x_pos, results['Hedge Ratio'].values, width=0.6,
                        color=['#c00000' if v < 0 else '#1f4e79'
                                for v in results['Hedge Ratio'].values],
                        alpha=0.8)
    axes[0].axhline(h_global, color='black', lw=2, linestyle='--',
                     label=f"Hedge global = {h_global:.3f}")
    axes[0].axhline(0, color='gray', lw=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(keys, rotation=30)
    axes[0].set_title("Hedge Ratio par Niveau d'Ondelette\n"
                       "(Rouge = couverture négative = actif refuge)",
                       fontweight='bold')
    axes[0].set_ylabel("Hedge Ratio h_j")
    axes[0].legend()
    axes[0].grid(True, alpha=0.2, axis='y')

    for bar, val in zip(bars, results['Hedge Ratio'].values):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                      bar.get_height() + 0.005 * np.sign(val),
                      f"{val:.3f}", ha='center', va='bottom', fontsize=8)

    # Corrélation
    axes[1].bar(x_pos, results['Corrélation'].values, width=0.6,
                 color='#538135', alpha=0.75)
    axes[1].axhline(np.corrcoef(r_a, r_b)[0, 1], color='black',
                     lw=2, linestyle='--',
                     label=f"Corrélation globale = {np.corrcoef(r_a,r_b)[0,1]:.3f}")
    axes[1].axhline(0, color='gray', lw=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(keys, rotation=30)
    axes[1].set_title("Corrélation par Niveau\n"
                       "(La corrélation varie selon l'horizon !)",
                       fontweight='bold')
    axes[1].set_ylabel("Corrélation ρ_j")
    axes[1].legend()
    axes[1].grid(True, alpha=0.2, axis='y')

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*55)
    print(f"RÉSULTATS — Hedge Ratio par Niveau ({col_a} vs {col_b})")
    print("="*55)
    print(f"  {'Niveau':10s}  {'h_j':>8s}  {'ρ_j':>8s}  Interprétation")
    print("-"*55)
    for key in keys:
        h = results.loc[key, 'Hedge Ratio']
        rho = results.loc[key, 'Corrélation']
        interp = "Couverture efficace" if h < -0.05 else (
                  "Pas de hedge" if abs(h) < 0.05 else "Exposé")
        print(f"  {key:10s}  {h:>8.3f}  {rho:>8.3f}  {interp}")
    print(f"\n  Hedge ratio GLOBAL : {h_global:.3f}")

    return results


# ──────────────────────────────────────────────────────────────
# EXERCICE 4 — Détection de régimes de crise par énergie ondelette
# ──────────────────────────────────────────────────────────────

def tp2_4_detection_crise(
        dataset: str = "sp500_gold",
        start: str = "2006-01-01",
        end: str = "2023-12-31",
        actif: str = None,
        wavelet: str = 'db4',
        level: int = 4,
        window: int = 60,
        save_fig: bool = False,
        figname: str = "tp2_4_crise.png"
) -> None:
    """
    Calcule l'énergie locale (variance glissante) de chaque niveau
    d'ondelette pour détecter les régimes de crise.

    Principe : En période de crise, l'énergie des niveaux D2/D3
    (quelques semaines) explose. L'énergie de A4 (tendance longue)
    change plus lentement.

    Retourne la date de début de chaque pic d'énergie détecté.
    """
    print(f"\n[Téléchargement] Dataset : {dataset}")
    df = get_tp_dataset(dataset, start=start, end=end)

    if actif is None:
        actif = df.columns[0]
    series = df[actif].dropna().values
    dates  = df[actif].dropna().index
    n      = len(series)

    comp = _modwt_approx(series, wavelet=wavelet, level=level)

    # Énergie glissante (variance sur fenêtre de `window` jours)
    def rolling_energy(x, w):
        return pd.Series(x).rolling(w, min_periods=w//2).var().values

    keys = [f'D{j}' for j in range(1, level+1)]
    energies = {k: rolling_energy(comp[k], window) for k in keys}

    # ── Visualisation ──
    fig, axes = plt.subplots(len(keys) + 2, 1,
                              figsize=(16, 3*(len(keys)+2)), sharex=True)
    fig.suptitle(
        f"Détection des Crises par Énergie Ondelette — {actif}\n"
        f"Fenêtre glissante : {window} jours  |  {start} → {end}",
        fontsize=12, fontweight='bold'
    )

    colors_e = ['#c00000', '#c55a11', '#538135', '#2e75b6', '#7030a0']

    # Prix cumulé
    prices_cum = (1 + df[actif].dropna()).cumprod()
    axes[0].plot(dates, prices_cum.values, color='#1f4e79', lw=1.0)
    axes[0].set_title("Performance cumulée (base 1)", fontweight='bold')
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)

    # Rendements bruts
    axes[1].plot(dates, series, color='gray', lw=0.6, alpha=0.7)
    axes[1].fill_between(dates, series, 0, alpha=0.2, color='gray')
    axes[1].axhline(0, color='black', lw=0.4)
    axes[1].set_title("Log-rendements bruts", color='gray')
    axes[1].grid(True, alpha=0.2)

    # Énergie par niveau
    crises_detected = {}
    for i, key in enumerate(keys):
        ax  = axes[i + 2]
        e   = energies[key]
        clr = colors_e[i % len(colors_e)]

        ax.fill_between(dates[:len(e)], e, 0, alpha=0.4, color=clr)
        ax.plot(dates[:len(e)], e, color=clr, lw=0.8)

        # Seuil = 2x la médiane (régime de crise)
        threshold = 2 * np.nanmedian(e)
        ax.axhline(threshold, color='black', lw=1.5, linestyle='--',
                    label=f"Seuil crise = 2×médiane ({threshold:.6f})")

        j = int(key[1:])
        ax.set_title(_get_horizon_label(j), fontsize=9, color=clr)
        ax.set_ylabel("Énergie\n(variance loc.)")
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.2)

        # Périodes de crise détectées
        crisis_mask = e > threshold
        crisis_dates = dates[:len(e)][crisis_mask]
        if len(crisis_dates) > 0:
            crises_detected[key] = crisis_dates

    axes[-1].set_xlabel("Date")
    plt.tight_layout()

    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*55)
    print("CRISES DÉTECTÉES (énergie > 2×médiane)")
    print("="*55)
    for key, crisis_d in crises_detected.items():
        j = int(key[1:])
        pct = len(crisis_d) / n * 100
        print(f"  {key} ({_get_horizon_label(j)}) : "
              f"{len(crisis_d)} jours en crise ({pct:.1f}%)")


# ──────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────

def run_tp1_niveau2(save_all: bool = False) -> None:
    """Lance tous les exercices TP1 Niveau 2 (données réelles)."""
    print("\n" + "="*65)
    print("  TP1 ONDELETTES — NIVEAU 2 : DONNÉES RÉELLES (yfinance)")
    print("="*65)

    print("\n>>> EXERCICE 1 : Décomposition MODWT S&P 500 (2008-2023)")
    tp2_1_modwt_rendements(
        dataset="sp500_gold", start="2008-01-01", end="2023-12-31",
        actif="r_SP500", wavelet='db4', level=5,
        save_fig=save_all, figname="tp2_1_modwt_sp500.png"
    )

    print("\n>>> EXERCICE 2 : Variance par niveau — 5 actifs")
    tp2_2_variance_par_niveau(
        dataset="multi_assets", start="2010-01-01", end="2023-12-31",
        wavelet='db4', level=5,
        save_fig=save_all, figname="tp2_2_variance.png"
    )

    print("\n>>> EXERCICE 3 : Hedge Ratio Multi-Échelle S&P 500 / Gold")
    tp2_3_hedge_ratio_echelle(
        dataset="sp500_gold", start="2008-01-01", end="2023-12-31",
        wavelet='db4', level=5,
        save_fig=save_all, figname="tp2_3_hedge.png"
    )

    print("\n>>> EXERCICE 4 : Détection Crises 2008 et 2020")
    tp2_4_detection_crise(
        dataset="sp500_gold", start="2006-01-01", end="2023-12-31",
        actif="r_SP500", wavelet='db4', level=4, window=60,
        save_fig=save_all, figname="tp2_4_crises.png"
    )

    print("\n" + "="*65)
    print("  TP1 NIVEAU 2 TERMINÉ — Passez au Niveau 3 (WTC avancé)")
    print("="*65)


if __name__ == "__main__":
    run_tp1_niveau2(save_all=False)
