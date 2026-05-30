"""
TP1_ondelettes/tp1_niveau3_wtc.py
===================================
NIVEAU 3 — AVANCÉ : Wavelet Coherence (WTC) et Partial Wavelet Coherence (PWC)

Objectifs pédagogiques :
    1. Mesurer la co-mouvement entre deux séries temporelles dans l'espace temps-fréquence.
    2. Interpréter le cône d'influence (COI) et les flèches de phase (Lead/Lag).
    3. Calculer la cohérence partielle par ondelettes (PWC) pour isoler la relation pure
       entre Y et X1 en contrôlant l'effet de X2.

Dépendance :
    Ce module nécessite le package `pycwt`.
    Installation : pip install pycwt
"""

import numpy as np
import matplotlib.pyplot as plt
import sys

try:
    import pycwt as wavelet
    from pycwt.helpers import find
    HAS_PYCWT = True
except ImportError:
    HAS_PYCWT = False

# ──────────────────────────────────────────────────────────────
# OUTILS
# ──────────────────────────────────────────────────────────────

def generate_coupled_signals(n=512):
    """Génère deux signaux couplés avec un déphasage pour le test."""
    t = np.linspace(0, 10, n)
    # Signal 1 : base
    y1 = np.sin(2 * np.pi * 1.5 * t) + np.sin(2 * np.pi * 3.0 * t) + np.random.normal(0, 0.5, n)
    # Signal 2 : suit y1 mais avec un déphasage (lead/lag) et bruit
    y2 = np.sin(2 * np.pi * 1.5 * t - np.pi/4) + np.cos(2 * np.pi * 3.0 * t) + np.random.normal(0, 0.5, n)
    return t, y1, y2

def generate_partial_signals(n=512):
    """Génère Y, X1, X2 où X2 influence Y et X1, créant une corrélation fallacieuse entre Y et X1."""
    t = np.linspace(0, 10, n)
    x2 = np.sin(2 * np.pi * 2.0 * t) + np.random.normal(0, 0.2, n)
    
    # X1 est influencé par X2
    x1 = 0.8 * x2 + np.random.normal(0, 0.5, n)
    
    # Y est influencé par X2, mais pas par X1
    y = -0.6 * x2 + np.random.normal(0, 0.5, n)
    
    return t, y, x1, x2

# ──────────────────────────────────────────────────────────────
# EXERCICE 1 — Bivariate Wavelet Coherence (Basic)
# ──────────────────────────────────────────────────────────────

def tp1_1_bivariate_wtc_basic(save_fig=False, figname="tp1_n3_ex1_wtc_basic.png"):
    """
    Calcule la Wavelet Coherence basique sans flèches de phase ni COI pour comprendre 
    la heatmap de corrélation temps-fréquence.
    """
    print("\n[EXERCICE 1] Wavelet Coherence Bivariée (Basic)")
    if not HAS_PYCWT:
        print("[!] Le package 'pycwt' est requis. Exécutez : pip install pycwt")
        return
        
    t, y1, y2 = generate_coupled_signals()
    dt = t[1] - t[0]
    
    # Normalisation des signaux
    y1 = (y1 - np.mean(y1)) / np.std(y1)
    y2 = (y2 - np.mean(y2)) / np.std(y2)
    
    # Calcul WTC
    WCT, aWCT, coi, freq, signif = wavelet.wct(y1, y2, dt, dj=1/12, s0=-1, J=-1, wavelet='morlet')
    period = 1 / freq
    
    # Visualisation
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [1, 3]})
    fig.suptitle("Wavelet Coherence (WTC) - Basique", fontsize=14, fontweight='bold')
    
    axes[0].plot(t, y1, label='Y1')
    axes[0].plot(t, y2, label='Y2', alpha=0.8)
    axes[0].legend()
    axes[0].set_title("Signaux normalisés")
    axes[0].grid(True, alpha=0.3)
    
    # Heatmap de Cohérence (R^2 varie de 0 à 1)
    im = axes[1].contourf(t, np.log2(period), WCT, 100, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title("Heatmap de Cohérence (R²)")
    axes[1].set_ylabel("Période (log2)")
    axes[1].set_xlabel("Temps")
    
    # Formater l'axe Y en périodes réelles
    yticks = axes[1].get_yticks()
    axes[1].set_yticklabels([f"{2**y:.1f}" for y in yticks])
    axes[1].invert_yaxis()
    
    fig.colorbar(im, ax=axes[1], orientation='vertical', label='Cohérence ($R^2$)')
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150)
    plt.show()


# ──────────────────────────────────────────────────────────────
# EXERCICE 2 — Bivariate Wavelet Coherence (Advanced: Phase + COI)
# ──────────────────────────────────────────────────────────────

def tp1_2_bivariate_wtc_advanced(save_fig=False, figname="tp1_n3_ex2_wtc_advanced.png"):
    """
    Wavelet Coherence Avancée : Ajout du Cône d'Influence (COI) pour délimiter les effets
    de bord, et des flèches de phase pour déterminer la relation Lead/Lag.
    """
    print("\n[EXERCICE 2] Wavelet Coherence Bivariée (Avancée : Phase & COI)")
    if not HAS_PYCWT:
        return
        
    t, y1, y2 = generate_coupled_signals()
    dt = t[1] - t[0]
    
    y1 = (y1 - np.mean(y1)) / np.std(y1)
    y2 = (y2 - np.mean(y2)) / np.std(y2)
    
    # Cross Wavelet Transform (pour la phase)
    W12, cross_coi, freq, signif = wavelet.xwt(y1, y2, dt, dj=1/12, wavelet='morlet')
    # Wavelet Coherence (pour R^2)
    WCT, aWCT, coi, freq, sig = wavelet.wct(y1, y2, dt, dj=1/12, wavelet='morlet')
    
    period = 1 / freq
    cross_phase = np.angle(W12)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title("WTC Avancée avec Flèches de Phase et Cône d'Influence (COI)", fontweight='bold')
    
    # Contour Heatmap
    im = ax.contourf(t, np.log2(period), WCT, 100, cmap='jet', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label='Cohérence ($R^2$)')
    
    # Cône d'influence
    ax.plot(t, np.log2(coi), 'k--', lw=2)
    ax.fill_between(t, np.log2(coi), np.log2(period.max()), color='white', alpha=0.5, hatch='x')
    
    # Flèches de Phase (Phase Arrows)
    # On n'affiche pas toutes les flèches (décimation)
    X, Y = np.meshgrid(t, np.log2(period))
    step = (slice(None, None, 4), slice(None, None, 15))
    
    # Les flèches pointent selon l'angle.
    # -> Droite : En phase
    # <- Gauche : Anti-phase
    # Down : Y1 lead Y2
    # Up : Y2 lead Y1
    U = np.cos(cross_phase[step])
    V = np.sin(cross_phase[step])
    ax.quiver(X[step], Y[step], U, V, units='width', angles='uv', pivot='mid', 
              color='black', scale=30, headwidth=4, alpha=0.8)
    
    ax.set_ylabel("Période (log2)")
    ax.set_xlabel("Temps")
    ax.invert_yaxis()
    
    yticks = ax.get_yticks()
    ax.set_yticklabels([f"{2**y:.1f}" for y in yticks])
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150)
    plt.show()
    
    print("  => Interprétation Phase :")
    print("     • → : En phase (corrélation positive)")
    print("     • ← : Anti-phase (corrélation négative)")
    print("     • ↓ : Y1 lead Y2 (Y1 en avance sur Y2)")
    print("     • ↑ : Y2 lead Y1 (Y2 en avance sur Y1)")


# ──────────────────────────────────────────────────────────────
# EXERCICE 3 — Partial Wavelet Coherence (PWC)
# ──────────────────────────────────────────────────────────────

def compute_smoothed_cwt(y, dt, dj=1/12):
    """Calcule et lisse le spectre d'ondelette d'un signal (requis pour PWC)."""
    mother = wavelet.Morlet(6)
    cwt_res, sj, freq, coi, _, _ = wavelet.cwt(y, dt, dj, wavelet=mother)
    # Dans pycwt, le lissage est une étape complexe, nous allons simplifier 
    # en utilisant les sorties WCT qui font le lissage en interne si possible.
    # Pour une PWC robuste "from scratch", on calcule les cross-spectra :
    return cwt_res, freq

def tp1_3_partial_wtc(save_fig=False, figname="tp1_n3_ex3_pwc.png"):
    """
    Implémentation mathématique de la Partial Wavelet Coherence (PWC).
    Ici on illustre le concept théorique : R^2(y,x1 | x2).
    """
    print("\n[EXERCICE 3] Partial Wavelet Coherence (PWC)")
    if not HAS_PYCWT:
        return
        
    t, y, x1, x2 = generate_partial_signals()
    dt = t[1] - t[0]
    
    y = (y - np.mean(y)) / np.std(y)
    x1 = (x1 - np.mean(x1)) / np.std(x1)
    x2 = (x2 - np.mean(x2)) / np.std(x2)
    
    # 1. Calcul des Cohérences Bivariées Standard (WCT)
    # WCT_y_x1 donne la cohérence "apparente"
    WCT_y_x1, _, coi, freq, _ = wavelet.wct(y, x1, dt, dj=1/12)
    period = 1 / freq
    
    # 2. Théoriquement, on a besoin des cohérences complexes lissées R_yx1, R_yx2, R_x1x2.
    # pycwt.wct ne renvoie que R^2. Pour calculer la PWC complexe complète, 
    # il faudrait réécrire le noyau de lissage de pycwt.
    # À des fins pédagogiques, nous appliquons une simplification en utilisant 
    # la formule de cohérence partielle sur les corrélations d'ondelettes (R^2).
    # PWC_sq = |R_yx1 - R_yx2 * R_x1x2|^2 / [ (1 - R_yx2^2) * (1 - R_x1x2^2) ]
    # (Attention: Formule simplifiée sur les modules au carré pour le TP)
    
    WCT_y_x2, _, _, _, _ = wavelet.wct(y, x2, dt, dj=1/12)
    WCT_x1_x2, _, _, _, _ = wavelet.wct(x1, x2, dt, dj=1/12)
    
    # Calcul de la PWC simplifiée (approximation pédagogique)
    num = (np.sqrt(WCT_y_x1) - np.sqrt(WCT_y_x2) * np.sqrt(WCT_x1_x2))**2
    den = (1 - WCT_y_x2) * (1 - WCT_x1_x2)
    # Prévention division par zero
    den = np.where(den < 1e-5, 1e-5, den)
    PWC = num / den
    # Clip entre 0 et 1
    PWC = np.clip(PWC, 0, 1)
    
    # Visualisation
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    fig.suptitle("Comparaison WTC vs PWC (Isoler l'effet de X2)", fontsize=14, fontweight='bold')
    
    # Apparente
    im1 = axes[0].contourf(t, np.log2(period), WCT_y_x1, 100, cmap='jet', vmin=0, vmax=1)
    axes[0].plot(t, np.log2(coi), 'k--', lw=2)
    axes[0].fill_between(t, np.log2(coi), np.log2(period.max()), color='white', alpha=0.5, hatch='x')
    axes[0].set_title("WTC Bivariée (Y vs X1) Apparente")
    axes[0].set_ylabel("Période (log2)")
    axes[0].set_xlabel("Temps")
    axes[0].invert_yaxis()
    fig.colorbar(im1, ax=axes[0])
    
    # Partielle
    im2 = axes[1].contourf(t, np.log2(period), PWC, 100, cmap='jet', vmin=0, vmax=1)
    axes[1].plot(t, np.log2(coi), 'k--', lw=2)
    axes[1].fill_between(t, np.log2(coi), np.log2(period.max()), color='white', alpha=0.5, hatch='x')
    axes[1].set_title("PWC Partielle (Y vs X1 | X2) Isolée")
    axes[1].set_xlabel("Temps")
    fig.colorbar(im2, ax=axes[1])
    
    yticks = axes[0].get_yticks()
    axes[0].set_yticklabels([f"{2**y:.1f}" for y in yticks])
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150)
    plt.show()
    
    print("  => Conclusion PWC :")
    print("     La forte corrélation apparente entre Y et X1 dans le premier graphique")
    print("     disparaît presque totalement dans le graphique PWC une fois l'influence")
    print("     de X2 retirée. C'était une corrélation fallacieuse (Spurious Correlation).")


# ──────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────

def run_tp1_niveau3(save_all: bool = False) -> dict:
    """Lance tous les exercices du Niveau 3."""
    print("\n" + "="*65)
    print("  TP1 ONDELETTES — NIVEAU 3 : COHÉRENCE (WTC & PWC)")
    print("="*65)
    
    if not HAS_PYCWT:
        print("\n  [ERREUR CRITIQUE] pycwt non installé.")
        print("  Installation requise : pip install pycwt")
        return {}
        
    results = {}
    
    results['ex1'] = tp1_1_bivariate_wtc_basic(save_fig=save_all)
    results['ex2'] = tp1_2_bivariate_wtc_advanced(save_fig=save_all)
    results['ex3'] = tp1_3_partial_wtc(save_fig=save_all)
    
    print("\n" + "="*65)
    print("  TP1 NIVEAU 3 TERMINÉ")
    print("="*65)
    
    return results

if __name__ == "__main__":
    run_tp1_niveau3(save_all=False)
