"""
TP3_hybride/tp3_niveau2_visualisation.py
=========================================
NIVEAU 2 — VISUALISATIONS AVANCÉES : CWT et Copules 3D.

Objectifs pédagogiques :
    1. Visualiser les contours de magnitude de la Transformée en Ondelettes Continue (CWT)
    2. Analyser le spectre de phase de la CWT
    3. Explorer les densités des copules en 3D

Fonctions :
    tp3_1_cwt_magnitude_contour() — Trace les contours de la magnitude CWT
    tp3_2_cwt_phase_spectrum()    — Trace le spectre de phase CWT
    tp3_3_copules_densite_3d()    — Visualise les densités de copules en 3D
    run_tp3_niveau2()             — Lance tous les exercices de ce TP

"""

import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy import stats

# Ajout du path parent pour importer utils si nécessaire
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import generate_synthetic_signal

# ──────────────────────────────────────────────────────────────
# EXERCICE 1 — CWT Magnitude Contour
# ──────────────────────────────────────────────────────────────

def tp3_1_cwt_magnitude_contour(
        n: int = 512,
        wavelet: str = 'cmor1.5-1.0',
        save_fig: bool = False,
        figname: str = "tp3_1_cwt_magnitude.png"
) -> dict:
    """
    Calcule la CWT d'un signal et trace les contours de sa magnitude.
    Utile pour identifier l'énergie spectrale dans l'espace temps-fréquence.
    """
    print("\n[EXERCICE 1] CWT Magnitude Contour")
    
    # ── Génération du signal ──
    # Signal avec fréquences variables et un "choc" au milieu
    t = np.linspace(0, 1, n)
    signal = np.cos(2 * np.pi * 7 * t) + np.cos(2 * np.pi * 15 * t)
    signal[n//2-20:n//2+20] += 5 * np.cos(2 * np.pi * 30 * t[n//2-20:n//2+20])
    
    # ── Calcul de la CWT ──
    scales = np.arange(1, 128)
    cwtmatr, freqs = pywt.cwt(signal, scales, wavelet)
    
    # La magnitude est la valeur absolue des coefficients (complexes si Morlet)
    magnitude = np.abs(cwtmatr)
    
    # ── Visualisation ──
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [1, 3]}, sharex=True)
    fig.suptitle("CWT Magnitude Contour - Analyse Temps-Fréquence", fontsize=14, fontweight='bold')
    
    # Signal original
    axes[0].plot(t, signal, color='#1f4e79', lw=1.5)
    axes[0].set_title("Signal Original", fontweight='bold')
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)
    
    # Contour de Magnitude CWT
    contour = axes[1].contourf(t, scales, magnitude, 100, cmap='jet')
    axes[1].set_title(f"Contours de Magnitude CWT ({wavelet})", fontweight='bold')
    axes[1].set_ylabel("Échelles (Période)")
    axes[1].set_xlabel("Temps")
    
    # Inverser l'axe y pour avoir les hautes fréquences (petites échelles) en haut
    axes[1].invert_yaxis()
    
    cbar = fig.colorbar(contour, ax=axes[1], orientation='vertical', pad=0.02)
    cbar.set_label('Magnitude (Énergie)')
    
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
        print(f"Figure sauvée : {figname}")
    
    plt.show()
    return {'cwtmatr': cwtmatr, 'magnitude': magnitude, 'scales': scales}

# ──────────────────────────────────────────────────────────────
# EXERCICE 2 — CWT Phase Spectrum
# ──────────────────────────────────────────────────────────────

def tp3_2_cwt_phase_spectrum(
        n: int = 512,
        wavelet: str = 'cmor1.5-1.0',
        save_fig: bool = False,
        figname: str = "tp3_2_cwt_phase.png"
) -> dict:
    """
    Calcule la CWT d'un signal et trace son spectre de phase.
    Les angles de phase (-π à π) sont cruciaux pour la synchronisation.
    """
    print("\n[EXERCICE 2] CWT Phase Spectrum")
    
    t = np.linspace(0, 1, n)
    signal = np.cos(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 25 * t)
    
    scales = np.arange(1, 128)
    cwtmatr, freqs = pywt.cwt(signal, scales, wavelet)
    
    # La phase est l'angle des coefficients complexes
    phase = np.angle(cwtmatr)
    
    # ── Visualisation ──
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [1, 3]}, sharex=True)
    fig.suptitle("CWT Phase Spectrum - Analyse des Synchronisations", fontsize=14, fontweight='bold')
    
    axes[0].plot(t, signal, color='#538135', lw=1.5)
    axes[0].set_title("Signal Original", fontweight='bold')
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)
    
    # Utilisation de la colormap 'twilight' ou 'hsv' idéales pour les angles circulaires
    im = axes[1].imshow(phase, extent=[0, 1, scales[-1], scales[0]], cmap='twilight', aspect='auto',
                        vmax=np.pi, vmin=-np.pi)
    axes[1].set_title(f"Spectre de Phase CWT (-π à π) ({wavelet})", fontweight='bold')
    axes[1].set_ylabel("Échelles")
    axes[1].set_xlabel("Temps")
    
    cbar = fig.colorbar(im, ax=axes[1], orientation='vertical', pad=0.02)
    cbar.set_ticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    cbar.set_ticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
    cbar.set_label('Angle de Phase (Radians)')
    
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
        print(f"Figure sauvée : {figname}")
    
    plt.show()
    return {'phase': phase}

# ──────────────────────────────────────────────────────────────
# EXERCICE 3 — Copules 3D Densités
# ──────────────────────────────────────────────────────────────

def copula_gaussian_density(u, v, rho):
    """Calcule la densité d'une copule Gaussienne bivariée."""
    # Inversion des marginales uniformes vers gaussiennes standard
    x = stats.norm.ppf(u)
    y = stats.norm.ppf(v)
    
    # Formule de la densité
    term1 = 1 / np.sqrt(1 - rho**2)
    term2 = np.exp(-(rho**2 * (x**2 + y**2) - 2 * rho * x * y) / (2 * (1 - rho**2)))
    return term1 * term2

def copula_gumbel_density(u, v, theta):
    """Calcule la densité d'une copule de Gumbel."""
    x = -np.log(u)
    y = -np.log(v)
    
    tmp = x**theta + y**theta
    term1 = np.exp(-tmp**(1/theta)) * tmp**(-2 + 2/theta) * (x*y)**(theta-1)
    term2 = (tmp**(1/theta) + theta - 1) / (u * v)
    return term1 * term2

def tp3_3_copules_densite_3d(
        save_fig: bool = False,
        figname: str = "tp3_3_copules_3d.png"
) -> None:
    """
    Trace les densités de copules (Gaussienne vs Gumbel) en 3D 
    pour visualiser leurs structures de dépendance, notamment les queues.
    """
    print("\n[EXERCICE 3] Densités des Copules en 3D")
    
    # Création d'une grille [0.01, 0.99] pour éviter l'infini aux bords
    u_vals = np.linspace(0.01, 0.99, 100)
    v_vals = np.linspace(0.01, 0.99, 100)
    U, V = np.meshgrid(u_vals, v_vals)
    
    # Calcul des densités
    Z_gauss = copula_gaussian_density(U, V, rho=0.7)
    Z_gumbel = copula_gumbel_density(U, V, theta=2.0)
    
    # ── Visualisation 3D ──
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("Densités Bivariées des Copules (Vue 3D)", fontsize=14, fontweight='bold')
    
    # Sous-graphe 1 : Gaussienne
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(U, V, Z_gauss, cmap='viridis', edgecolor='none', alpha=0.9)
    ax1.set_title("Copule Gaussienne (ρ = 0.7)\nDépendance symétrique", fontweight='bold')
    ax1.set_xlabel('U (Marginale 1)')
    ax1.set_ylabel('V (Marginale 2)')
    ax1.set_zlabel('Densité')
    ax1.view_init(elev=30, azim=45)
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)
    
    # Sous-graphe 2 : Gumbel
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf2 = ax2.plot_surface(U, V, Z_gumbel, cmap='plasma', edgecolor='none', alpha=0.9)
    ax2.set_title("Copule de Gumbel (θ = 2.0)\nDépendance asymétrique (queue droite)", fontweight='bold')
    ax2.set_xlabel('U')
    ax2.set_ylabel('V')
    ax2.set_zlabel('Densité')
    ax2.view_init(elev=30, azim=45)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)
    
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
        print(f"Figure sauvée : {figname}")
    
    plt.show()

# ──────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────

def run_tp3_niveau2(save_all: bool = False) -> dict:
    """Lance tous les exercices du Niveau 2."""
    print("\n" + "="*65)
    print("  TP3 HYBRIDE — NIVEAU 2 : VISUALISATIONS AVANCÉES")
    print("="*65)
    
    results = {}
    
    results['ex1'] = tp3_1_cwt_magnitude_contour(save_fig=save_all)
    results['ex2'] = tp3_2_cwt_phase_spectrum(save_fig=save_all)
    tp3_3_copules_densite_3d(save_fig=save_all)
    results['ex3'] = "Done"
    
    print("\n" + "="*65)
    print("  TP3 NIVEAU 2 TERMINÉ")
    print("="*65)
    
    return results

if __name__ == "__main__":
    run_tp3_niveau2(save_all=False)
