"""
TP1_ondelettes/tp1_niveau1_basic.py
=====================================
NIVEAU 1 — BASIC : Intuition et visualisation des ondelettes.

Objectifs pédagogiques :
    1. Comprendre la différence Signal Brut / Fourier / Ondelette
    2. Visualiser la DWT d'un signal financier synthétique
    3. Reconstruire le signal depuis ses composantes (MRA)
    4. Identifier les composantes d'un Flash Crash

Fonctions :
    tp1_1_visualiser_decomposition()  — Décomposer un signal synthétique
    tp1_2_comparer_fourier_ondelette()— Fourier vs Ondelette visuellement
    tp1_3_analyser_flash_crash()      — Zoom sur un choc brutal
    tp1_4_reconstruction_mra()        — Prouver la reconstruction parfaite
    run_tp1_niveau1()                 — Lance tous les exercices du niveau 1

Données : Synthétiques (pas d'internet requis)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pywt
import warnings
warnings.filterwarnings('ignore')

# Ajout du path parent pour importer utils
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import generate_synthetic_signal

# ──────────────────────────────────────────────────────────────
# EXERCICE 1 — Décomposition DWT d'un signal multi-fréquences
# ──────────────────────────────────────────────────────────────

def tp1_1_visualiser_decomposition(
        n: int = 512,
        wavelet: str = 'db4',
        level: int = 4,
        scenario: str = 'multi_freq',
        save_fig: bool = False,
        figname: str = "tp1_1_decomposition.png"
) -> dict:
    """
    Décompose un signal synthétique en composantes DWT et visualise
    le résultat (signal original + D1 à D4 + approximation A4).

    Paramètres
    ----------
    n       : int   — Taille du signal (puissance de 2)
    wavelet : str   — Famille d'ondelette ('db4', 'haar', 'sym8')
    level   : int   — Nombre de niveaux de décomposition
    scenario: str   — Scénario synthétique (cf. data_loader)
    save_fig: bool  — Sauvegarder la figure en PNG
    figname : str   — Nom du fichier de sortie

    Retourne
    --------
    dict avec :
        't'      : np.array — Axe temporel
        'signal' : np.array — Signal original
        'coeffs' : list     — Coefficients DWT [cA, cD4, cD3, cD2, cD1]
        'details': list     — Séries reconstruites par niveau
    """
    # ── Génération du signal ──
    t, signal, components = generate_synthetic_signal(
        n=n, scenario=scenario, noise_level=0.15, seed=42
    )

    # ── Décomposition DWT ──
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level)
    # coeffs = [cA_level, cD_level, cD_level-1, ..., cD1]

    # ── Reconstruction par niveau (pour visualisation) ──
    # On reconstruit chaque niveau en isolant ses coefficients
    detail_signals = []
    for j in range(1, level + 1):
        # Mettre tous les coefficients à 0 sauf le niveau j
        coeffs_zero = [np.zeros_like(c) for c in coeffs]
        coeffs_zero[j] = coeffs[j]  # index j = niveau level-j+1
        detail_j = pywt.waverec(coeffs_zero, wavelet=wavelet)[:n]
        detail_signals.append(detail_j)

    # Approximation finale (tendance longue)
    coeffs_approx = [np.zeros_like(c) for c in coeffs]
    coeffs_approx[0] = coeffs[0]
    approx_signal = pywt.waverec(coeffs_approx, wavelet=wavelet)[:n]

    # ── Visualisation ──
    nrows = level + 2  # signal + niveaux + approximation
    fig, axes = plt.subplots(nrows, 1, figsize=(14, 2.5 * nrows),
                              sharex=False)
    fig.suptitle(
        f"Décomposition DWT — Ondelette : {wavelet}, Niveaux : {level}\n"
        f"Scénario : '{scenario}' ({n} points)",
        fontsize=13, fontweight='bold'
    )

    colors = ['#1f4e79', '#c00000', '#c55a11', '#538135', '#7030a0']
    horizons = [
        "Signal original", "D1 : Bruit HFT (2-4 j)",
        "D2 : Momentum (4-8 j)", "D3 : Rééquilibrage (8-16 j)",
        "D4 : Cycle moyen (16-32 j)", "A4 : Tendance longue (32j+)"
    ]

    # Signal original
    axes[0].plot(t, signal, color=colors[0], lw=1.2, label="Signal brut")
    axes[0].set_title(horizons[0], fontsize=10, fontweight='bold', color=colors[0])
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=8)

    # Détails D1 à D4
    for j, (d_sig, color) in enumerate(zip(detail_signals, colors[1:])):
        ax = axes[j + 1]
        ax.plot(t, d_sig, color=color, lw=1.0)
        lbl = horizons[j + 1] if j + 1 < len(horizons) else f"D{j+1}"
        ax.set_title(lbl, fontsize=10, color=color)
        ax.set_ylabel("Amplitude")
        ax.axhline(0, color='black', lw=0.5, linestyle='--')
        ax.grid(True, alpha=0.3)

        # Ajouter variance expliquée
        var_pct = np.var(d_sig) / np.var(signal) * 100
        ax.text(0.01, 0.85, f"Var. expliquée : {var_pct:.1f}%",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Approximation A4
    ax_last = axes[-1]
    ax_last.plot(t, approx_signal, color='purple', lw=1.5, linestyle='--')
    ax_last.set_title(
        horizons[-1] if len(horizons) > level else "Approximation finale",
        fontsize=10, color='purple'
    )
    ax_last.set_ylabel("Amplitude")
    ax_last.set_xlabel("Temps (indice)")
    ax_last.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
        print(f"Figure sauvée : {figname}")

    plt.show()

    # ── Statistiques de sortie ──
    var_by_level = {
        f"D{j+1}": float(np.var(d) / np.var(signal) * 100)
        for j, d in enumerate(detail_signals)
    }
    var_by_level["A_approx"] = float(np.var(approx_signal) / np.var(signal) * 100)

    print("\n" + "="*50)
    print("RÉSULTATS — Variance expliquée par niveau")
    print("="*50)
    for k, v in var_by_level.items():
        bar = "█" * int(v / 2)
        print(f"  {k:12s} : {v:6.2f}%  {bar}")
    print(f"  {'TOTAL':12s} : {sum(var_by_level.values()):.2f}%")

    return {
        't': t, 'signal': signal, 'coeffs': coeffs,
        'details': detail_signals, 'approx': approx_signal,
        'variance_by_level': var_by_level
    }


# ──────────────────────────────────────────────────────────────
# EXERCICE 2 — Fourier vs Ondelette sur un signal avec choc
# ──────────────────────────────────────────────────────────────

def tp1_2_comparer_fourier_ondelette(
        n: int = 512,
        wavelet: str = 'db4',
        save_fig: bool = False,
        figname: str = "tp1_2_fourier_vs_ondelette.png"
) -> None:
    """
    Compare visuellement la Transformée de Fourier (FFT) et
    la Transformée en Ondelettes Discrètes (DWT) face à un signal
    contenant un choc localisé (Flash Crash synthétique).

    Démontre que Fourier perd la localisation temporelle,
    alors que l'ondelette la préserve parfaitement.
    """
    t, signal, _ = generate_synthetic_signal(
        n=n, scenario='flash_crash', noise_level=0.05, seed=42
    )

    # ── FFT (Fourier) ──
    fft_vals  = np.fft.fft(signal)
    fft_freq  = np.fft.fftfreq(n, d=1.0)
    fft_power = np.abs(fft_vals) ** 2

    # On ne prend que les fréquences positives
    pos_mask  = fft_freq > 0
    fft_freq_pos  = fft_freq[pos_mask]
    fft_power_pos = fft_power[pos_mask]

    # ── DWT ondelette ──
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=4)
    # Reconstruire D1 (haute fréq) et A4 (basse fréq)
    c_zero = [np.zeros_like(c) for c in coeffs]

    c_d1 = c_zero.copy(); c_d1[1] = coeffs[1]
    d1 = pywt.waverec(c_d1, wavelet)[:n]

    c_a4 = c_zero.copy(); c_a4[0] = coeffs[0]
    a4 = pywt.waverec(c_a4, wavelet)[:n]

    # ── Figure ──
    fig, axes = plt.subplots(4, 1, figsize=(14, 11))
    fig.suptitle(
        "Fourier vs Ondelettes — Signal avec Flash Crash localisé\n"
        "L'ondelette détecte QUAND le choc se produit. Fourier est aveugle au temps.",
        fontsize=12, fontweight='bold'
    )

    # Signal brut
    axes[0].plot(t, signal, color='#1f4e79', lw=1.2)
    axes[0].set_title("Signal original (tendance + bruit + Flash Crash)", fontweight='bold')
    axes[0].axvline(t[n//2], color='red', lw=2, linestyle='--', label='Choc à t=256')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylabel("Amplitude")

    # Spectre Fourier (sans info temporelle)
    axes[1].fill_between(fft_freq_pos, fft_power_pos, alpha=0.6,
                          color='#c00000', label='Puissance spectrale')
    axes[1].set_title(
        "Spectre de Fourier — Montre les FRÉQUENCES présentes, mais QUAND ? Inconnu.",
        fontweight='bold', color='#c00000'
    )
    axes[1].set_xlabel("Fréquence (normalisée)")
    axes[1].set_ylabel("Puissance")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 0.5)

    # DWT Détail D1 (haute fréquence — le choc)
    axes[2].plot(t, d1, color='#c55a11', lw=1.0)
    axes[2].axvline(t[n//2], color='red', lw=2, linestyle='--', label='Position du choc')
    axes[2].fill_between(t, d1, 0, alpha=0.3, color='#c55a11')
    axes[2].set_title(
        "Ondelette D1 (Haute Fréquence) — Le choc est clairement localisé en temps !",
        fontweight='bold', color='#c55a11'
    )
    axes[2].set_ylabel("Amplitude")
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    # DWT Approximation A4 (tendance de fond)
    axes[3].plot(t, a4, color='#538135', lw=1.5)
    axes[3].set_title(
        "Ondelette A4 (Tendance longue) — Le cycle lent, non perturbé par le choc",
        fontweight='bold', color='#538135'
    )
    axes[3].set_xlabel("Temps (indice)")
    axes[3].set_ylabel("Amplitude")
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*60)
    print("CONCLUSION PÉDAGOGIQUE")
    print("="*60)
    print("• Fourier révèle les FRÉQUENCES mais pas le MOMENT du choc.")
    print("• L'ondelette D1 révèle EXACTEMENT quand le Flash Crash se produit.")
    print("• L'approximation A4 isole la TENDANCE longue, non affectée.")
    print("  → En finance : distinguer un choc HFT d'une tendance macro.")


# ──────────────────────────────────────────────────────────────
# EXERCICE 3 — Reconstruction parfaite (propriété additives)
# ──────────────────────────────────────────────────────────────

def tp1_3_reconstruction_mra(
        n: int = 256,
        wavelet: str = 'db4',
        level: int = 4,
        save_fig: bool = False,
        figname: str = "tp1_3_reconstruction.png"
) -> dict:
    """
    Vérifie et visualise la propriété fondamentale de la MRA :
        P_t = D1 + D2 + D3 + D4 + A4  (reconstruction parfaite)

    Démontre que les composantes sont additives et sans perte.

    Retourne
    --------
    dict avec erreur de reconstruction et composantes
    """
    t, signal, _ = generate_synthetic_signal(
        n=n, scenario='multi_freq', noise_level=0.1, seed=42
    )

    # Décomposition
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level)

    # Reconstruction de chaque niveau séparément
    details = {}
    c_zero = [np.zeros_like(c) for c in coeffs]

    # Approximation
    ca = c_zero.copy()
    ca[0] = coeffs[0]
    details['A4'] = pywt.waverec(ca, wavelet)[:n]

    # Détails D1 à D_level
    for j in range(1, level + 1):
        cd = c_zero.copy()
        cd[j] = coeffs[j]
        details[f'D{level-j+1}'] = pywt.waverec(cd, wavelet)[:n]

    # Reconstruction totale
    reconstructed = sum(details.values())
    error = np.max(np.abs(signal - reconstructed))

    # ── Figure ──
    n_comp = len(details)
    fig, axes = plt.subplots(n_comp + 2, 1,
                              figsize=(14, 2.2 * (n_comp + 2)), sharex=True)
    fig.suptitle(
        f"Propriété de Reconstruction Parfaite — {wavelet} (J={level})\n"
        f"Signal = D1 + D2 + D3 + D4 + A4  |  Erreur max : {error:.2e}",
        fontsize=12, fontweight='bold'
    )

    colors_map = {'A4': '#7030a0', 'D4': '#538135', 'D3': '#c55a11',
                   'D2': '#c00000', 'D1': '#1f4e79'}

    axes[0].plot(t, signal, 'k-', lw=1.2, label="Signal original")
    axes[0].plot(t, reconstructed, 'r--', lw=1.5, alpha=0.7,
                  label="Reconstruit = ΣDj + A")
    axes[0].set_title("Comparaison Signal original / Reconstruit", fontweight='bold')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    order = ['A4', 'D4', 'D3', 'D2', 'D1']
    labels = {
        'A4': 'A4 — Tendance macro (32j+)',
        'D4': 'D4 — Cycle moyen (16-32j)',
        'D3': 'D3 — Rééquilibrage (8-16j)',
        'D2': 'D2 — Momentum (4-8j)',
        'D1': 'D1 — Bruit HFT (2-4j)',
    }

    for i, key in enumerate(order):
        if key in details:
            ax = axes[i + 1]
            clr = colors_map.get(key, '#333333')
            ax.fill_between(t, details[key], 0, alpha=0.4, color=clr)
            ax.plot(t, details[key], color=clr, lw=0.8)
            ax.set_title(labels.get(key, key), fontsize=9, color=clr)
            ax.axhline(0, color='black', lw=0.4, linestyle=':')
            ax.grid(True, alpha=0.2)

    # Erreur de reconstruction
    axes[-1].plot(t, signal - reconstructed, color='gray', lw=0.8)
    axes[-1].set_title(f"Erreur de reconstruction (max = {error:.2e})",
                        fontsize=9, color='gray')
    axes[-1].set_xlabel("Temps (indice)")
    axes[-1].grid(True, alpha=0.2)

    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*55)
    print("BILAN MRA")
    print("="*55)
    print(f"  Ondelette : {wavelet}    Niveaux : {level}")
    print(f"  Erreur de reconstruction maximale : {error:.2e}")
    if error < 1e-10:
        print("  → RECONSTRUCTION PARFAITE ✓")
    else:
        print("  → Erreur numérique (normale, < machine epsilon)")

    for key in order:
        if key in details:
            ratio = np.var(details[key]) / np.var(signal) * 100
            print(f"  {key} → {ratio:.1f}% de la variance totale")

    return {
        'error': error, 'details': details,
        'signal': signal, 'reconstructed': reconstructed
    }


# ──────────────────────────────────────────────────────────────
# EXERCICE 4 — Comparaison de 3 familles d'ondelettes
# ──────────────────────────────────────────────────────────────

def tp1_4_comparer_familles_ondelettes(
        n: int = 256,
        level: int = 3,
        save_fig: bool = False,
        figname: str = "tp1_4_familles.png"
) -> None:
    """
    Compare visuellement 3 familles d'ondelettes (Haar, Daubechies, Morlet)
    sur le même signal de Flash Crash pour montrer leurs différences.

    Pédagogie :
        - Haar : détecte les sauts brusques
        - Daubechies (db4) : lisse, pour les cycles financiers
        - Symlets (sym8) : proche gaussienne, pour les séries longues
    """
    t, signal, _ = generate_synthetic_signal(
        n=n, scenario='flash_crash', noise_level=0.08, seed=42
    )

    wavelets_to_compare = [
        ('haar', '#c00000', 'Haar — Discontinue\n(chocs brusques, HFT)'),
        ('db4',  '#1f4e79', 'Daubechies db4 — Asymétrique\n(cycles financiers, MRA)'),
        ('sym8', '#538135', 'Symlets sym8 — Quasi-symétrique\n(séries longues, GARCH input)'),
    ]

    fig, axes = plt.subplots(len(wavelets_to_compare) + 1, 1,
                              figsize=(14, 10), sharex=True)
    fig.suptitle(
        "Comparaison des Familles d'Ondelettes sur un Flash Crash\n"
        "Mêmes données, résultats différents selon le choix d'ondelette",
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(t, signal, 'k-', lw=1.2)
    axes[0].axvline(t[n//2], color='red', lw=2, linestyle='--',
                     label='Choc Flash Crash')
    axes[0].set_title("Signal original (Flash Crash au centre)", fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    for ax, (wav, clr, title) in zip(axes[1:], wavelets_to_compare):
        try:
            coeffs = pywt.wavedec(signal, wavelet=wav, level=level)
            c_zero = [np.zeros_like(c) for c in coeffs]
            c_d1 = c_zero.copy()
            c_d1[1] = coeffs[1]
            d1 = pywt.waverec(c_d1, wavelet=wav)[:n]

            ax.plot(t, d1, color=clr, lw=1.0)
            ax.fill_between(t, d1, 0, alpha=0.25, color=clr)
            ax.axvline(t[n//2], color='red', lw=1.5, linestyle='--', alpha=0.7)
            ax.set_title(f"D1 — {title}", fontsize=9, color=clr)
            ax.axhline(0, color='black', lw=0.4, linestyle=':')
            ax.grid(True, alpha=0.2)

            # Pic maximal
            peak_idx = np.argmax(np.abs(d1))
            ax.annotate(f"Pic: {d1[peak_idx]:.2f} à t={t[peak_idx]:.0f}",
                         xy=(t[peak_idx], d1[peak_idx]),
                         xytext=(t[peak_idx]+5, d1[peak_idx]+0.2),
                         arrowprops=dict(arrowstyle='->', color='black'),
                         fontsize=8)
        except Exception as e:
            ax.text(0.5, 0.5, f"Erreur : {e}", transform=ax.transAxes,
                     ha='center', fontsize=9, color='red')

    axes[-1].set_xlabel("Temps (indice)")
    plt.tight_layout()

    if save_fig:
        plt.savefig(figname, dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*55)
    print("RÈGLE D'OR — Quel choix d'ondelette ?")
    print("="*55)
    print("  haar  → Données haute-fréquence (tick data), détection de sauts")
    print("  db4   → Décomposition MRA financière, prédiction avec GARCH")
    print("  sym8  → Séries longues, séries économiques mensuelles")
    print("  morlet → WTC Cohérence et flèches de phase (besoin de CWT)")


# ──────────────────────────────────────────────────────────────
# RUNNER — Lance tous les exercices du Niveau 1
# ──────────────────────────────────────────────────────────────

def run_tp1_niveau1(save_all: bool = False) -> dict:
    """
    Lance tous les exercices du TP1 Niveau 1 (Basic).

    Paramètres
    ----------
    save_all : bool — Si True, sauvegarde toutes les figures en PNG

    Retourne
    --------
    dict avec les résultats de chaque exercice
    """
    print("\n" + "="*65)
    print("  TP1 ONDELETTES — NIVEAU 1 : BASIC (Données Synthétiques)")
    print("="*65)

    results = {}

    print("\n>>> EXERCICE 1 : Décomposition DWT multi-fréquences")
    results['ex1'] = tp1_1_visualiser_decomposition(
        n=512, wavelet='db4', level=4,
        scenario='multi_freq', save_fig=save_all,
        figname="tp1_1_decomposition.png"
    )

    print("\n>>> EXERCICE 2 : Fourier vs Ondelette sur Flash Crash")
    tp1_2_comparer_fourier_ondelette(
        n=512, wavelet='db4',
        save_fig=save_all, figname="tp1_2_fourier_vs_ondelette.png"
    )
    results['ex2'] = "Visualisation complète"

    print("\n>>> EXERCICE 3 : Reconstruction MRA parfaite")
    results['ex3'] = tp1_3_reconstruction_mra(
        n=256, wavelet='db4', level=4,
        save_fig=save_all, figname="tp1_3_reconstruction.png"
    )

    print("\n>>> EXERCICE 4 : Comparaison familles d'ondelettes")
    tp1_4_comparer_familles_ondelettes(
        n=256, level=3,
        save_fig=save_all, figname="tp1_4_familles.png"
    )
    results['ex4'] = "Visualisation complète"

    print("\n" + "="*65)
    print("  TP1 NIVEAU 1 TERMINÉ — Passez au Niveau 2 (données réelles)")
    print("="*65)

    return results


# ──────────────────────────────────────────────────────────────
# POINT D'ENTRÉE
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Lancer uniquement un exercice spécifique :
    # tp1_1_visualiser_decomposition()
    # tp1_2_comparer_fourier_ondelette()
    # tp1_3_reconstruction_mra()
    # tp1_4_comparer_familles_ondelettes()

    # Ou lancer tous les exercices du niveau 1 :
    run_tp1_niveau1(save_all=False)
