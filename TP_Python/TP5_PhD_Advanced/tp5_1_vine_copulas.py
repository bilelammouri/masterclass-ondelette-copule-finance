"""
TP5_PhD_Advanced/tp5_1_vine_copulas.py
=======================================
NIVEAU Ph.D. — Module 1 : Vine Copulas (Copules Multidimensionnelles)

Objectifs :
    1. Modéliser la dépendance de plus de 2 actifs simultanément.
    2. Utiliser la librairie pyvinecopulib.
    3. Construire et visualiser une structure de dépendance (Vine Tree).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyvinecopulib as pv
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_tp_dataset, compute_pseudo_observations

def tp5_1_vine_copulas(
    dataset: str = "multi_assets",
    start: str = "2015-01-01",
    end: str = "2023-12-31",
    save_fig: bool = False,
    figname: str = "tp5_1_vines.png"
):
    print("\n[TP5 - Mod 1] Vine Copulas (Multidimensionnel)")
    print("--------------------------------------------------")
    print(f"Téléchargement du dataset : {dataset} (3 à 5 actifs)...")
    
    # Le data_loader charge les log-rendements
    df = get_tp_dataset(dataset, start=start, end=end)
    df = df.dropna()
    
    # On se limite à 4 actifs pour la clarté du graphe
    if df.shape[1] > 4:
        df = df.iloc[:, :4]
        
    print(f"Actifs analysés : {list(df.columns)}")
    
    # Transformation en pseudo-observations (rangs)
    U = compute_pseudo_observations(df).values
    
    # Ajustement automatique de la Vine Copula
    print("\nAjustement de la Vine Copula (Sélection auto des paires et familles)...")
    controls = pv.FitControlsVinecop(family_set=pv.all, selection_criterion="aic")
    vine_cop = pv.Vinecop(data=U, controls=controls)
    
    print("\nRésumé de la Vine Copula estimée :")
    print(vine_cop)
    
    # --- VISUALISATION (Matrices des Nuages de Rangs) ---
    fig, axes = plt.subplots(U.shape[1], U.shape[1], figsize=(12, 12))
    fig.suptitle("Paires Bivariées Empiriques (Pseudo-obs)\nModélisées par la Vine Copula", fontsize=14, fontweight='bold')
    
    for i in range(U.shape[1]):
        for j in range(U.shape[1]):
            ax = axes[i, j]
            if i == j:
                # Diagonale : histogramme (uniforme)
                ax.hist(U[:, i], bins=20, color='gray', alpha=0.5, density=True)
                ax.set_title(df.columns[i], fontsize=10, fontweight='bold')
            elif i > j:
                # Sous-diagonale : nuage de points empiriques
                ax.scatter(U[:, j], U[:, i], s=1, alpha=0.3, c='blue')
            else:
                # Sur-diagonale : coefficient de Kendall tau
                from scipy.stats import kendalltau
                tau, _ = kendalltau(U[:, i], U[:, j])
                ax.text(0.5, 0.5, f"Tau:\n{tau:.2f}", ha='center', va='center', fontsize=12, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            
    plt.tight_layout()
    if save_fig:
        plt.savefig(figname, dpi=150)
    plt.show()
    
    print("\nSimulation de N=1000 scénarios via la Vine Copula...")
    sim_U = vine_cop.simulate(n=1000, seeds=[1, 2, 3])
    print(f"Shape des données simulées : {sim_U.shape}")
    print("La structure de dépendance globale est préservée.")
    
    return vine_cop

def run_tp5_1(save_all: bool = False):
    try:
        tp5_1_vine_copulas(save_fig=save_all)
    except Exception as e:
        print(f"\n[ERREUR] Une erreur est survenue (Avez-vous installé pyvinecopulib ?) : {e}")

if __name__ == "__main__":
    run_tp5_1(save_all=False)
