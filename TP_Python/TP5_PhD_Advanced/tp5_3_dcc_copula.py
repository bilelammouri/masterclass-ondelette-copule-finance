"""
TP5_PhD_Advanced/tp5_3_dcc_copula.py
=====================================
NIVEAU Ph.D. — Module 3 : DCC-GARCH Copula (Dynamique Pure)

Objectifs :
    1. Aller au-delà de la "Rolling Window" pour la dépendance temporelle.
    2. Implémenter ou approximer une structure de corrélation dynamique 
       conditionnelle (DCC) pour une copule de Gauss.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_tp_dataset, compute_pseudo_observations

def dcc_gaussian_copula_loss(params, U1, U2):
    """
    Log-vraisemblance négative d'une copule gaussienne DCC(1,1).
    ρ_t = (1 - α - β) * ρ_bar + α * ε_{t-1} + β * ρ_{t-1}
    """
    a, b = params
    if not (0 < a < 1 and 0 < b < 1 and a + b < 1):
        return np.inf

    # Inversion CDF (marges normales)
    x = norm.ppf(np.clip(U1, 1e-6, 1 - 1e-6))
    y = norm.ppf(np.clip(U2, 1e-6, 1 - 1e-6))
    
    T = len(x)
    rho_bar = np.corrcoef(x, y)[0, 1]
    
    rho_t = np.zeros(T)
    rho_t[0] = rho_bar
    
    ll = 0.0
    for t in range(1, T):
        # Mise à jour DCC
        eps = x[t-1] * y[t-1]
        rho_t[t] = (1 - a - b) * rho_bar + a * eps + b * rho_t[t-1]
        
        # Clip pour éviter les matrices non définies positives
        rho_t[t] = np.clip(rho_t[t], -0.999, 0.999)
        
        # Log-Vraisemblance de la copule Gaussienne à l'instant t
        det = 1 - rho_t[t]**2
        term1 = np.log(det)
        term2 = (x[t]**2 + y[t]**2 - 2 * rho_t[t] * x[t] * y[t]) / det
        term3 = (x[t]**2 + y[t]**2) # marginales
        
        ll += 0.5 * term1 + 0.5 * term2 - 0.5 * term3
        
    return ll

def tp5_3_dcc_copula(
    dataset: str = "sp500_gold",
    start: str = "2015-01-01",
    end: str = "2023-12-31",
    save_fig: bool = False,
    figname: str = "tp5_3_dcc.png"
):
    print("\n[TP5 - Mod 3] DCC-GARCH Copula (Copule Dynamique)")
    print("--------------------------------------------------")
    
    print(f"Téléchargement du dataset : {dataset}...")
    df = get_tp_dataset(dataset, start=start, end=end).dropna()
    U = compute_pseudo_observations(df)
    U1, U2 = U.iloc[:, 0].values, U.iloc[:, 1].values
    
    print("\nEstimation MLE des paramètres DCC(1,1)...")
    print("Équation : ρ_t = (1 - α - β)*ρ_bar + α*ε_{t-1} + β*ρ_{t-1}")
    
    # Paramètres initiaux (α, β)
    x0 = [0.05, 0.90]
    bounds = [(0.001, 0.999), (0.001, 0.999)]
    
    res = minimize(dcc_gaussian_copula_loss, x0, args=(U1, U2), bounds=bounds)
    a_opt, b_opt = res.x
    
    print(f"\nRésultat de l'optimisation :")
    print(f"  Alpha (Chocs)      = {a_opt:.4f}")
    print(f"  Beta  (Persistance)= {b_opt:.4f}")
    print(f"  Demi-vie du choc   = {np.log(0.5)/np.log(b_opt):.1f} jours")
    
    # --- Reconstitution de la série rho_t ---
    x = norm.ppf(np.clip(U1, 1e-6, 1 - 1e-6))
    y = norm.ppf(np.clip(U2, 1e-6, 1 - 1e-6))
    rho_bar = np.corrcoef(x, y)[0, 1]
    rho_t = np.zeros(len(x))
    rho_t[0] = rho_bar
    for t in range(1, len(x)):
        rho_t[t] = (1 - a_opt - b_opt) * rho_bar + a_opt * (x[t-1]*y[t-1]) + b_opt * rho_t[t-1]
        rho_t[t] = np.clip(rho_t[t], -0.999, 0.999)
        
    # VISUALISATION
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, rho_t, color='purple', linewidth=1)
    ax.axhline(rho_bar, color='black', linestyle='--', label=f"Corrélation inconditionnelle (ρ={rho_bar:.2f})")
    ax.set_title(f"Copule Gaussienne DCC(1,1) : Corrélation Dynamique\n{df.columns[0]} vs {df.columns[1]}", fontweight='bold')
    ax.set_ylabel("ρ_t")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_fig:
        plt.savefig(figname, dpi=150)
    plt.show()

def run_tp5_3(save_all: bool = False):
    tp5_3_dcc_copula(save_fig=save_all)

if __name__ == "__main__":
    run_tp5_3(save_all=False)
