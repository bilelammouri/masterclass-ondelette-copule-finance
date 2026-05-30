"""
TP4_masterclass/mclass_magistral_advanced.py
==============================================
MODULE 4 — MASTERCLASS : Protocole Académique en Traitement du Signal Financier
Pipeline : Extraction -> Tests (ADF) -> GARCH -> MODWT -> WTC -> Copules

Ce module respecte rigoureusement les étapes d'une recherche scientifique,
en soulignant systématiquement les avantages et limites de chaque méthode.

Dépendances requises :
    pip install yfinance arch pycwt PyWavelets scipy statsmodels numpy pandas matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.optimize import minimize
import pywt
import warnings

# Pour désactiver les FutureWarnings des librairies
warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False

try:
    from statsmodels.tsa.stattools import adfuller
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from arch import arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False

try:
    import pycwt as wavelet
    HAS_PYCWT = True
except ImportError:
    HAS_PYCWT = False

# ──────────────────────────────────────────────────────────────
# OUTILS MATHÉMATIQUES POUR COPULES
# ──────────────────────────────────────────────────────────────

def gaussian_copula_density(u, v, rho):
    """Densité de la copule Gaussienne bivariée."""
    # Éviter les infinis aux bords
    u = np.clip(u, 1e-4, 1-1e-4)
    v = np.clip(v, 1e-4, 1-1e-4)
    x = stats.norm.ppf(u)
    y = stats.norm.ppf(v)
    
    term1 = 1 / np.sqrt(1 - rho**2)
    term2 = np.exp(-(rho**2 * (x**2 + y**2) - 2 * rho * x * y) / (2 * (1 - rho**2)))
    return term1 * term2

def gaussian_loglik(rho, u, v):
    if rho <= -0.99 or rho >= 0.99:
        return np.inf
    den = gaussian_copula_density(u, v, rho)
    # Remplacer les zéros par epsilon
    den = np.where(den <= 0, 1e-10, den)
    return -np.sum(np.log(den))

def clayton_copula_density(u, v, theta):
    """Densité de la copule de Clayton."""
    u = np.clip(u, 1e-4, 1-1e-4)
    v = np.clip(v, 1e-4, 1-1e-4)
    tmp = u**(-theta) + v**(-theta) - 1
    # Éviter les valeurs négatives (domaine de Clayton)
    tmp = np.where(tmp <= 0, 1e-10, tmp)
    
    term1 = (1 + theta) * (u * v)**(-theta - 1)
    term2 = tmp**(-2 - 1/theta)
    return term1 * term2

def clayton_loglik(theta, u, v):
    if theta <= 0.01:
        return np.inf
    den = clayton_copula_density(u, v, theta)
    den = np.where(den <= 0, 1e-10, den)
    return -np.sum(np.log(den))


# ──────────────────────────────────────────────────────────────
# STEP 1 : DOWNLOAD SERIES
# ──────────────────────────────────────────────────────────────

def step1_download_series():
    print("\n" + "="*60)
    print(" STEP 1: DOWNLOAD SERIES (yfinance)")
    print("="*60)
    
    if not HAS_YF:
        print("[!] yfinance est manquant.")
        return None, None
        
    tickers = {'Gold': 'GC=F', 'Oil': 'CL=F', 'EURUSD': 'EURUSD=X', 'Google': 'GOOGL', 'Amazon': 'AMZN'}
    print("  Téléchargement : Or, Pétrole, EUR/USD, Google, Amazon (2015-2024)...")
    
    df = yf.download(list(tickers.values()), start="2015-01-01", end="2024-01-01", progress=False)
    prices = df['Close'] if isinstance(df.columns, pd.MultiIndex) else df
    prices = prices.rename(columns={v: k for k, v in tickers.items()}).dropna()
    
    returns = np.log(prices / prices.shift(1)).dropna()
    
    print(f"  > Succès : {returns.shape[0]} observations récupérées.")
    print("\n  ✅ AVANTAGES : Données réelles, reflétant la dynamique de marché (crise COVID, chocs pétroliers).")
    print("  ⚠️ LIMITES   : Synchronisation imparfaite (jours fériés différents selon les bourses).")
    
    return prices, returns


# ──────────────────────────────────────────────────────────────
# STEP 2 : PRÉSENTATION GRAPHIQUE
# ──────────────────────────────────────────────────────────────

def step2_presentation_graphique(prices, returns, save_fig=False):
    print("\n" + "="*60)
    print(" STEP 2: PRÉSENTATION GRAPHIQUE DES SÉRIES")
    print("="*60)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # 2.A Prix normalisés (Base 100)
    prices_norm = (prices / prices.iloc[0]) * 100
    for col in prices_norm.columns:
        axes[0].plot(prices_norm.index, prices_norm[col], label=col, lw=1.5)
    axes[0].set_title("Prix Normalisés (Base 100) - Identification des Tendances", fontweight='bold')
    axes[0].set_ylabel("Valeur")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2.B Log-Rendements (Volatilité)
    # Focus sur Gold et Oil pour la lisibilité
    axes[1].plot(returns.index, returns['Oil'], color='black', alpha=0.6, label='Oil Returns')
    axes[1].plot(returns.index, returns['Gold'], color='gold', alpha=0.8, label='Gold Returns')
    axes[1].set_title("Log-Rendements Continus - Clusters de Volatilité", fontweight='bold')
    axes[1].set_ylabel("Log-Rendement")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_fig: plt.savefig("step2_presentation.png", dpi=150)
    plt.show(block=False)
    
    print("  > Graphique généré.")
    print("\n  ✅ AVANTAGES : Permet d'identifier visuellement les régimes de crise (ex: pic de volatilité Pétrole 2020).")
    print("  ⚠️ LIMITES   : Une analyse purement visuelle est subjective et ne prouve pas la stationnarité mathématique.")


# ──────────────────────────────────────────────────────────────
# STEP 3 : STATIONNARITÉ ET STABILITÉ
# ──────────────────────────────────────────────────────────────

def step3_stationarity(returns):
    print("\n" + "="*60)
    print(" STEP 3: STATIONNARITÉ ET STABILITÉ (Test ADF)")
    print("="*60)
    
    if not HAS_STATSMODELS:
        print("[!] statsmodels est manquant pour le test ADF.")
        return
        
    print(f"{'Actif':<10} | {'ADF Stat':<10} | {'p-value':<10} | {'Conclusion':<20}")
    print("-" * 55)
    
    for col in returns.columns:
        result = adfuller(returns[col].dropna())
        stat = result[0]
        pval = result[1]
        conclusion = "Stationnaire I(0)" if pval < 0.05 else "Non Stationnaire"
        print(f"{col:<10} | {stat:<10.3f} | {pval:<10.3e} | {conclusion:<20}")
        
    print("\n  ✅ AVANTAGES : Test statistique rigoureux validant l'utilisation des modèles ARMA/GARCH (qui exigent I(0)).")
    print("  ⚠️ LIMITES   : Le test ADF a une faible puissance contre les ruptures structurelles (regime shifts).")


# ──────────────────────────────────────────────────────────────
# STEP 4 : MODÉLISATION ARCH/GARCH
# ──────────────────────────────────────────────────────────────

def step4_garch_modeling(returns, save_fig=False):
    print("\n" + "="*60)
    print(" STEP 4: MODÉLISATION GARCH (Filtrage Volatilité)")
    print("="*60)
    
    if not HAS_ARCH:
        print("[!] arch manquant. Utilisation des rendements originaux.")
        return returns
        
    std_residuals = pd.DataFrame(index=returns.index)
    vols = pd.DataFrame(index=returns.index)
    
    print("  Ajustement GARCH(1,1) avec distribution de Student...")
    for col in returns.columns:
        # Multiplier par 100 pour stabilité de la log-vraisemblance
        y = returns[col] * 100
        am = arch_model(y, vol='Garch', p=1, q=1, dist='t')
        res = am.fit(disp='off', update_freq=0)
        
        # Récupération volatilité conditionnelle et résidus standardisés
        vols[col] = res.conditional_volatility / 100
        std_residuals[col] = (res.resid / res.conditional_volatility)
        
    # Graphique pour Oil
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(returns.index, np.abs(returns['Oil']), color='gray', alpha=0.5, label='|Rendements Oil|')
    ax.plot(returns.index, vols['Oil'], color='red', lw=1.5, label='Volatilité Cond. GARCH(1,1)')
    ax.set_title("Modélisation GARCH(1,1) du Pétrole (Volatilité Conditionnelle)", fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_fig: plt.savefig("step4_garch.png", dpi=150)
    plt.show(block=False)
    
    print("\n  ✅ AVANTAGES : Blanchit les séries de l'hétéroscédasticité, isolant les purs co-mouvements pour les copules.")
    print("  ⚠️ LIMITES   : Un modèle GARCH simple (symétrique) capture mal l'effet de levier (asymétrie des chocs).")
    
    return std_residuals


# ──────────────────────────────────────────────────────────────
# STEP 5 : MODÉLISATION MODWT (MRA)
# ──────────────────────────────────────────────────────────────

def step5_modwt_mra(std_residuals, save_fig=False):
    print("\n" + "="*60)
    print(" STEP 5: DÉCOMPOSITION MODWT (Multi-Resolution Analysis)")
    print("="*60)
    
    # Focus sur Google pour le graphique MRA
    target = 'Google'
    sig = std_residuals[target].values
    
    # Padding pour pywt.swt (taille multiple de 2^level)
    level = 4
    wavelet_name = 'sym4'
    n = len(sig)
    pad_len = int(np.ceil(n / (2**level))) * (2**level) - n
    sig_padded = np.pad(sig, (0, pad_len), mode='reflect')
    
    # Application MODWT
    coeffs = pywt.swt(sig_padded, wavelet_name, level=level, start_level=0)
    
    # Extraction des détails et troncature du padding
    A4 = coeffs[0][0][:n]
    D4 = coeffs[0][1][:n]
    D3 = coeffs[1][1][:n]
    D2 = coeffs[2][1][:n]
    D1 = coeffs[3][1][:n]
    
    # Graphique MRA
    fig, axes = plt.subplots(6, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(f"MRA (Multi-Resolution Analysis) - {target} (Ondelette {wavelet_name})", fontweight='bold', fontsize=14)
    
    t = std_residuals.index
    axes[0].plot(t, sig, color='black', lw=1); axes[0].set_ylabel("Signal")
    axes[1].plot(t, D1, color='#1f4e79'); axes[1].set_ylabel("D1 (2-4 j)")
    axes[2].plot(t, D2, color='#c00000'); axes[2].set_ylabel("D2 (4-8 j)")
    axes[3].plot(t, D3, color='#c55a11'); axes[3].set_ylabel("D3 (8-16 j)")
    axes[4].plot(t, D4, color='#538135'); axes[4].set_ylabel("D4 (16-32 j)")
    axes[5].plot(t, A4, color='#7030a0'); axes[5].set_ylabel("A4 (>32 j)")
    
    for ax in axes: ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_fig: plt.savefig("step5_modwt.png", dpi=150)
    plt.show(block=False)
    
    # Extraction pour le pipeline (D2 moyen terme court, D4 moyen terme long)
    dict_d2 = {}
    dict_d4 = {}
    for col in std_residuals.columns:
        s = np.pad(std_residuals[col].values, (0, pad_len), mode='reflect')
        c = pywt.swt(s, wavelet_name, level=level)
        dict_d2[col] = c[2][1][:n] # D2
        dict_d4[col] = c[0][1][:n] # D4
        
    df_d2 = pd.DataFrame(dict_d2, index=std_residuals.index)
    df_d4 = pd.DataFrame(dict_d4, index=std_residuals.index)
    
    print("  > MRA générée avec succès.")
    print("\n  ✅ AVANTAGES : Conserve l'alignement temporel parfait (Maximal Overlap) et sépare le bruit (D1) des fondamentaux (D4).")
    print("  ⚠️ LIMITES   : La MODWT introduit des effets de bord gérés ici par padding symétrique, potentiellement artificiel aux extrémités.")
    
    return df_d2, df_d4


# ──────────────────────────────────────────────────────────────
# STEP 6 : MODÉLISATION WTC (Wavelet Coherence)
# ──────────────────────────────────────────────────────────────

def step6_wtc_modeling(std_residuals, save_fig=False):
    print("\n" + "="*60)
    print(" STEP 6: WAVELET COHERENCE BIVARIÉE (WTC)")
    print("="*60)
    
    if not HAS_PYCWT:
        print("[!] pycwt manquant.")
        return
        
    y1 = std_residuals['Gold'].values
    y2 = std_residuals['Oil'].values
    t = np.arange(len(y1))
    
    print("  Calcul WTC entre Gold et Oil (Résidus GARCH)...")
    WCT, aWCT, coi, freq, sig = wavelet.wct(y1, y2, 1, dj=1/12, wavelet='morlet')
    period = 1 / freq
    
    # Phase
    W12, _, _, _ = wavelet.xwt(y1, y2, 1, dj=1/12, wavelet='morlet')
    phase = np.angle(W12)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("Wavelet Coherence : Gold vs Oil (Résidus Standardisés)", fontweight='bold')
    
    im = ax.contourf(t, np.log2(period), WCT, 100, cmap='jet', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label='Cohérence (R²)')
    
    ax.plot(t, np.log2(coi), 'k--', lw=2)
    ax.fill_between(t, np.log2(coi), np.log2(period.max()), color='white', alpha=0.5, hatch='x')
    
    # Flèches de phase (décimées)
    X, Y = np.meshgrid(t, np.log2(period))
    step = (slice(None, None, 10), slice(None, None, 30))
    ax.quiver(X[step], Y[step], np.cos(phase[step]), np.sin(phase[step]), 
              angles='uv', pivot='mid', color='black', scale=30, alpha=0.7)
    
    ax.set_ylabel("Période (log2 jours)")
    ax.invert_yaxis()
    ax.set_yticklabels([f"{2**y:.1f}" for y in ax.get_yticks()])
    
    plt.tight_layout()
    if save_fig: plt.savefig("step6_wtc.png", dpi=150)
    plt.show(block=False)
    
    print("\n  ✅ AVANTAGES : Révèle la corrélation dynamique non-linéaire dans le temps ET la fréquence, incluant la directionnalité.")
    print("  ⚠️ LIMITES   : Très lourd numériquement. L'incertitude d'Heisenberg limite la précision combinée temps/fréquence.")


# ──────────────────────────────────────────────────────────────
# STEP 7 : MODÉLISATION COPULES (Contours Bivariés)
# ──────────────────────────────────────────────────────────────

def step7_copulas_modeling(df_d2, df_d4, save_fig=False):
    print("\n" + "="*60)
    print(" STEP 7: MODÉLISATION DES COPULES (Contours Bivariés)")
    print("="*60)
    
    def to_pseudo(s): return stats.rankdata(s) / (len(s) + 1)
    
    # On compare Google vs Amazon sur D4 (Moyen terme)
    u = to_pseudo(df_d4['Google'])
    v = to_pseudo(df_d4['Amazon'])
    
    print("  Ajustement MLE de la Copule Gaussienne et Clayton sur l'échelle D4...")
    res_g = minimize(gaussian_loglik, [0.5], args=(u, v), bounds=[(-0.99, 0.99)])
    res_c = minimize(clayton_loglik, [1.0], args=(u, v), bounds=[(0.01, 10.0)])
    
    rho_est = res_g.x[0]
    theta_est = res_c.x[0]
    print(f"  > Gaussienne estimée : rho = {rho_est:.3f}")
    print(f"  > Clayton estimée    : theta = {theta_est:.3f}")
    
    # Tracé des contours de la densité des copules estimées
    grid = np.linspace(0.02, 0.98, 50)
    U, V = np.meshgrid(grid, grid)
    
    Z_gauss = np.zeros_like(U)
    Z_clayton = np.zeros_like(U)
    for i in range(U.shape[0]):
        for j in range(U.shape[1]):
            Z_gauss[i,j] = gaussian_copula_density(U[i,j], V[i,j], rho_est)
            Z_clayton[i,j] = clayton_copula_density(U[i,j], V[i,j], theta_est)
            
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Contours de Densité des Copules Ajustées (Google vs Amazon - Échelle D4)", fontweight='bold')
    
    axes[0].contourf(U, V, Z_gauss, 20, cmap='viridis')
    axes[0].scatter(u, v, color='white', alpha=0.3, s=5)
    axes[0].set_title(f"Copule Gaussienne (rho={rho_est:.2f})")
    axes[0].set_xlabel("Quantiles U (Google D4)")
    axes[0].set_ylabel("Quantiles V (Amazon D4)")
    
    axes[1].contourf(U, V, Z_clayton, 20, cmap='plasma')
    axes[1].scatter(u, v, color='white', alpha=0.3, s=5)
    axes[1].set_title(f"Copule de Clayton (theta={theta_est:.2f})")
    axes[1].set_xlabel("Quantiles U (Google D4)")
    
    plt.tight_layout()
    if save_fig: plt.savefig("step7_copulas.png", dpi=150)
    plt.show(block=False)
    
    print("\n  ✅ AVANTAGES : Sépare la dépendance des marginales. Clayton capture brillamment la dépendance aux krachs (asymétrie inférieure).")
    print("  ⚠️ LIMITES   : Modèles statiques. Pour être parfait, il faudrait une Copule Dynamique (DCC-Copula) ou à basculement de régime (Markov-Switching).")


# ──────────────────────────────────────────────────────────────
# RUNNER GLOBAL
# ──────────────────────────────────────────────────────────────

def run_mclass_advanced(save_all=False):
    print("\n" + "★"*65)
    print("   LANCEMENT MASTERCLASS : PROTOCOLE ACADÉMIQUE DE RECHERCHE")
    print("★"*65)
    
    # Fermer les figures précédentes si existantes
    plt.close('all')
    
    # 1. Download
    prices, returns = step1_download_series()
    if returns is None: return
    
    # 2. Graphiques
    step2_presentation_graphique(prices, returns, save_fig=save_all)
    
    # 3. Stationnarité
    step3_stationarity(returns)
    
    # 4. GARCH
    std_res = step4_garch_modeling(returns, save_fig=save_all)
    
    # 5. MODWT
    df_d2, df_d4 = step5_modwt_mra(std_res, save_fig=save_all)
    
    # 6. WTC
    step6_wtc_modeling(std_res, save_fig=save_all)
    
    # 7. Copules
    step7_copulas_modeling(df_d2, df_d4, save_fig=save_all)
    
    # Maintient les fenêtres ouvertes à la fin
    plt.show()
    
    print("\n" + "★"*65)
    print("   PROTOCOLE TERMINÉ AVEC SUCCÈS")
    print("★"*65)


if __name__ == "__main__":
    run_mclass_advanced(save_all=False)
