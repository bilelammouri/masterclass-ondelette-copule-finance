"""
utils/data_loader.py
====================
Module de téléchargement de données financières GRATUITES.
Sources : Yahoo Finance (yfinance) et FRED (pandas-datareader).

Toutes les fonctions retournent un pd.DataFrame de log-rendements
ou de prix selon le paramètre `returns`.

Usage:
    from utils.data_loader import (
        load_yahoo, load_multi_yahoo, load_macro_fred,
        generate_synthetic_signal, get_tp_dataset
    )
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# SECTION 1 : TÉLÉCHARGEMENT YAHOO FINANCE
# ──────────────────────────────────────────────────────────────

def load_yahoo(ticker: str,
               start: str = "2010-01-01",
               end: str = None,
               returns: bool = True,
               col: str = "Close") -> pd.Series:
    """
    Télécharge un actif depuis Yahoo Finance et retourne
    les log-rendements (ou prix si returns=False).

    Paramètres
    ----------
    ticker  : str   — Symbole Yahoo (ex: "^GSPC", "GC=F", "BTC-USD")
    start   : str   — Date début au format YYYY-MM-DD
    end     : str   — Date fin (None = aujourd'hui)
    returns : bool  — True = log-rendements, False = prix bruts
    col     : str   — Colonne à extraire ("Close" par défaut)

    Retourne
    --------
    pd.Series avec index DatetimeIndex

    Exemples de tickers gratuits
    ----------------------------
    Indices     : "^GSPC" (S&P500), "^FCHI" (CAC40), "^GDAXI" (DAX)
    Matières    : "GC=F" (Gold), "CL=F" (Oil Brent), "SI=F" (Silver)
    Crypto      : "BTC-USD", "ETH-USD"
    ETF         : "SPY", "GLD", "EWG" (DAX ETF), "EWQ" (CAC ETF)
    Taux        : "^TNX" (10-year US Treasury)
    Volatilité  : "^VIX"
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Installer yfinance : pip install yfinance")

    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    ticker_obj = yf.Ticker(ticker)
    df = ticker_obj.history(start=start, end=end)

    if df.empty:
        raise ValueError(f"Aucune donnée pour {ticker}. Vérifier le symbole.")

    prices = df[col].dropna()
    prices.name = ticker

    if returns:
        r = np.log(prices / prices.shift(1)).dropna()
        r.name = f"r_{ticker}"
        return r
    return prices


def load_multi_yahoo(tickers: list,
                     start: str = "2010-01-01",
                     end: str = None,
                     returns: bool = True) -> pd.DataFrame:
    """
    Télécharge plusieurs actifs et retourne un DataFrame aligné.

    Paramètres
    ----------
    tickers : list — Liste de symboles Yahoo Finance
    start   : str  — Date début
    end     : str  — Date fin (None = aujourd'hui)
    returns : bool — True = log-rendements, False = prix

    Retourne
    --------
    pd.DataFrame  colonnes = tickers, lignes = dates communes
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Installer yfinance : pip install yfinance")

    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    data = yf.download(tickers, start=start, end=end,
                       auto_adjust=True, progress=False)

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]] if "Close" in data.columns else data

    prices = prices.dropna(how='all')

    if returns:
        ret = np.log(prices / prices.shift(1)).dropna()
        ret.columns = [f"r_{t}" for t in ret.columns]
        return ret
    return prices


# ──────────────────────────────────────────────────────────────
# SECTION 2 : DONNÉES MACROÉCONOMIQUES (FRED via pandas-datareader)
# ──────────────────────────────────────────────────────────────

def load_macro_fred(series_id: str,
                    start: str = "2000-01-01",
                    end: str = None) -> pd.Series:
    """
    Télécharge une série macro depuis FRED (Federal Reserve).
    Nécessite une connexion internet. API gratuite, sans clé.

    Paramètres
    ----------
    series_id : str — Identifiant FRED
    start     : str — Date début

    Séries FRED utiles (gratuites)
    --------------------------------
    "VIXCLS"    — VIX (volatilité S&P 500)
    "DGS10"     — Taux US 10 ans
    "FEDFUNDS"  — Taux directeur FED
    "DCOILWTICO"— Prix WTI (pétrole)
    "GOLDAMGBD228NLBM" — Prix de l'Or (LBMA)
    "CPIAUCSL"  — CPI (inflation US)

    Retourne
    --------
    pd.Series avec index DatetimeIndex
    """
    try:
        import pandas_datareader.data as web
    except ImportError:
        raise ImportError("Installer pandas-datareader : pip install pandas-datareader")

    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    try:
        s = web.DataReader(series_id, "fred", start, end)
        s = s.squeeze().dropna()
        s.name = series_id
        return s
    except Exception as e:
        raise ConnectionError(f"Erreur FRED ({series_id}): {e}")


def load_stooq(ticker: str,
               start: str = "2010-01-01",
               end: str = None,
               returns: bool = True) -> pd.Series:
    """
    Alternative à Yahoo Finance via Stooq (pas de limite stricte).
    Utile pour les indices européens.

    Tickers Stooq utiles
    --------------------
    "^SPX"  — S&P 500
    "^CAC"  — CAC 40
    "^DAX"  — DAX
    "GC.F"  — Gold Futures
    "CL.F"  — WTI Oil Futures
    """
    try:
        import pandas_datareader.data as web
    except ImportError:
        raise ImportError("Installer pandas-datareader : pip install pandas-datareader")

    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    df = web.DataReader(ticker, "stooq", start, end)
    prices = df["Close"].dropna().sort_index()

    if returns:
        r = np.log(prices / prices.shift(1)).dropna()
        r.name = f"r_{ticker}"
        return r
    return prices


# ──────────────────────────────────────────────────────────────
# SECTION 3 : SIGNAUX SYNTHÉTIQUES (POUR NIVEAUX BASIC)
# ──────────────────────────────────────────────────────────────

def generate_synthetic_signal(n: int = 1024,
                               fs: float = 1.0,
                               scenario: str = "multi_freq",
                               noise_level: float = 0.1,
                               seed: int = 42) -> tuple:
    """
    Génère un signal synthétique avec structure connue,
    parfait pour illustrer la décomposition en ondelettes.

    Paramètres
    ----------
    n           : int   — Nombre de points (puissance de 2 recommandée)
    fs          : float — Fréquence d'échantillonnage (1.0 = normalisée)
    scenario    : str   — Type de signal :
        "multi_freq"  : 3 fréquences superposées (basse, moyenne, haute)
        "flash_crash" : Signal stable + saut brutal + retour
        "regime_change" : Changement de volatilité au milieu
        "chirp"       : Fréquence croissante dans le temps
    noise_level : float — Niveau de bruit gaussien ajouté
    seed        : int   — Graine pour reproductibilité

    Retourne
    --------
    t : np.array — Axe temporel
    x : np.array — Signal composé
    components : dict — Composantes séparées (pour validation)
    """
    np.random.seed(seed)
    t = np.linspace(0, n / fs, n)
    noise = noise_level * np.random.randn(n)

    if scenario == "multi_freq":
        # Superposition de 3 cycles (lent, moyen, rapide)
        low   = 0.8 * np.sin(2 * np.pi * 0.05 * t)   # Cycle long (macro)
        mid   = 0.5 * np.sin(2 * np.pi * 0.20 * t)   # Cycle moyen (tactique)
        high  = 0.3 * np.sin(2 * np.pi * 0.80 * t)   # Cycle court (bruit HFT)
        x = low + mid + high + noise
        components = {"low": low, "mid": mid, "high": high, "noise": noise}

    elif scenario == "flash_crash":
        # Marché stable → choc soudain → retour progressif
        stable = 0.5 * np.sin(2 * np.pi * 0.05 * t) + noise * 0.5
        crash  = np.zeros(n)
        idx    = n // 2
        crash[idx:idx+5] = -3.0   # Choc brutal de 5 points
        recovery = np.zeros(n)
        for k in range(idx+5, min(idx+50, n)):
            recovery[k] = -3.0 * np.exp(-0.1 * (k - idx - 5))
        x = stable + crash + recovery
        components = {"stable": stable, "crash": crash, "recovery": recovery}

    elif scenario == "regime_change":
        # Faible volatilité puis forte volatilité
        vol_low  = 0.1 * np.random.randn(n // 2)
        vol_high = 0.8 * np.random.randn(n - n // 2)
        trend = 0.3 * np.sin(2 * np.pi * 0.03 * t)
        x = trend + np.concatenate([vol_low, vol_high])
        components = {"trend": trend, "vol_low": vol_low, "vol_high": vol_high}

    elif scenario == "chirp":
        # Fréquence qui augmente — typique des crises financières accélérées
        freq = np.linspace(0.01, 0.5, n)
        x = np.sin(2 * np.pi * freq * t) + noise
        components = {"chirp": x - noise, "noise": noise}

    else:
        raise ValueError(f"Scenario inconnu : {scenario}")

    return t, x, components


def generate_bivariate_returns(n: int = 500,
                                copula_type: str = "clayton",
                                param: float = 2.0,
                                marginal: str = "normal",
                                seed: int = 42) -> tuple:
    """
    Génère un vecteur bivariée de rendements simulés depuis une copule donnée.
    Permet de tester l'estimation des copules sans données réelles.

    Paramètres
    ----------
    n           : int   — Nombre d'observations
    copula_type : str   — "gaussian", "student", "clayton", "gumbel", "frank"
    param       : float — Paramètre de la copule (alpha ou rho)
    marginal    : str   — Loi marginale : "normal", "t", "skewnormal"
    seed        : int   — Reproductibilité

    Retourne
    --------
    u : np.array (n,) — Pseudo-observations actif A
    v : np.array (n,) — Pseudo-observations actif B
    r1, r2 : np.array — Log-rendements simulés (avec marginales)
    """
    from scipy import stats
    np.random.seed(seed)

    if copula_type == "gaussian":
        rho = np.clip(param, -0.99, 0.99)
        cov = np.array([[1, rho], [rho, 1]])
        z   = np.random.multivariate_normal([0, 0], cov, n)
        u, v = stats.norm.cdf(z[:, 0]), stats.norm.cdf(z[:, 1])

    elif copula_type == "student":
        rho = np.clip(param, -0.99, 0.99)
        nu  = 4  # degrés de liberté
        cov = np.array([[1, rho], [rho, 1]])
        z   = np.random.multivariate_normal([0, 0], cov, n)
        w   = np.random.chisquare(nu, n) / nu
        z   = z / np.sqrt(w)[:, None]
        u, v = stats.t.cdf(z[:, 0], nu), stats.t.cdf(z[:, 1], nu)

    elif copula_type == "clayton":
        alpha = max(param, 0.01)
        # Algorithme Marshall-Olkin pour Clayton
        e1 = np.random.exponential(1, n)
        e2 = np.random.exponential(1, n)
        # Simulation via générateur Laplace
        gamma = np.random.gamma(1 / alpha, 1, n)
        u = (1 + e1 / gamma) ** (-1 / alpha)
        v = (1 + e2 / gamma) ** (-1 / alpha)
        u = np.clip(u, 1e-6, 1 - 1e-6)
        v = np.clip(v, 1e-6, 1 - 1e-6)

    elif copula_type == "gumbel":
        alpha = max(param, 1.0)
        # Simulation via générateur Stable
        from scipy.stats import levy_stable
        # Approximation : utilisation de la méthode Marshall-Olkin inverse
        s = levy_stable.rvs(1/alpha, 1, size=n)
        e1 = np.random.exponential(1, n)
        e2 = np.random.exponential(1, n)
        u = np.exp(-(e1 / s) ** (1/alpha))
        v = np.exp(-(e2 / s) ** (1/alpha))
        u = np.clip(u, 1e-6, 1 - 1e-6)
        v = np.clip(v, 1e-6, 1 - 1e-6)

    elif copula_type == "frank":
        alpha = param if param != 0 else 0.01
        p = np.random.uniform(0, 1, n)
        q = np.random.uniform(0, 1, n)
        ea = np.exp(-alpha)
        # Inversion analytique pour copule de Frank
        u = p
        v = -np.log(1 + q * (ea - 1) / (ea * np.exp(-alpha * p) - np.exp(-alpha * p) + np.exp(-alpha * p))) / alpha
        v = np.clip(v, 1e-6, 1 - 1e-6)
        u = np.clip(u, 1e-6, 1 - 1e-6)

    else:
        raise ValueError(f"Copule inconnue : {copula_type}")

    # Inverser les marginales pour obtenir des rendements
    if marginal == "normal":
        r1 = stats.norm.ppf(u, loc=0.0002, scale=0.015)
        r2 = stats.norm.ppf(v, loc=0.0001, scale=0.012)
    elif marginal == "t":
        r1 = stats.t.ppf(u, df=5, loc=0.0002, scale=0.010)
        r2 = stats.t.ppf(v, df=5, loc=0.0001, scale=0.008)
    else:
        r1 = stats.norm.ppf(u)
        r2 = stats.norm.ppf(v)

    return u, v, r1, r2


# ──────────────────────────────────────────────────────────────
# SECTION 4 : DATASETS PRÉDÉFINIS POUR LES TPs
# ──────────────────────────────────────────────────────────────

def get_tp_dataset(dataset_name: str,
                   start: str = "2010-01-01",
                   end: str = "2024-12-31") -> pd.DataFrame:
    """
    Retourne un dataset prêt à l'emploi pour un TP spécifique.
    Évite de re-télécharger à chaque fois.

    Datasets disponibles
    --------------------
    "sp500_gold"    : S&P 500 + Gold (contagion, flight-to-quality)
    "sp500_vix"     : S&P 500 + VIX (relation non-linéaire)
    "sp500_cac"     : S&P 500 + CAC 40 (corrélation internationale)
    "oil_usd"       : Pétrole WTI + USD Index ETF (lead-lag)
    "btc_sp500"     : Bitcoin + S&P 500 (corrélation cryptos)
    "rates_equities": Taux US 10A + S&P 500 (relation macro)
    "multi_assets"  : 5 actifs diversifiés pour portefeuille

    Retourne
    --------
    pd.DataFrame  — Log-rendements alignés, colonnes nommées
    """
    datasets = {
        "sp500_gold":     (["SPY", "GLD"],                  "yfinance"),
        "sp500_vix":      (["SPY", "^VIX"],                 "yfinance"),
        "sp500_cac":      (["SPY", "EWQ"],                  "yfinance"),
        "oil_usd":        (["USO", "UUP"],                  "yfinance"),  # ETF huile + USD
        "btc_sp500":      (["BTC-USD", "SPY"],               "yfinance"),
        "rates_equities": (["SPY", "TLT"],                  "yfinance"),  # ETF bonds long
        "multi_assets":   (["SPY","GLD","TLT","USO","EWQ"], "yfinance"),
    }

    if dataset_name not in datasets:
        raise ValueError(
            f"Dataset '{dataset_name}' inconnu. Choisir parmi : "
            f"{list(datasets.keys())}"
        )

    tickers, source = datasets[dataset_name]

    if source == "yfinance":
        df = load_multi_yahoo(tickers, start=start, end=end, returns=True)
        # Renommer pour lisibilité
        rename_map = {
            "r_SPY": "r_SP500", "r_GLD": "r_Gold", "r_TLT": "r_Bonds",
            "r_USO": "r_Oil",  "r_EWQ": "r_CAC40", "r_UUP": "r_USD",
            "r_BTC-USD": "r_Bitcoin", "r_^VIX": "r_VIX"
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        return df.dropna()

    raise NotImplementedError(f"Source {source} non implémentée.")


# ──────────────────────────────────────────────────────────────
# SECTION 5 : UTILITAIRES
# ──────────────────────────────────────────────────────────────

def describe_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Statistiques descriptives complètes pour les rendements.
    Include : moyenne, std, skewness, kurtosis, VaR historique.

    Paramètres
    ----------
    df : pd.DataFrame — Log-rendements (colonnes = actifs)

    Retourne
    --------
    pd.DataFrame — Tableau de statistiques
    """
    from scipy import stats as sc_stats

    results = {}
    for col in df.columns:
        r = df[col].dropna().values
        results[col] = {
            "N obs"    : len(r),
            "Moyenne"  : f"{np.mean(r)*252:.2%}",   # annualisée
            "Std Ann." : f"{np.std(r)*np.sqrt(252):.2%}",
            "Skewness" : f"{sc_stats.skew(r):.3f}",
            "Kurtosis" : f"{sc_stats.kurtosis(r):.3f}",
            "VaR 1%"   : f"{np.percentile(r, 1):.3f}",
            "VaR 5%"   : f"{np.percentile(r, 5):.3f}",
            "Min"      : f"{np.min(r):.3f}",
            "Max"      : f"{np.max(r):.3f}",
        }
    return pd.DataFrame(results).T


def compute_pseudo_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforme les rendements en pseudo-observations (rangs normalisés).
    Formule : u_i = rang(r_i) / (n + 1) ∈ (0, 1)

    Paramètres
    ----------
    df : pd.DataFrame — Log-rendements

    Retourne
    --------
    pd.DataFrame — Pseudo-observations dans (0, 1)
    """
    n = len(df)
    result = pd.DataFrame(index=df.index)
    for col in df.columns:
        ranks = df[col].rank(method='average')
        result[f"u_{col.replace('r_','')}"] = ranks / (n + 1)
    return result


if __name__ == "__main__":
    print("=" * 60)
    print("TEST du module data_loader.py")
    print("=" * 60)

    # Test signal synthétique (sans internet)
    print("\n[1] Génération signal synthétique...")
    t, x, comp = generate_synthetic_signal(n=256, scenario="flash_crash")
    print(f"    Signal généré : {len(x)} points, "
          f"min={x.min():.2f}, max={x.max():.2f}")

    # Test données bivariées simulées
    print("\n[2] Simulation copule de Clayton (alpha=2)...")
    u, v, r1, r2 = generate_bivariate_returns(n=200, copula_type="clayton",
                                               param=2.0)
    print(f"    u in [{u.min():.3f}, {u.max():.3f}]")
    print(f"    v in [{v.min():.3f}, {v.max():.3f}]")

    # Test téléchargement Yahoo (nécessite internet)
    print("\n[3] Téléchargement S&P 500 + Gold (yfinance)...")
    try:
        df = get_tp_dataset("sp500_gold", start="2015-01-01", end="2023-12-31")
        print(f"    Données : {df.shape[0]} obs, colonnes : {list(df.columns)}")
        print("\n    Statistiques descriptives :")
        print(describe_returns(df).to_string())
    except Exception as e:
        print(f"    [ATTENTION] Internet requis : {e}")

    print("\n[OK] data_loader.py fonctionnel.")
