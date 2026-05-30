# Travaux Pratiques Python — Formation Ondelettes & Copules
## Structure des fichiers

```
TP_Python/
├── README.md                   # Ce fichier
├── requirements.txt            # Dépendances à installer
│
├── utils/
│   ├── data_loader.py          # Téléchargement données gratuites (yfinance, stooq, FRED)
│   └── plot_helpers.py         # Fonctions graphiques réutilisables
│
├── TP1_ondelettes/
│   ├── tp1_niveau1_basic.py    # DWT de base, décomposition d'un signal
│   ├── tp1_niveau2_finance.py  # MRA sur données boursières réelles
│   └── tp1_niveau3_avance.py   # WTC cohérence et phase (Morlet)
│
├── TP2_copules/
│   ├── tp2_niveau1_basic.py    # Simulation et visualisation copules
│   ├── tp2_niveau2_estimation.py # Estimation IFM, AIC/BIC sur données réelles
│   └── tp2_niveau3_avance.py   # DCC-Copula time-varying, VaR copule
│
├── TP3_hybride/
│   └── tp3_wavelet_copula.py   # Pipeline complet MODWT + Copule par niveau
│
└── run_all_tp.py               # Script principal — appelle toutes les fonctions
```

## Installation

```bash
pip install -r requirements.txt
```

## Données utilisées (100% gratuites)
- **yfinance** : S&P 500, CAC 40, Gold, Pétrole, Bitcoin (Yahoo Finance)
- **pandas-datareader** : FRED (taux FED, VIX), Stooq
- Données synthétiques pour les niveaux de base

## Exécution
```bash
# Lancer un TP spécifique
python TP1_ondelettes/tp1_niveau1_basic.py

# Lancer tous les TPs séquentiellement
python run_all_tp.py
```

## Niveaux de difficulté
- **Niveau 1 (Basic)** : Signal synthétique, visualisation, intuition
- **Niveau 2 (Intermédiaire)** : Données réelles, modèles standard
- **Niveau 3 (Avancé)** : Modèles de recherche, publication-ready
