# Formation Ondelettes & Copules — Travaux Pratiques R 🚀

Ce dossier contient l'ensemble des travaux pratiques (TPs) traduits en R, optimisés pour la pédagogie doctorale en finance quantitative.

Le flux de travail suit une approche **"Problème d'abord, outil ensuite"**, en allant des concepts fondamentaux (niveau 1) vers des applications empiriques publiables (niveau 3).

---

## 🛠️ Installation et Dépendances

Les scripts ont été pensés pour être exécutables localement et utilisent des API gratuites (`quantmod` pour Yahoo Finance et FRED).

Avant de commencer, installez tous les packages nécessaires (à exécuter une seule fois) :
```R
source("packages.R")
```

**Packages clés utilisés :**
*   `wavelets` : Pour la DWT et la MODWT.
*   `copula` : Pour la simulation, l'estimation (MLE/IFM) des familles fondamentales.
*   `quantmod` : Pour la récupération automatisée des données financières réelles.

---

## 📂 Architecture des Modules

### `utils/` (Données et Utilitaires)
*   **`data_loader.R`** : Cœur du système de données. Génère des signaux synthétiques pour la théorie et télécharge des rendements réels (S&P500, Gold, Crypto) pour l'empirique.

### `TP1_ondelettes/`
*   **`tp1_niveau1_basic.R`** : DWT sur signal synthétique. Pourquoi l'ondelette bat Fourier sur les données non-stationnaires (Flash Crash). Reconstruction MRA parfaite.
*   **`tp1_niveau2_finance.R`** : MODWT sur données réelles. Analyse de la variance par horizon, Hedge ratio multi-échelle et détection d'énergie d'ondelette pour marquer les régimes de crise.

### `TP2_copules/`
*   **`tp2_niveau1_basic.R`** : Le passage de la marginale à l'espace des rangs (la copule pure). Visualisation de la dépendance de queue (Gaussienne vs Student vs Clayton vs Gumbel).
*   **`tp2_niveau2_estimation.R`** : La méthode IFM (Inference Functions for Margins). Estimation MLE sur séries réelles et sélection du meilleur modèle par AIC/BIC.
*   **`tp2_niveau3_avance.R`** : VaR Copule vs VaR Gaussienne. Mise en place d'un modèle DCC-Copula simplifié via fenêtre glissante (rolling window) pour observer $\alpha_t$ durant les krachs.

### `TP3_hybride/`
*   **`tp3_wavelet_copula.R`** : **Niveau Recherche**. Croisement des deux mondes. Estimation d'une copule pour chaque niveau de décomposition d'ondelette pour observer comment la contagion (probabilité de double krach $\lambda_L$) varie selon l'horizon de placement.

---

## 🚀 Comment lancer les TPs

Un script maître avec menu interactif a été conçu pour un lancement fluide. Il ne dépasse pas les quotas car l'exécution se fait à la demande :

```R
# Depuis la console R ou RStudio
source("run_all_tp.R")
menu_interactif()
```

*(Vous pouvez également `source` chaque fichier individuellement et appeler sa fonction `run_tpX_niveauY()` pour examiner le code étape par étape).*
