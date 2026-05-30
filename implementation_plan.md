# Translation of Python Analytics to MATLAB

Ce plan décrit l'implémentation d'une nouvelle suite de Travaux Pratiques en MATLAB (`TP_Matlab`), reproduisant rigoureusement l'approche pédagogique des versions Python et R existantes.

## User Review Required

> [!IMPORTANT]
> La création de cet environnement MATLAB nécessite l'utilisation de plusieurs toolboxes spécifiques. Le code utilisera les fonctions natives de ces toolboxes pour assurer les meilleures performances et la fiabilité des résultats.

Veuillez confirmer que les étudiants/utilisateurs auront accès aux Toolboxes MATLAB suivantes (incluses dans la plupart des licences académiques) :
1. **Statistics and Machine Learning Toolbox** (pour les copules : `copularnd`, `copulapdf`, `copulafit`)
2. **Wavelet Toolbox** (pour les ondelettes : `modwt`, `mra`, `wcoherence`, `cwt`)
3. **Econometrics Toolbox** (pour la modélisation GARCH : `garch`, `estimate`, tests ADF)
4. **Datafeed Toolbox** (recommandé, mais une fonction de téléchargement via l'API REST Yahoo Finance sera implémentée pour éviter une dépendance stricte).

## Proposed Changes

L'architecture reproduira exactement la structure existante avec des scripts MATLAB (`.m`).

### Structure Globale
Création du dossier `TP_Matlab` et des sous-dossiers correspondants.

#### [NEW] `TP_Matlab/run_all_tp.m`
Script principal de lancement avec un menu interactif (similaire à `run_all_tp.R` / `.py`).

#### [NEW] `TP_Matlab/check_toolboxes.m`
Un script utilitaire pour vérifier la présence des toolboxes nécessaires avant l'exécution.

---

### Module 1: Ondelettes (Wavelet Toolbox)

#### [NEW] `TP_Matlab/TP1_ondelettes/tp1_niveau1_basic.m`
Décomposition DWT sur signal synthétique (équivalent de `pywt.wavedec`).

#### [NEW] `TP_Matlab/TP1_ondelettes/tp1_niveau2_finance.m`
Analyse multirésolution (MODWT) sur données financières.

#### [NEW] `TP_Matlab/TP1_ondelettes/tp1_niveau3_wtc.m`
Cohérence d'ondelettes (WTC) et cohérence partielle (PWC) en utilisant `wcoherence`.

---

### Module 2: Copules (Statistics Toolbox)

#### [NEW] `TP_Matlab/TP2_copules/tp2_niveau1_basic.m`
Simulation de copules (Gaussienne, Student, Clayton, Gumbel, Frank) et visualisation.

#### [NEW] `TP_Matlab/TP2_copules/tp2_niveau2_estimation.m`
Estimation MLE via `copulafit` et sélection de modèles par AIC/BIC.

#### [NEW] `TP_Matlab/TP2_copules/tp2_niveau3_avance.m`
VaR Monte Carlo par copule vs Gaussienne, et modélisation de copule dynamique (DCC rolling).

---

### Module 3: Hybride (Wavelet + Copules)

#### [NEW] `TP_Matlab/TP3_hybride/tp3_wavelet_copula.m`
Le pipeline complet : décomposition MODWT puis estimation de copules sur les différentes échelles de temps.

#### [NEW] `TP_Matlab/TP3_hybride/tp3_niveau2_visualisation.m`
Visualisations avancées : scalogrammes CWT (`cwt`) et densités de copules en 3D (`surf` / `mesh`).

---

### Module 4: Masterclass (Econometrics + Wavelet + Statistics)

#### [NEW] `TP_Matlab/TP4_masterclass/mclass_magistral_advanced.m`
Le protocole académique complet en 7 étapes :
1. Téléchargement des données (Yahoo Finance REST API via `webread`).
2. Graphiques des séries.
3. Stationnarité (`adftest`).
4. Filtrage GARCH(1,1).
5. MODWT / MRA.
6. Wavelet Coherence.
7. Ajustement de Copules.

---

### Utilitaires

#### [NEW] `TP_Matlab/utils/data_loader.m`
Fonctions pour télécharger les données financières depuis Yahoo Finance (sans nécessiter Datafeed Toolbox de manière stricte, en utilisant `webread` sur l'URL de téléchargement historique de Yahoo), et pour générer les signaux synthétiques.

#### [NEW] `TP_Matlab/utils/compute_pseudo_obs.m`
Fonction `tiedrank` normalisée pour calculer les rangs empiriques $u_i \in (0,1)$.

## Verification Plan

### Automated/Manual Testing
1. Exécuter `check_toolboxes.m` pour s'assurer que l'environnement MATLAB est prêt.
2. Lancer `run_all_tp.m` séquentiellement pour vérifier qu'aucune erreur de syntaxe n'apparaît dans aucun des modules.
3. Comparer visuellement les figures générées (scalogrammes, graphiques 3D des copules, cônes d'influence WTC) avec les résultats obtenus via Python et R.
