# Plan d'implémentation : Masterclass Avancée (Protocole Académique)

Suite à vos retours d'expert en traitement du signal, ce plan détaille la refonte complète du TP magistral pour respecter rigoureusement le flux de travail d'une analyse économétrique et fréquentielle de bout en bout. Nous allons créer le fichier `mclass_magistral_advanced.py` dans le dossier `TP4_masterclass`.

## User Review Required

> [!IMPORTANT]
> **Validation du Protocole Statistique**
> Pour l'étape 3 (Stationnarité), je prévois d'utiliser le test **Augmented Dickey-Fuller (ADF)** (via `statsmodels`).
> Pour l'étape 7 (Copules), je prévois de générer graphiquement les **contours bivariés** des copules ajustées sur les résidus d'ondelettes pour visualiser la structure de dépendance.
> Ces choix statistiques correspondent-ils bien à l'attente de vos étudiants en cycle supérieur ?

## Proposed Changes

### [NEW] `TP4_masterclass/mclass_magistral_advanced.py`
Le script sera structuré en 7 blocs distincts et séquentiels, chacun affichant les résultats numériques dans la console et générant les graphiques correspondants :

1. **Step 1: Download Series**
   - Importation des prix de clôture depuis `yfinance` (Gold, Oil, EURUSD, Google, Amazon).
   - Calcul des log-rendements continus.
   
2. **Step 2: Présentation Graphique**
   - Tracé des séries de prix originaux (normalisés pour comparaison) et des séries de log-rendements pour mettre en évidence les clusters de volatilité temporels.

3. **Step 3: Stationnarité et Stabilité**
   - Exécution du test de racine unitaire **ADF (Augmented Dickey-Fuller)** sur chaque série de rendements.
   - Affichage de la p-value et de la statistique de test pour prouver le rejet de l'hypothèse nulle (série I(0)).

4. **Step 4: Modélisation ARCH/GARCH**
   - Ajustement d'un modèle GARCH(1,1) (via `arch`) sur les rendements.
   - Tracé graphique de la **volatilité conditionnelle** estimée superposée aux rendements absolus.
   - Extraction des résidus standardisés (séries blanchies de l'hétéroscédasticité).

5. **Step 5: Modélisation MODWT (Multi-Resolution Analysis)**
   - Décomposition des résidus standardisés via MODWT (Maximal Overlap Discrete Wavelet Transform) avec l'ondelette de Daubechies ou Symlet.
   - **Graphique MRA (Multiresolution Analysis)** : affichage superposé du signal original et de ses composantes temporelles (D1, D2, D3, D4, A4).

6. **Step 6: Modélisation WTC (Wavelet Coherence)**
   - Application de la WTC bivariée (via `pycwt`) entre des couples spécifiques (ex: Résidus GARCH d'Or et Pétrole).
   - Graphique de la Heatmap de cohérence avec Cône d'Influence (COI) et vecteurs de phase (flèches).

7. **Step 7: Modélisation Copules**
   - Calcul des pseudo-observations (rangs empiriques) sur les composantes ondelettes extraites (ex: D2 vs D2).
   - Estimation MLE des paramètres des copules (Gaussienne, Clayton).
   - **Graphique** : Tracé des scatter plots bivariés et des courbes de contour de densité pour analyser visuellement la dépendance asymétrique.

### [MODIFY] `run_all_tp.py`
- Mise à jour de l'option 9 du menu pour exécuter ce nouveau fichier `mclass_magistral_advanced.py` à la place de l'ancien brouillon.

## Verification Plan
1. **Tests statistiques** : Vérifier que le script `statsmodels` s'exécute correctement et affiche des résultats ADF lisibles dans le terminal.
2. **Robustesse graphique** : S'assurer que le script produit bien 6 fenêtres/figures graphiques distinctes, correspondant à chaque étape visuelle de la méthodologie.
