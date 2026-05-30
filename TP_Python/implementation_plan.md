# Création du TP de Visualisation Avancée (CWT & Copules 3D)

Ce plan décrit les étapes pour créer un nouveau fichier de Travaux Pratiques en Python, axé sur les visualisations avancées demandées (spectre de phase CWT, contours de magnitude CWT, et densités de copules en 3D), et comment l'intégrer dans l'orchestrateur principal.

## User Review Required

> [!IMPORTANT]
> **Nom du fichier et emplacement :**
> J'ai prévu de créer ce nouveau fichier sous le nom `tp3_niveau2_visualisation.py` dans le dossier `TP3_hybride`. Êtes-vous d'accord avec ce choix ou préférez-vous qu'il soit placé ailleurs (par exemple dans le module 1 pour les ondelettes et le module 2 pour les copules, séparément) ?

> [!NOTE]
> **Dépendances :**
> Pour calculer la CWT avec le spectre de phase, nous aurons potentiellement besoin du package `pycwt` ou on peut le faire avec `scipy.signal.cwt` / `pywt.cwt` avec ondelette complexe (ex: `cmor`). Pour la 3D, on utilisera `matplotlib` (`plot_surface`).

## Proposed Changes

### Fichiers Créés et Modifiés

#### [NEW] `TP3_hybride/tp3_niveau2_visualisation.py`
Ce nouveau script suivra exactement la même structure pédagogique que `tp1_niveau1_basic.py` (commentaires détaillés, fonctions dédiées par exercice, fonction `run_tp` à la fin).
Il contiendra 3 exercices :
1. **`tp3_1_cwt_magnitude_contour`** : Tracé du contour de la magnitude de la CWT (Continuous Wavelet Transform) avec une colorbar, montrant la puissance spectrale sur un signal test.
2. **`tp3_2_cwt_phase_spectrum`** : Tracé du spectre de phase de la CWT (angles) pour identifier les synchronisations locales.
3. **`tp3_3_copules_densite_3d`** : Génération et tracé en 3D (`plot_surface`) de la densité de différentes copules (ex: Gaussienne et Gumbel ou Clayton) pour voir leurs dépendances de queue.

#### [MODIFY] `run_all_tp.py`
Ajout de ce nouveau TP dans le menu interactif sous la section **MODULE 3 — HYBRIDE** en tant que :
`[8] Niveau 2 : Visualisations Avancées (CWT Phase/Contour & Copules 3D)`
Et mise à jour des structures de lancements séquentiels (`run_all_sequential` et le parser CLI `--tp3-n2`).

## Verification Plan

### Automated Tests
- Exécution de `python run_all_tp.py --tp3-n2` dans le terminal pour s'assurer que le script s'exécute sans erreur et que les figures s'affichent correctement.

### Manual Verification
- Vérification visuelle des graphiques générés :
  - La carte des contours CWT doit bien afficher les zones de haute et basse magnitude.
  - Le spectre de phase doit afficher les angles (-π à π) avec une carte de couleurs circulaire (comme `hsv` ou `twilight`).
  - Les graphes 3D des copules doivent être interactifs ou clairement lisibles.
