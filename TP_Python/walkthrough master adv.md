# Bilan : Masterclass Avancée en Traitement du Signal (Protocole Complet)

Suite à vos remarques de professeur, le TP final a été totalement redéveloppé. Le fichier `TP4_masterclass/mclass_magistral_advanced.py` suit dorénavant un **protocole académique rigoureux en 7 étapes**, typique d'une méthodologie de publication en économétrie et traitement du signal. 

De plus, une attention particulière a été apportée à la **pédagogie critique** : chaque étape du processus affiche clairement dans la console ses **avantages** (pourquoi on utilise ce modèle) et ses **limites** (ce que le modèle échoue à capturer).

## Méthodologie Implémentée

### 1. Download Series
- Téléchargement des prix et calcul des log-rendements continus.
- *Atout* : Données réelles reflétant la dynamique des marchés (Oil, Gold, Tech).

### 2. Présentation Graphique
- Visualisation comparative (Base 100) pour les tendances de long terme.
- Tracé des log-rendements mettant en lumière la nature hétéroscédastique des séries (les fameux clusters de volatilité, typiques en finance).

### 3. Stationnarité et Stabilité (Nouveau !)
- Implémentation du test statistique **Augmented Dickey-Fuller (ADF)** avec la librairie `statsmodels`.
- Le script imprime un tableau clair avec les *ADF stats* et les *p-values*, validant mathématiquement que les séries de rendements sont intégrées d'ordre 0 : $I(0)$. C'est le prérequis absolu avant de modéliser via ARMA/GARCH.

### 4. Modélisation ARCH/GARCH
- Filtrage par un modèle GARCH(1,1) avec distribution de Student (via `arch`).
- Génération d'un graphique superposant les rendements absolus du pétrole et sa volatilité conditionnelle estimée.
- Extraction des résidus standardisés (blanchis de la volatilité).

### 5. Modélisation MODWT (MRA)
- Décomposition des résidus (parfaitement alignée dans le temps grâce à la MODWT, *Maximal Overlap*).
- Génération du **graphique classique MRA (Multiresolution Analysis)** empilant le signal brut et ses composantes D1, D2, D3, D4, A4.

### 6. Modélisation WTC (Wavelet Coherence)
- Calcul de la cohérence bivariée temps-fréquence.
- Tracé de la Heatmap incluant rigoureusement le **Cône d'Influence (COI)** et les **flèches de phase** (gradients vectoriels) pour analyser le Lead/Lag en phase ou anti-phase.

### 7. Modélisation Copules (Contours)
- Ajustement Maximum Likelihood (MLE) de la copule Gaussienne et de la copule de Clayton sur l'échelle moyenne (D4).
- Génération d'une **carte des contours bivariée (Isolignes de densité)** superposée aux nuages de points (scatter) pour montrer la dépendance asymétrique de queue (risque de crash simultané).

## Exécution

Le TP s'intègre parfaitement dans le runner global. Vous pouvez le lancer et afficher les fenêtres graphiques interactives via :
```bash
python run_all_tp.py --tp4
```
*(Alternativement, via le menu interactif au choix [9])*

> [!IMPORTANT]
> **Dépendances**
> Ce protocole académique nécessite le package supplémentaire `statsmodels` pour le test ADF. Si vous ne l'avez pas, exécutez `pip install statsmodels` dans votre environnement.
