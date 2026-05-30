# ================================================================
# packages.R
# Installation de tous les packages R nécessaires pour les TPs
# Exécuter UNE SEULE FOIS : source("packages.R")
# ================================================================

pkgs <- c(
  # --- Données financières gratuites ---
  "quantmod",          # Yahoo Finance, FRED, Oanda
  "tidyquant",         # Interface tidy pour quantmod
  "PerformanceAnalytics",

  # --- Manipulation données ---
  "dplyr", "tidyr", "lubridate", "zoo", "xts",

  # --- Ondelettes ---
  "wavelets",          # DWT, MODWT (Daubechies, Haar, sym8...)
  "WaveletComp",       # CWT Morlet, WTC, cohérence, flèches de phase
  "biwavelet",         # WTC bivariée, PWC, flèches de phase avancées (TP1 N3, TP4)
  "fields",            # Pour la palette de couleurs (tim.colors)

  # --- Copules ---
  "copula",            # Gaussienne, Student-t, Clayton, Gumbel, Frank
  "VineCopula",        # Vine copulas, sélection automatique
  "CDVine",            # C-Vine et D-Vine (si disponible)

  # --- Modèles GARCH (marginales) ---
  "rugarch",           # GARCH, EGARCH, APARCH
  "rmgarch",           # DCC-GARCH multivarié

  # --- Tests statistiques ---
  "tseries",           # ADF, KPSS, Box-Ljung
  "FinTS",             # ARCH-LM test
  "nortest",           # Jarque-Bera, Kolmogorov-Smirnov

  # --- Visualisation ---
  "ggplot2",
  "gridExtra",
  "ggridges",
  "RColorBrewer",
  "viridis",
  "patchwork",          # Assemblage de graphiques ggplot2

  # --- Deep Learning (TP5) ---
  "keras"              # LSTM (nécessite reticulate et environnement Python/TensorFlow)
)

# Installation des packages manquants uniquement
new_pkgs <- pkgs[!(pkgs %in% installed.packages()[,"Package"])]
if (length(new_pkgs) > 0) {
  cat("Installation de", length(new_pkgs), "package(s)...\n")
  install.packages(new_pkgs, repos = "https://cran.r-project.org",
                   dependencies = TRUE)
} else {
  cat("Tous les packages sont déjà installés.\n")
}

# Vérification
cat("\n=== Rapport de packages ===\n")
for (p in pkgs) {
  status <- ifelse(p %in% installed.packages()[,"Package"], "OK", "MANQUANT")
  cat(sprintf("  [%s] %s\n", status, p))
}
