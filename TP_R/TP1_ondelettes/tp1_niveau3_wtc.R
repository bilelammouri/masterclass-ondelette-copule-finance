# ================================================================
# TP1_ondelettes/tp1_niveau3_wtc.R
# NIVEAU 3 — AVANCÉ : Wavelet Coherence (WTC) et Partial Wavelet Coherence (PWC)
#
# Objectifs pédagogiques :
#   1. Mesurer le co-mouvement entre deux séries dans l'espace temps-fréquence
#   2. Interpréter le cône d'influence (COI) et les flèches de phase (Lead/Lag)
#   3. Calculer la cohérence partielle par ondelettes (PWC) pour isoler
#      la relation pure entre Y et X1 en contrôlant l'effet de X2
#
# Package clé : biwavelet (équivalent R de pycwt)
# Installation : install.packages("biwavelet")
# ================================================================

suppressPackageStartupMessages({
  library(biwavelet)
  library(fields)
})

set.seed(42)


# ─────────────────────────────────────────────────────────────
# OUTILS — Génération des signaux synthétiques
# ─────────────────────────────────────────────────────────────

#' Génère deux signaux couplés avec déphasage (test Lead/Lag)
#' @param n integer — Nombre de points
#' @return list(t, y1, y2)
generate_coupled_signals <- function(n = 512) {
  t  <- seq(0, 10, length.out = n)
  y1 <- sin(2 * pi * 1.5 * t) + sin(2 * pi * 3.0 * t) + rnorm(n, 0, 0.5)
  y2 <- sin(2 * pi * 1.5 * t - pi/4) + cos(2 * pi * 3.0 * t) + rnorm(n, 0, 0.5)
  list(t = t, y1 = y1, y2 = y2)
}

#' Génère Y, X1, X2 où X2 provoque une corrélation fallacieuse entre Y et X1
#' @param n integer — Nombre de points
#' @return list(t, y, x1, x2)
generate_partial_signals <- function(n = 512) {
  t  <- seq(0, 10, length.out = n)
  x2 <- sin(2 * pi * 2.0 * t) + rnorm(n, 0, 0.2)
  x1 <- 0.8 * x2 + rnorm(n, 0, 0.5)
  y  <- -0.6 * x2 + rnorm(n, 0, 0.5)
  list(t = t, y = y, x1 = x1, x2 = x2)
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — Wavelet Coherence Bivariée (Basic)
# ─────────────────────────────────────────────────────────────

#' Calcule la WTC basique et affiche la heatmap de cohérence R²
#'
#' @param save_fig logical  — Sauvegarder en PNG
#' @param figname  character — Nom du fichier de sortie
tp1_1_bivariate_wtc_basic <- function(save_fig = FALSE,
                                       figname  = "tp1_n3_ex1_wtc_basic.png") {
  cat("\n[EXERCICE 1] Wavelet Coherence Bivariée (Basic)\n")

  sigs <- generate_coupled_signals()
  t  <- sigs$t
  y1 <- (sigs$y1 - mean(sigs$y1)) / sd(sigs$y1)
  y2 <- (sigs$y2 - mean(sigs$y2)) / sd(sigs$y2)

  # biwavelet::wt / wtc attendent une matrice [time, value]
  d1 <- cbind(t, y1)
  d2 <- cbind(t, y2)

  cat("  Calcul WTC (peut prendre quelques secondes)...\n")
  wtc_res <- wtc(d1, d2, nrands = 0)   # nrands=0 : pas de test de signif. (rapide)

  if (save_fig) png(figname, width = 900, height = 700, res = 120)

  # Graphique biwavelet intégré
  par(oma = c(0, 0, 2, 1), mar = c(4, 4, 2, 1))
  plot(wtc_res,
       type      = "power.corr",   # cohérence R² (0 à 1)
       plot.cb   = TRUE,
       plot.phase = FALSE,
       main      = "Heatmap de Cohérence (R²) — Pas de flèches",
       xlab      = "Temps",
       ylab      = "Période (log2)")
  mtext("Wavelet Coherence (WTC) — Basique", outer = TRUE, cex = 1.2, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n  => Interprétation :\n")
  cat("     Rouge intense = forte cohérence (R² proche de 1)\n")
  cat("     Bleu          = faible cohérence\n")
  cat("     Ligne pointillée = Cône d'Influence (COI)\n")

  invisible(wtc_res)
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — WTC Avancée avec Flèches de Phase et COI
# ─────────────────────────────────────────────────────────────

#' Wavelet Coherence avec flèches de phase et cône d'influence
#'
#' @param save_fig logical
#' @param figname  character
tp1_2_bivariate_wtc_advanced <- function(save_fig = FALSE,
                                          figname  = "tp1_n3_ex2_wtc_advanced.png") {
  cat("\n[EXERCICE 2] Wavelet Coherence Bivariée (Avancée : Phase & COI)\n")

  sigs <- generate_coupled_signals()
  t  <- sigs$t
  y1 <- (sigs$y1 - mean(sigs$y1)) / sd(sigs$y1)
  y2 <- (sigs$y2 - mean(sigs$y2)) / sd(sigs$y2)

  d1 <- cbind(t, y1)
  d2 <- cbind(t, y2)

  cat("  Calcul WTC avec flèches de phase...\n")
  wtc_res <- wtc(d1, d2, nrands = 0)

  if (save_fig) png(figname, width = 1000, height = 700, res = 120)

  par(oma = c(0, 0, 2, 1), mar = c(4, 4, 2, 1))
  plot(wtc_res,
       type       = "power.corr",
       plot.cb    = TRUE,
       plot.phase = TRUE,        # Active les flèches de phase !
       lty.coi    = 1,
       col.coi    = "white",
       lwd.coi    = 2,
       arrow.lwd  = 0.03,
       arrow.len  = 0.06,
       arrow.cutoff = 0.5,       # Ne tracé flèches que si R² > 0.5
       main       = "WTC avec Flèches de Phase et COI",
       xlab       = "Temps",
       ylab       = "Période (log2)")
  mtext("WTC Avancée : Phase & Cône d'Influence (COI)",
        outer = TRUE, cex = 1.2, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n  => Interprétation des flèches de phase :\n")
  cat("     → (droite)  : En phase (corrélation positive)\n")
  cat("     ← (gauche)  : Anti-phase (corrélation négative)\n")
  cat("     ↓ (bas)     : Y1 en avance sur Y2 (Y1 lead Y2)\n")
  cat("     ↑ (haut)    : Y2 en avance sur Y1 (Y2 lead Y1)\n")
  cat("     Zone hachurée = effet de bord (COI) — résultats non fiables\n")

  invisible(wtc_res)
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 3 — Partial Wavelet Coherence (PWC)
# ─────────────────────────────────────────────────────────────

#' Partial Wavelet Coherence : R²(Y, X1 | X2)
#'
#' Formule simplifiée (approche pédagogique) :
#'   PWC² = |R_yx1 - R_yx2 * R_x1x2|² / [(1-R_yx2²)(1-R_x1x2²)]
#'
#' @param save_fig logical
#' @param figname  character
tp1_3_partial_wtc <- function(save_fig = FALSE,
                               figname  = "tp1_n3_ex3_pwc.png") {
  cat("\n[EXERCICE 3] Partial Wavelet Coherence (PWC)\n")

  sigs <- generate_partial_signals()
  t  <- sigs$t
  y  <- (sigs$y  - mean(sigs$y))  / sd(sigs$y)
  x1 <- (sigs$x1 - mean(sigs$x1)) / sd(sigs$x1)
  x2 <- (sigs$x2 - mean(sigs$x2)) / sd(sigs$x2)

  dy  <- cbind(t, y)
  dx1 <- cbind(t, x1)
  dx2 <- cbind(t, x2)

  cat("  Calcul des cohérences bivariées WTC...\n")
  wtc_yx1  <- wtc(dy,  dx1, nrands = 0)
  wtc_yx2  <- wtc(dy,  dx2, nrands = 0)
  wtc_x1x2 <- wtc(dx1, dx2, nrands = 0)

  # Extraire R² (cohérence)
  R2_yx1  <- wtc_yx1$rsq
  R2_yx2  <- wtc_yx2$rsq
  R2_x1x2 <- wtc_x1x2$rsq

  # Formule de la PWC simplifiée sur les modules R²
  num <- (sqrt(pmax(R2_yx1, 0)) - sqrt(pmax(R2_yx2, 0)) * sqrt(pmax(R2_x1x2, 0)))^2
  den <- pmax((1 - R2_yx2) * (1 - R2_x1x2), 1e-5)
  PWC <- pmin(pmax(num / den, 0), 1)

  # Utilise les axes de wtc_yx1 comme référence
  t_axis  <- wtc_yx1$t
  per_log <- log2(wtc_yx1$period)
  coi_log <- log2(wtc_yx1$coi)

  if (save_fig) png(figname, width = 1400, height = 600, res = 120)

  par(mfrow = c(1, 2), mar = c(4, 4, 3, 4), oma = c(0, 0, 3, 0))

  # WTC apparente (Y vs X1)
  plot(wtc_yx1, type = "power.corr", plot.cb = TRUE, plot.phase = FALSE,
       main  = "WTC Bivariée (Y vs X1) — Apparente",
       xlab  = "Temps", ylab = "Période (log2)")

  # PWC partielle (Y vs X1 | X2)
  # On affiche manuellement la matrice PWC
  image(x    = t_axis,
        y    = per_log,
        z    = t(PWC),
        zlim = c(0, 1),
        col  = tim.colors(64),
        xlab = "Temps",
        ylab = "Période (log2)",
        main = "PWC Partielle (Y vs X1 | X2) — Isolée")
  # COI
  lines(t_axis, coi_log, lty = 2, lwd = 2)

  mtext("Comparaison WTC vs PWC — Isoler l'effet de X2",
        outer = TRUE, font = 2, cex = 1.1)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n  => Conclusion PWC :\n")
  cat("     La forte corrélation apparente entre Y et X1 (premier graphique)\n")
  cat("     disparaît dans le graphique PWC une fois l'influence de X2 retirée.\n")
  cat("     C'était une corrélation fallacieuse (Spurious Correlation).\n")

  invisible(list(R2_yx1 = R2_yx1, PWC = PWC))
}


# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────

#' Lance tous les exercices du Niveau 3 (WTC & PWC)
#' @param save_all logical — Sauvegarder toutes les figures
run_tp1_niveau3 <- function(save_all = FALSE) {
  cat("\n", strrep("=", 65), "\n")
  cat("  TP1 ONDELETTES — NIVEAU 3 : COHÉRENCE (WTC & PWC)\n")
  cat(strrep("=", 65), "\n")

  # Vérification du package biwavelet
  if (!requireNamespace("biwavelet", quietly = TRUE)) {
    cat("\n  [ERREUR] Le package 'biwavelet' n'est pas installé.\n")
    cat("  Installation : install.packages('biwavelet')\n")
    return(invisible(NULL))
  }

  cat("\n>>> EXERCICE 1 : WTC Basique (heatmap cohérence)\n")
  tp1_1_bivariate_wtc_basic(save_fig = save_all,
                              figname  = "tp1_n3_ex1_wtc_basic.png")

  cat("\n>>> EXERCICE 2 : WTC Avancée (Phase + COI)\n")
  tp1_2_bivariate_wtc_advanced(save_fig = save_all,
                                figname  = "tp1_n3_ex2_wtc_advanced.png")

  cat("\n>>> EXERCICE 3 : Partial WTC (PWC)\n")
  tp1_3_partial_wtc(save_fig = save_all,
                    figname  = "tp1_n3_ex3_pwc.png")

  cat("\n", strrep("=", 65), "\n")
  cat("  TP1 NIVEAU 3 TERMINÉ\n")
  cat(strrep("=", 65), "\n")
}

# Décommenter pour lancer :
# run_tp1_niveau3(save_all = FALSE)
