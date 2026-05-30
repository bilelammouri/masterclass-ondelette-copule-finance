# ================================================================
# TP3_hybride/tp3_niveau2_visualisation.R
# NIVEAU 2 — VISUALISATIONS AVANCÉES : CWT et Densités de Copules 3D
#
# Objectifs pédagogiques :
#   1. Visualiser les contours de magnitude de la CWT
#   2. Analyser le spectre de phase de la CWT
#   3. Explorer les densités de copules en 3D (wireframe ou contour)
#
# Packages : biwavelet, copula
# ================================================================

suppressPackageStartupMessages({
  library(biwavelet)
  library(copula)
})

set.seed(42)


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — CWT Magnitude Contour
# ─────────────────────────────────────────────────────────────

#' Calcule la CWT d'un signal et trace les contours de sa magnitude
#'
#' @param n        integer   — Nombre de points
#' @param save_fig logical   — Sauvegarder en PNG
#' @param figname  character — Nom de fichier
#' @return list(wt_res)
tp3_1_cwt_magnitude_contour <- function(n        = 512,
                                         save_fig = FALSE,
                                         figname  = "tp3_1_cwt_magnitude.png") {
  cat("\n[EXERCICE 1] CWT Magnitude Contour\n")

  # ── Signal de démonstration : 2 fréquences + choc au centre ──
  t      <- seq(0, 1, length.out = n)
  signal <- cos(2 * pi * 7 * t) + cos(2 * pi * 15 * t)
  # Choc localisé à t = 0.5
  idx_choc <- which(t >= 0.46 & t <= 0.54)
  signal[idx_choc] <- signal[idx_choc] + 5 * cos(2 * pi * 30 * t[idx_choc])

  d <- cbind(t, signal)

  cat("  Calcul CWT (transformée en ondelettes continue)...\n")
  wt_res <- wt(d, mother = "morlet")

  # Magnitude = module des coefficients complexes
  magnitude <- Mod(wt_res$wave)

  if (save_fig) png(figname, width = 1200, height = 800, res = 120)

  layout(matrix(c(1, 2), nrow = 2), heights = c(1, 3))
  par(mar = c(3, 4, 2.5, 5))

  # Signal original
  plot(t, signal, type = "l", col = "#1f4e79", lwd = 1.5,
       main  = "Signal Original",
       xlab  = "Temps",
       ylab  = "Amplitude",
       xaxt  = "n")
  grid(col = "gray90")
  abline(v = 0.5, col = "red", lty = 2, lwd = 2)

  # Contour de magnitude CWT
  par(mar = c(4, 4, 2.5, 5))
  image(x    = wt_res$t,
        y    = log2(wt_res$period),
        z    = t(magnitude),
        col  = rev(heat.colors(64)),
        xlab = "Temps",
        ylab = "Période (log2)",
        main = "Contours de Magnitude CWT (Ondelette Morlet)")
  # Superposition du COI
  lines(wt_res$t, log2(wt_res$coi), lty = 2, lwd = 2, col = "white")
  abline(v = 0.5, col = "cyan", lty = 2, lwd = 2)

  # Colorbar manuelle
  fields::image.plot(legend.only = TRUE,
                     zlim   = range(magnitude),
                     col    = rev(heat.colors(64)),
                     legend.lab  = "Magnitude (Énergie)",
                     legend.line = 3)

  mtext("CWT Magnitude Contour — Analyse Temps-Fréquence",
        outer = FALSE, cex = 1.0, font = 2, side = 3, line = -1)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("  => Le choc localisé (t=0.5) apparaît clairement à haute fréquence.\n")
  invisible(list(wt_res = wt_res, magnitude = magnitude))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 (fallback) — CWT Magnitude sans fields
# ─────────────────────────────────────────────────────────────

#' Version alternative sans dépendance au package 'fields'
tp3_1_cwt_magnitude_contour_simple <- function(n        = 512,
                                                save_fig = FALSE,
                                                figname  = "tp3_1_cwt_magnitude.png") {
  cat("\n[EXERCICE 1] CWT Magnitude Contour (version simple)\n")

  t      <- seq(0, 1, length.out = n)
  signal <- cos(2 * pi * 7 * t) + cos(2 * pi * 15 * t)
  idx_choc <- which(t >= 0.46 & t <= 0.54)
  signal[idx_choc] <- signal[idx_choc] + 5 * cos(2 * pi * 30 * t[idx_choc])

  d      <- cbind(t, signal)
  wt_res <- wt(d, mother = "morlet")
  magnitude <- Mod(wt_res$wave)

  if (save_fig) png(figname, width = 1200, height = 800, res = 120)
  layout(matrix(c(1, 2), nrow = 2), heights = c(1, 3))
  par(mar = c(3, 4, 2.5, 2))

  plot(t, signal, type = "l", col = "#1f4e79", lwd = 1.5,
       main = "Signal Original", xlab = "", ylab = "Amplitude")
  abline(v = 0.5, col = "red", lty = 2, lwd = 2)
  grid(col = "gray90")

  par(mar = c(4, 4, 2.5, 2))
  filled.contour(
    x    = wt_res$t,
    y    = log2(wt_res$period),
    z    = t(magnitude),
    color.palette = function(n) rev(heat.colors(n)),
    xlab = "Temps",
    ylab = "Période (log2)",
    main = "Contours de Magnitude CWT",
    plot.axes = {
      axis(1); axis(2)
      lines(wt_res$t, log2(wt_res$coi), lty = 2, lwd = 2)
      abline(v = 0.5, col = "cyan", lty = 2, lwd = 2)
    }
  )

  if (save_fig) { dev.off(); cat("Figure sauvée :", figname, "\n") }
  invisible(list(wt_res = wt_res, magnitude = magnitude))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — CWT Phase Spectrum
# ─────────────────────────────────────────────────────────────

#' Calcule la CWT et trace le spectre de phase (-π à π)
#'
#' @param n        integer
#' @param save_fig logical
#' @param figname  character
#' @return list(phase)
tp3_2_cwt_phase_spectrum <- function(n        = 512,
                                      save_fig = FALSE,
                                      figname  = "tp3_2_cwt_phase.png") {
  cat("\n[EXERCICE 2] CWT Phase Spectrum\n")

  t      <- seq(0, 1, length.out = n)
  signal <- cos(2 * pi * 10 * t) + sin(2 * pi * 25 * t)

  d      <- cbind(t, signal)
  wt_res <- wt(d, mother = "morlet")

  # La phase est l'angle des coefficients complexes
  phase <- Arg(wt_res$wave)   # entre -pi et pi

  if (save_fig) png(figname, width = 1200, height = 800, res = 120)

  layout(matrix(c(1, 2), nrow = 2), heights = c(1, 3))
  par(mar = c(3, 4, 2.5, 2))

  # Signal original
  plot(t, signal, type = "l", col = "#538135", lwd = 1.5,
       main = "Signal Original (cos(10) + sin(25))",
       xlab = "", ylab = "Amplitude")
  grid(col = "gray90")

  # Spectre de phase (colormap circulaire : hsv ou rainbow)
  par(mar = c(4, 4, 2.5, 2))
  filled.contour(
    x             = wt_res$t,
    y             = log2(wt_res$period),
    z             = t(phase),
    color.palette = function(n) hsv(h = seq(0, 1, length.out = n)),
    zlim          = c(-pi, pi),
    xlab          = "Temps",
    ylab          = "Période (log2)",
    main          = "Spectre de Phase CWT (-π à π)",
    key.title     = title(main = "Phase\n(rad)", cex.main = 0.8),
    plot.axes     = {
      axis(1); axis(2)
      lines(wt_res$t, log2(wt_res$coi), lty = 2, lwd = 2)
    }
  )

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("  => Les angles de phase (-π à π) révèlent les synchronisations\n")
  cat("     et les relations lead/lag entre fréquences du signal.\n")
  invisible(list(phase = phase, wt_res = wt_res))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 3 — Densités de Copules en Contour/3D
# ─────────────────────────────────────────────────────────────

#' Densité de la copule Gaussienne bivariée
copula_gaussian_density <- function(u, v, rho) {
  x <- qnorm(u)
  y <- qnorm(v)
  term1 <- 1 / sqrt(1 - rho^2)
  term2 <- exp(-(rho^2 * (x^2 + y^2) - 2 * rho * x * y) / (2 * (1 - rho^2)))
  term1 * term2
}

#' Densité de la copule de Gumbel bivariée
copula_gumbel_density <- function(u, v, theta) {
  x   <- -log(u)
  y   <- -log(v)
  tmp <- x^theta + y^theta
  term1 <- exp(-tmp^(1/theta)) * tmp^(-2 + 2/theta) * (x * y)^(theta - 1)
  term2 <- (tmp^(1/theta) + theta - 1) / (u * v)
  term1 * term2
}

#' Visualise les densités de copules (Gaussienne vs Gumbel) en contour 2D
#' et perspective 3D (persp)
#'
#' @param save_fig logical
#' @param figname  character
tp3_3_copules_densite_3d <- function(save_fig = FALSE,
                                      figname  = "tp3_3_copules_3d.png") {
  cat("\n[EXERCICE 3] Densités des Copules en 3D\n")

  u_vals <- seq(0.01, 0.99, length.out = 60)
  v_vals <- seq(0.01, 0.99, length.out = 60)

  # Grille
  grid <- expand.grid(u = u_vals, v = v_vals)

  # Densités
  Z_gauss  <- matrix(copula_gaussian_density(grid$u, grid$v, rho   = 0.7),
                      nrow = length(u_vals))
  Z_gumbel <- matrix(copula_gumbel_density(grid$u, grid$v,  theta = 2.0),
                      nrow = length(u_vals))

  # Clip pour la lisibilité (Gumbel diverge aux coins)
  Z_gauss  <- pmin(Z_gauss,  8)
  Z_gumbel <- pmin(Z_gumbel, 20)

  if (save_fig) png(figname, width = 1400, height = 700, res = 120)

  par(mfrow = c(1, 2), mar = c(4, 4, 3, 2))

  # ── Copule Gaussienne ──
  persp(u_vals, v_vals, Z_gauss,
        col    = "skyblue",
        border = NA,
        shade  = 0.5,
        theta  = 45, phi = 25,
        xlab   = "U (Marginale 1)",
        ylab   = "V (Marginale 2)",
        zlab   = "Densité",
        main   = "Copule Gaussienne (ρ = 0.7)\nDépendance symétrique",
        ticktype = "detailed")

  # ── Copule Gumbel ──
  persp(u_vals, v_vals, Z_gumbel,
        col    = "salmon",
        border = NA,
        shade  = 0.5,
        theta  = 45, phi = 25,
        xlab   = "U",
        ylab   = "V",
        zlab   = "Densité",
        main   = "Copule de Gumbel (θ = 2.0)\nDépendance asymétrique (queue droite)",
        ticktype = "detailed")

  mtext("Densités Bivariées des Copules (Vue 3D)",
        outer = TRUE, cex = 1.1, font = 2, line = -1)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n  => Copule Gaussienne : densité concentrée uniformément.\n")
  cat("     Copule Gumbel     : pic dans le coin supérieur droit\n")
  cat("     → Contagion extrême asymétrique (crises haussières simultanées).\n")

  invisible(list(Z_gauss = Z_gauss, Z_gumbel = Z_gumbel))
}


# ─────────────────────────────────────────────────────────────
# BONUS — Visualisation contours 2D (alternative légère)
# ─────────────────────────────────────────────────────────────

#' Contours 2D des densités de copules (compatible sans persp avancé)
tp3_3b_copules_contours_2d <- function(save_fig = FALSE,
                                        figname  = "tp3_3b_copules_contours.png") {
  cat("\n[BONUS] Contours 2D des Densités de Copules\n")

  u_vals <- seq(0.01, 0.99, length.out = 80)
  v_vals <- seq(0.01, 0.99, length.out = 80)
  grid   <- expand.grid(u = u_vals, v = v_vals)

  Z_gauss  <- matrix(copula_gaussian_density(grid$u, grid$v, rho   = 0.7), nrow = 80)
  Z_gumbel <- matrix(copula_gumbel_density(grid$u,  grid$v, theta = 2.0), nrow = 80)
  Z_gauss  <- pmin(Z_gauss, 8)
  Z_gumbel <- pmin(Z_gumbel, 15)

  if (save_fig) png(figname, width = 1200, height = 600, res = 120)

  par(mfrow = c(1, 2), mar = c(4, 4, 3, 2))

  # Gaussienne
  contour_levs <- pretty(Z_gauss[is.finite(Z_gauss)], 10)
  filled.contour(u_vals, v_vals, Z_gauss,
                  color.palette = colorRampPalette(c("white", "#1f4e79")),
                  xlab = "u", ylab = "v",
                  main = "Copule Gaussienne (ρ=0.7)\nDépendance symétrique")

  # Gumbel
  filled.contour(u_vals, v_vals, pmin(Z_gumbel, 15),
                  color.palette = colorRampPalette(c("white", "#c00000")),
                  xlab = "u", ylab = "v",
                  main = "Copule Gumbel (θ=2.0)\nQueue supérieure forte (λ_U > 0)")

  if (save_fig) { dev.off(); cat("Figure sauvée :", figname, "\n") }
  invisible(NULL)
}


# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────

#' Lance tous les exercices du Niveau 2
#' @param save_all logical
run_tp3_niveau2 <- function(save_all = FALSE) {
  cat("\n", strrep("=", 65), "\n")
  cat("  TP3 HYBRIDE — NIVEAU 2 : VISUALISATIONS AVANCÉES\n")
  cat(strrep("=", 65), "\n")

  cat("\n>>> EXERCICE 1 : CWT Magnitude Contour\n")
  tryCatch(
    tp3_1_cwt_magnitude_contour(save_fig = save_all,
                                 figname  = "tp3_1_cwt_magnitude.png"),
    error = function(e) {
      cat("  [!] Version simple (sans 'fields') :\n")
      tp3_1_cwt_magnitude_contour_simple(save_fig = save_all,
                                          figname  = "tp3_1_cwt_magnitude.png")
    }
  )

  cat("\n>>> EXERCICE 2 : CWT Phase Spectrum\n")
  tp3_2_cwt_phase_spectrum(save_fig = save_all,
                            figname  = "tp3_2_cwt_phase.png")

  cat("\n>>> EXERCICE 3 : Densités des Copules en 3D\n")
  tp3_3_copules_densite_3d(save_fig = save_all,
                            figname  = "tp3_3_copules_3d.png")

  cat("\n>>> [Bonus] Contours 2D\n")
  tp3_3b_copules_contours_2d(save_fig = save_all,
                              figname  = "tp3_3b_copules_contours.png")

  cat("\n", strrep("=", 65), "\n")
  cat("  TP3 NIVEAU 2 TERMINÉ\n")
  cat(strrep("=", 65), "\n")
}

# Décommenter pour lancer :
# run_tp3_niveau2(save_all = FALSE)
