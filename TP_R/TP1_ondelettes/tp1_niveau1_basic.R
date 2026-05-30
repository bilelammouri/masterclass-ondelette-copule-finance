# ================================================================
# TP1_ondelettes/tp1_niveau1_basic.R
# NIVEAU 1 — BASIC : DWT et visualisation (signal synthétique)
#
# Objectifs :
#   1. Décomposer un signal synthétique par DWT
#   2. Comparer Fourier vs Ondelette sur un Flash Crash
#   3. Vérifier la reconstruction parfaite (MRA)
#   4. Comparer 3 familles d'ondelettes
#
# Données : Synthétiques (pas d'internet requis)
# Package clé : wavelets
# ================================================================

suppressPackageStartupMessages({
  library(wavelets)
})

if (file.exists("../utils/data_loader.R")) {
  source("../utils/data_loader.R", local = TRUE)
} else if (file.exists("utils/data_loader.R")) {
  source("utils/data_loader.R", local = TRUE)
} else {
  stop("Impossible de trouver data_loader.R")
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — Décomposition DWT multi-fréquences
# ─────────────────────────────────────────────────────────────

#' Décompose un signal synthétique par DWT et visualise les niveaux
#'
#' @param n         integer   — Taille du signal (puissance de 2)
#' @param filt      character — Famille : "d4" (db4), "haar", "s8" (sym8)
#' @param n_levels  integer   — Nombre de niveaux
#' @param scenario  character — Scénario synthétique
#' @param save_fig  logical   — Sauvegarder en PNG
#' @param figname   character — Nom du fichier de sortie
#' @return list — composantes DWT et statistiques de variance
tp1_1_visualiser_decomposition <- function(n         = 512,
                                            filt      = "d4",
                                            n_levels  = 4,
                                            scenario  = "multi_freq",
                                            save_fig  = FALSE,
                                            figname   = "tp1_1_decomp.png") {

  sig_obj <- generate_synthetic_signal(n = n, scenario = scenario,
                                        noise_sd = 0.15)
  signal  <- sig_obj$signal
  t       <- sig_obj$t

  # Décomposition DWT (package wavelets)
  wt <- dwt(signal, filter = filt, n.levels = n_levels, boundary = "periodic")

  # Extraction des détails et approximation
  details <- wt@W    # Liste : W1=D1(haute freq),...,Wn=Dn(basse freq)
  approx  <- wt@V[[n_levels]]  # Approximation finale

  # Reconstruction de chaque niveau
  detail_recon <- lapply(seq_len(n_levels), function(j) {
    wt_temp <- wt
    for (k in seq_len(n_levels)) {
      wt_temp@W[[k]] <- rep(0, length(wt_temp@W[[k]]))
    }
    wt_temp@W[[j]] <- wt@W[[j]]
    idwt(wt_temp)
  })

  # Variance expliquée par niveau
  var_total <- var(signal)
  var_pct <- sapply(detail_recon, function(d) var(d) / var_total * 100)
  names(var_pct) <- paste0("D", seq_len(n_levels))

  # ── Graphiques ──
  if (save_fig) png(figname, width = 1400, height = 200 * (n_levels + 2),
                     res = 120)

  nplots <- n_levels + 2
  par(mfrow = c(nplots, 1), mar = c(2, 4, 2, 1), oma = c(2, 0, 3, 0))

  # Signal original
  plot(t, signal, type = "l", col = "#1f4e79", lwd = 1.2,
       ylab = "Amplitude", main = "Signal original",
       xlab = "", xaxt = "n")
  grid(col = "gray90")

  # Couleurs par niveau
  niv_colors <- c("#c00000","#c55a11","#c7a800","#538135","#7030a0")

  horizons <- c("D1 — Bruit HFT (2-4j)", "D2 — Momentum (4-8j)",
                 "D3 — Rééquilibrage (8-16j)", "D4 — Cycle mensuel (16-32j)",
                 "D5 — Trimestriel (32-64j)")

  for (j in seq_len(n_levels)) {
    d <- detail_recon[[j]]
    nt <- min(length(t), length(d))
    clr <- niv_colors[((j-1) %% length(niv_colors)) + 1]
    lbl <- if (j <= length(horizons)) horizons[j] else paste0("D", j)
    lbl <- paste0(lbl, sprintf("  (Var = %.1f%%)", var_pct[j]))
    plot(t[1:nt], d[1:nt], type = "l", col = clr, lwd = 1,
         ylab = "Amplit.", main = lbl, xlab = "")
    abline(h = 0, lty = 2, col = "gray60")
    grid(col = "gray90")
  }

  # Approximation finale
  nt_a <- min(length(t), length(approx))
  plot(t[1:nt_a], approx[1:nt_a], type = "l",
       col = "purple", lwd = 1.5, lty = 2,
       ylab = "Amplit.",
       main = paste0("A", n_levels, " — Tendance de fond"))
  grid(col = "gray90")
  mtext(paste0("Décomposition DWT — Filtre : ", filt,
               "  |  J = ", n_levels,
               "  |  Scénario : ", scenario),
        outer = TRUE, cex = 1.1, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  # ── Rapport ──
  cat("\n=== Variance expliquée par niveau ===\n")
  for (j in seq_len(n_levels)) {
    bar <- strrep("█", max(1, round(var_pct[j] / 2)))
    cat(sprintf("  D%-3s : %6.2f%%  %s\n", j, var_pct[j], bar))
  }

  invisible(list(signal = signal, details = detail_recon,
                  approx = approx, var_pct = var_pct, wt = wt))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — Fourier vs Ondelette sur Flash Crash
# ─────────────────────────────────────────────────────────────

#' Compare FFT et DWT sur un signal avec choc localisé
#'
#' @param n        integer — Taille du signal
#' @param filt     character — Filtre ondelette
#' @param save_fig logical — Sauvegarder
#' @param figname  character — Nom fichier
tp1_2_comparer_fourier_ondelette <- function(n        = 512,
                                              filt     = "d4",
                                              save_fig = FALSE,
                                              figname  = "tp1_2_fourier_vs_wt.png") {
  sig_obj <- generate_synthetic_signal(n = n, scenario = "flash_crash",
                                        noise_sd = 0.05)
  signal  <- sig_obj$signal
  t       <- sig_obj$t

  # FFT (Fourier)
  fft_vals  <- fft(signal)
  fft_freq  <- (0:(n-1)) / n
  fft_power <- Mod(fft_vals)^2
  half      <- seq_len(n %/% 2)

  # DWT
  wt <- dwt(signal, filter = filt, n.levels = 3, boundary = "periodic")
  # Reconstruire D1 (haute freq)
  wt_d1 <- wt
  for (k in 2:length(wt_d1@W)) wt_d1@W[[k]] <- rep(0, length(wt_d1@W[[k]]))
  d1 <- idwt(wt_d1)

  # Reconstruire A3 (tendance)
  wt_a3 <- wt
  for (k in seq_along(wt_a3@W)) wt_a3@W[[k]] <- rep(0, length(wt_a3@W[[k]]))
  a3 <- idwt(wt_a3)

  if (save_fig) png(figname, width = 1400, height = 900, res = 120)

  par(mfrow = c(4, 1), mar = c(2, 4, 2.5, 1), oma = c(2, 0, 3, 0))

  # Signal original
  plot(t, signal, type = "l", col = "#1f4e79", lwd = 1.2,
       ylab = "Amplit.", main = "Signal original (Flash Crash au centre)")
  abline(v = t[n %/% 2], col = "red", lwd = 2, lty = 2)
  legend("topright", legend = "Position du choc", col = "red",
         lty = 2, bty = "n", cex = 0.8)
  grid(col = "gray90")

  # Spectre Fourier
  plot(fft_freq[half], fft_power[half], type = "h",
       col = "#c00000", lwd = 0.5,
       xlab = "Fréquence (normalisée)", ylab = "Puissance",
       main = "Spectre Fourier — Montre les fréquences mais PAS quand")
  grid(col = "gray90")

  # D1 ondelette
  nt <- min(length(t), length(d1))
  plot(t[1:nt], d1[1:nt], type = "l", col = "#c55a11", lwd = 1,
       ylab = "Amplit.",
       main = "Ondelette D1 (Haute Fréq.) — Le choc est localisé en TEMPS !")
  abline(v = t[n %/% 2], col = "red", lwd = 2, lty = 2)
  polygon(c(t[1:nt], rev(t[1:nt])),
          c(d1[1:nt], rep(0, nt)),
          col = rgb(0.77, 0.34, 0.07, 0.25), border = NA)
  grid(col = "gray90")

  # A3 (tendance)
  nt_a <- min(length(t), length(a3))
  plot(t[1:nt_a], a3[1:nt_a], type = "l", col = "#538135",
       lwd = 1.5, lty = 2,
       ylab = "Amplit.",
       main = "Ondelette A3 (Tendance) — Non perturbée par le choc")
  grid(col = "gray90")

  mtext("Fourier vs Ondelettes sur un Flash Crash\nFourier perd la localisation temporelle — L'ondelette la préserve",
        outer = TRUE, cex = 1.0, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n=== CONCLUSION ===\n")
  cat("  Fourier : révèle les FRÉQUENCES présentes mais QUAND ? Inconnu.\n")
  cat("  Ondelette D1 : localise EXACTEMENT quand le Flash Crash se produit.\n")
  cat("  Ondelette A3 : isole la tendance longue, non affectée par le choc.\n")
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 3 — Reconstruction MRA parfaite
# ─────────────────────────────────────────────────────────────

#' Vérifie la reconstruction parfaite : signal = ΣDj + AJ
#'
#' @param n        integer — Taille du signal
#' @param filt     character — Filtre
#' @param n_levels integer — Niveaux
#' @param save_fig logical
#' @param figname  character
#' @return list(error_max, var_pct)
tp1_3_reconstruction_mra <- function(n        = 256,
                                      filt     = "d4",
                                      n_levels = 4,
                                      save_fig = FALSE,
                                      figname  = "tp1_3_mra.png") {
  sig_obj <- generate_synthetic_signal(n = n, scenario = "multi_freq",
                                        noise_sd = 0.1)
  signal  <- sig_obj$signal
  t       <- sig_obj$t

  wt <- dwt(signal, filter = filt, n.levels = n_levels, boundary = "periodic")

  # Reconstruction de chaque niveau
  detail_recon <- lapply(seq_len(n_levels), function(j) {
    wt_tmp <- wt
    for (k in seq_len(n_levels)) wt_tmp@W[[k]] <- rep(0, length(wt_tmp@W[[k]]))
    wt_tmp@W[[j]] <- wt@W[[j]]
    idwt(wt_tmp)
  })
  approx_recon <- {
    wt_tmp <- wt
    for (k in seq_len(n_levels)) wt_tmp@W[[k]] <- rep(0, length(wt_tmp@W[[k]]))
    idwt(wt_tmp)
  }

  # Reconstruction totale
  reconstructed <- Reduce("+", detail_recon) + approx_recon
  error_max <- max(abs(signal - reconstructed[1:n]))

  # Variance
  var_pct <- c(
    sapply(detail_recon, function(d) var(d) / var(signal) * 100),
    var(approx_recon) / var(signal) * 100
  )
  names(var_pct) <- c(paste0("D", seq_len(n_levels)), paste0("A", n_levels))

  if (save_fig) png(figname, width = 1400, height = 1400, res = 120)

  par(mfrow = c(n_levels + 3, 1), mar = c(1.5, 4, 2, 1), oma = c(2, 0, 3, 0))

  # Signal original vs reconstruit
  plot(t, signal, type = "l", col = "black", lwd = 1.5,
       ylab = "Amplit.", main = "Original vs Reconstruit")
  nt_r <- min(length(t), length(reconstructed))
  lines(t[1:nt_r], reconstructed[1:nt_r], col = "red", lty = 2, lwd = 2)
  legend("topright", legend = c("Original", "Reconstruit = ΣDj + A"),
         col = c("black","red"), lty = c(1,2), bty = "n", cex = 0.8)
  grid(col = "gray90")

  clrs <- c("#c00000","#c55a11","#c7a800","#538135","#7030a0")
  for (j in seq_len(n_levels)) {
    d <- detail_recon[[j]]
    nt <- min(length(t), length(d))
    clr <- clrs[((j-1) %% length(clrs)) + 1]
    plot(t[1:nt], d[1:nt], type = "l", col = clr,
         ylab = "", main = sprintf("D%d — %.1f%%", j, var_pct[j]))
    abline(h = 0, lty = 3)
    grid(col = "gray90")
  }
  nt_a <- min(length(t), length(approx_recon))
  plot(t[1:nt_a], approx_recon[1:nt_a], type = "l",
       col = "purple", lwd = 1.5, lty = 2,
       ylab = "", main = sprintf("A%d (Tendance) — %.1f%%",
                                  n_levels, var_pct[n_levels + 1]))
  grid(col = "gray90")

  # Erreur de reconstruction
  err <- signal - reconstructed[1:n]
  plot(t, err, type = "l", col = "gray40",
       main = sprintf("Erreur de reconstruction (max = %.2e)", error_max))
  abline(h = 0, lty = 2)
  grid(col = "gray90")

  mtext(paste0("Reconstruction MRA Parfaite — Filtre : ", filt,
               "  |  Erreur max : ", formatC(error_max, format = "e", digits = 2)),
        outer = TRUE, cex = 1.0, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n=== BILAN MRA ===\n")
  cat(sprintf("  Filtre : %s  |  Niveaux : %d\n", filt, n_levels))
  cat(sprintf("  Erreur max : %.2e  %s\n", error_max,
              ifelse(error_max < 1e-10, "→ RECONSTRUCTION PARFAITE ✓", "")))
  for (nm in names(var_pct))
    cat(sprintf("  %s → %.1f%% de la variance\n", nm, var_pct[nm]))

  invisible(list(error_max = error_max, var_pct = var_pct,
                  reconstructed = reconstructed))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 4 — Comparaison de familles d'ondelettes
# ─────────────────────────────────────────────────────────────

#' Compare Haar, Daubechies (d4) et Symmlet (s8) sur Flash Crash
#'
#' @param n        integer
#' @param n_levels integer
#' @param save_fig logical
#' @param figname  character
tp1_4_comparer_familles <- function(n        = 256,
                                     n_levels = 3,
                                     save_fig = FALSE,
                                     figname  = "tp1_4_familles.png") {
  sig_obj <- generate_synthetic_signal(n = n, scenario = "flash_crash",
                                        noise_sd = 0.08)
  signal  <- sig_obj$signal
  t       <- sig_obj$t

  filts <- c("haar", "d4", "s8")
  titles <- c(
    "Haar — Discontinue\n(chocs brusques, HFT)",
    "Daubechies d4 — Asymétrique\n(cycles financiers, MRA)",
    "Symlet s8 — Quasi-symétrique\n(séries longues, GARCH input)"
  )
  colors <- c("#c00000", "#1f4e79", "#538135")

  if (save_fig) png(figname, width = 1400, height = 900, res = 120)

  par(mfrow = c(length(filts) + 1, 1),
      mar = c(2, 4, 2.5, 1), oma = c(2, 0, 3, 0))

  plot(t, signal, type = "l", col = "black", lwd = 1.2,
       main = "Signal original (Flash Crash au centre)")
  abline(v = t[n %/% 2], col = "red", lwd = 2, lty = 2)
  grid(col = "gray90")

  for (i in seq_along(filts)) {
    tryCatch({
      wt <- dwt(signal, filter = filts[i],
                 n.levels = n_levels, boundary = "periodic")
      wt_d1 <- wt
      for (k in 2:n_levels) wt_d1@W[[k]] <- rep(0, length(wt_d1@W[[k]]))
      d1 <- idwt(wt_d1)
      nt <- min(length(t), length(d1))
      plot(t[1:nt], d1[1:nt], type = "l",
           col = colors[i], lwd = 1,
           ylab = "Amplit.", main = paste("D1 —", titles[i]))
      polygon(c(t[1:nt], rev(t[1:nt])),
              c(d1[1:nt], rep(0, nt)),
              col = adjustcolor(colors[i], 0.25), border = NA)
      abline(v = t[n %/% 2], col = "red", lty = 2)
      abline(h = 0, lty = 3, col = "gray60")
      grid(col = "gray90")
    }, error = function(e) {
      plot.new()
      text(0.5, 0.5, paste("Erreur :", e$message), cex = 0.9, col = "red")
    })
  }

  mtext("Comparaison des Familles d'Ondelettes sur un Flash Crash",
        outer = TRUE, cex = 1.1, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  cat("\n=== RÈGLE D'OR ===\n")
  cat("  haar : Détection de sauts brusques (tick data HFT)\n")
  cat("  d4   : Décomposition MRA financière, prédiction GARCH\n")
  cat("  s8   : Séries longues, données économiques mensuelles\n")
}


# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────

#' Lance tous les exercices TP1 Niveau 1
#' @param save_all logical — Sauvegarder toutes les figures
run_tp1_niveau1 <- function(save_all = FALSE) {
  cat("\n", strrep("=", 65), "\n")
  cat("  TP1 ONDELETTES — NIVEAU 1 : BASIC (Signal Synthétique)\n")
  cat(strrep("=", 65), "\n")

  cat("\n>>> EXERCICE 1 : Décomposition DWT multi-fréquences\n")
  tp1_1_visualiser_decomposition(n = 512, filt = "d4", n_levels = 4,
                                   scenario = "multi_freq",
                                   save_fig = save_all,
                                   figname = "tp1_1_decomp.png")

  cat("\n>>> EXERCICE 2 : Fourier vs Ondelette sur Flash Crash\n")
  tp1_2_comparer_fourier_ondelette(n = 512, filt = "d4",
                                    save_fig = save_all,
                                    figname = "tp1_2_fourier_wt.png")

  cat("\n>>> EXERCICE 3 : Reconstruction MRA parfaite\n")
  tp1_3_reconstruction_mra(n = 256, filt = "d4", n_levels = 4,
                             save_fig = save_all,
                             figname = "tp1_3_mra.png")

  cat("\n>>> EXERCICE 4 : Comparaison familles d'ondelettes\n")
  tp1_4_comparer_familles(n = 256, n_levels = 3,
                           save_fig = save_all,
                           figname = "tp1_4_familles.png")

  cat("\n", strrep("=", 65), "\n")
  cat("  TP1 NIVEAU 1 TERMINÉ — Passez au Niveau 2 (données réelles)\n")
  cat(strrep("=", 65), "\n")
}

# Décommenter pour lancer :
# run_tp1_niveau1(save_all = FALSE)
