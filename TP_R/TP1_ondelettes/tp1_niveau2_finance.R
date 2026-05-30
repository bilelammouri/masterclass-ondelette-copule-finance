# ================================================================
# TP1_ondelettes/tp1_niveau2_finance.R
# NIVEAU 2 — INTERMÉDIAIRE : Ondelettes sur données financières réelles
#
# Objectifs :
#   1. Décomposition MODWT sur données réelles (S&P 500)
#   2. Analyse de la variance par niveau
#   3. Calcul du hedge ratio multi-échelle
#   4. Détection de régimes de crise via l'énergie d'ondelette
#
# Package clé : wavelets (pour MODWT)
# ================================================================

suppressPackageStartupMessages({
  library(wavelets)
  library(quantmod)
  library(zoo)
})

if (file.exists("../utils/data_loader.R")) {
  source("../utils/data_loader.R", local = TRUE)
} else if (file.exists("utils/data_loader.R")) {
  source("utils/data_loader.R", local = TRUE)
} else {
  stop("Impossible de trouver data_loader.R")
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — Décomposition MODWT sur données réelles
# ─────────────────────────────────────────────────────────────

#' Décompose les rendements d'un actif par MODWT et visualise
#'
#' @param dataset character — Nom du dataset (ex: "sp500_gold")
#' @param start   character — Date début
#' @param end     character — Date fin
#' @param actif   character — Nom de la colonne à analyser
#' @param filt    character — Filtre (ex: "d4" pour db4)
#' @param n_levels integer  — Nombre de niveaux
#' @param save_fig logical
#' @param figname  character
tp2_1_modwt_rendements <- function(dataset   = "sp500_gold",
                                    start     = "2008-01-01",
                                    end       = "2023-12-31",
                                    actif     = NULL,
                                    filt      = "d4",
                                    n_levels  = 5,
                                    save_fig  = FALSE,
                                    figname   = "tp2_1_modwt_reel.png") {

  cat(sprintf("\n[Téléchargement] %s (%s à %s)...\n", dataset, start, end))
  df <- get_tp_dataset(dataset, start = start, end = end)

  if (is.null(actif)) actif <- colnames(df)[1]
  series <- as.numeric(df[[actif]])
  dates  <- as.Date(rownames(df))
  n      <- length(series)

  cat(sprintf("  Actif : %s | N = %d obs.\n", actif, n))

  # Stats
  mu_ann  <- mean(series) * 252
  vol_ann <- sd(series) * sqrt(252)
  cat(sprintf("  Rend. ann.: %.2f%% | Vol. ann.: %.2f%%\n",
              mu_ann * 100, vol_ann * 100))

  # ── Décomposition MODWT ──
  # MODWT ne nécessite pas que N soit une puissance de 2
  wt <- modwt(series, filter = filt, n.levels = n_levels, boundary = "periodic")

  # On stocke les détails D1 à D_J et l'approximation A_J
  components <- list()
  for (j in seq_len(n_levels)) {
    components[[paste0("D", j)]] <- wt@W[[j]]
  }
  components[[paste0("A", n_levels)]] <- wt@V[[n_levels]]

  # Variance expliquée
  var_tot <- sum(sapply(components, var)) # Énergie totale conservée en MODWT
  var_pct <- sapply(components, function(x) var(x) / var_tot * 100)

  # ── Visualisation ──
  if (save_fig) png(figname, width = 1400, height = 200 * (n_levels + 3),
                     res = 120)

  nplots <- n_levels + 2
  par(mfrow = c(nplots, 1), mar = c(2, 4, 2, 1), oma = c(2, 0, 3, 0))

  # Original
  plot(dates, series, type = "l", col = "#1f4e79", lwd = 1,
       ylab = "Rendement", main = paste("Rendements bruts :", actif))
  abline(h = 0, col = "black", lty = 3)
  grid(col = "gray90")

  clrs <- c("#c00000","#c55a11","#c7a800","#538135","#7030a0","#2e75b6")
  horizons <- c("2-4 jours (HFT)", "4-8 jours (Momentum)",
                "8-16 jours (Rééquil.)", "16-32 jours (Mensuel)",
                "32-64 jours (Trimestre)", "64-128 jours (Semestre)")

  for (j in seq_len(n_levels)) {
    cname <- paste0("D", j)
    clr   <- clrs[((j-1) %% length(clrs)) + 1]
    lbl   <- ifelse(j <= length(horizons), horizons[j], "")
    main_lbl <- sprintf("D%d [%s] — Var. exp.: %.1f%%", j, lbl, var_pct[cname])

    plot(dates, components[[cname]], type = "l", col = clr, lwd = 1,
         ylab = "Amplit.", main = main_lbl)
    abline(h = 0, col = "black", lty = 3)
    grid(col = "gray90")
  }

  cname <- paste0("A", n_levels)
  plot(dates, components[[cname]], type = "l", col = "#2e75b6", lwd = 1.5,
       ylab = "Amplit.", main = sprintf("A%d [Tendance de fond > %d j] — Var: %.1f%%",
                                        n_levels, 2^n_levels, var_pct[cname]))
  abline(h = 0, col = "black", lty = 3)
  grid(col = "gray90")

  mtext(sprintf("Décomposition MODWT — %s | Filtre: %s | J=%d", actif, filt, n_levels),
        outer = TRUE, cex = 1.1, font = 2)

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  invisible(list(series = series, dates = dates, components = components,
                  var_pct = var_pct, wt = wt))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — Analyse de variance par niveau (plusieurs actifs)
# ─────────────────────────────────────────────────────────────

#' Calcule la décomposition de variance MODWT pour un panel d'actifs
tp2_2_variance_par_niveau <- function(dataset   = "multi_assets",
                                       start     = "2010-01-01",
                                       end       = "2023-12-31",
                                       filt      = "d4",
                                       n_levels  = 5,
                                       save_fig  = FALSE,
                                       figname   = "tp2_2_variance.png") {

  cat(sprintf("\n[Téléchargement] %s...\n", dataset))
  df <- get_tp_dataset(dataset, start = start, end = end)

  actifs <- colnames(df)
  comp_names <- c(paste0("D", 1:n_levels), paste0("A", n_levels))
  res_mat <- matrix(0, nrow = length(actifs), ncol = length(comp_names))
  rownames(res_mat) <- actifs
  colnames(res_mat) <- comp_names

  for (i in seq_along(actifs)) {
    series <- as.numeric(na.omit(df[[actifs[i]]]))
    wt <- modwt(series, filter = filt, n.levels = n_levels, boundary = "periodic")

    vars <- sapply(1:n_levels, function(j) var(wt@W[[j]]))
    vars <- c(vars, var(wt@V[[n_levels]]))
    var_pct <- vars / sum(vars) * 100
    res_mat[i, ] <- var_pct
  }

  cat("\n=== Décomposition de Variance (%) ===\n")
  print(round(res_mat, 1))

  # ── Graphique barres empilées ──
  if (save_fig) png(figname, width = 1200, height = 700, res = 120)

  par(mar = c(6, 4, 4, 8), xpd = TRUE)
  clrs <- c("#c00000","#c55a11","#c7a800","#538135","#7030a0","#2e75b6")
  clrs <- clrs[1:length(comp_names)]

  # Transposer pour le barplot
  bp_data <- t(res_mat)
  clean_names <- gsub("r_", "", colnames(bp_data))

  barplot(bp_data, col = clrs, border = "white",
          main = sprintf("Variance par horizon — Filtre: %s (J=%d)", filt, n_levels),
          ylab = "Variance expliquée (%)",
          names.arg = clean_names, las = 2)

  legend("topright", inset = c(-0.25, 0), legend = rev(comp_names),
         fill = rev(clrs), bty = "n", title = "Composantes")

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  invisible(res_mat)
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 3 — Hedge Ratio Multi-Échelle
# ─────────────────────────────────────────────────────────────

#' Calcule le hedge ratio optimal à chaque niveau d'ondelette
tp2_3_hedge_ratio_echelle <- function(dataset   = "sp500_gold",
                                       start     = "2008-01-01",
                                       end       = "2023-12-31",
                                       filt      = "d4",
                                       n_levels  = 5,
                                       save_fig  = FALSE,
                                       figname   = "tp2_3_hedge.png") {

  cat(sprintf("\n[Téléchargement] %s...\n", dataset))
  df <- get_tp_dataset(dataset, start = start, end = end)

  if (ncol(df) < 2) stop("Besoin d'au moins 2 actifs.")

  rA <- as.numeric(df[[1]])
  rB <- as.numeric(df[[2]])
  nameA <- colnames(df)[1]
  nameB <- colnames(df)[2]

  # Hedge ratio global: h = Cov(rA, rB) / Var(rB)
  h_global <- cov(rA, rB) / var(rB)
  rho_global <- cor(rA, rB)

  # MODWT
  wtA <- modwt(rA, filter = filt, n.levels = n_levels, boundary = "periodic")
  wtB <- modwt(rB, filter = filt, n.levels = n_levels, boundary = "periodic")

  comp_names <- c(paste0("D", 1:n_levels), paste0("A", n_levels))
  hedges  <- numeric(length(comp_names))
  correls <- numeric(length(comp_names))

  for (j in 1:n_levels) {
    cA <- wtA@W[[j]]; cB <- wtB@W[[j]]
    hedges[j]  <- cov(cA, cB) / var(cB)
    correls[j] <- cor(cA, cB)
  }
  cA <- wtA@V[[n_levels]]; cB <- wtB@V[[n_levels]]
  hedges[n_levels+1]  <- cov(cA, cB) / var(cB)
  correls[n_levels+1] <- cor(cA, cB)

  names(hedges) <- comp_names
  names(correls) <- comp_names

  # ── Résultats textuels ──
  cat("\n=== Hedge Ratio & Corrélation par Niveau ===\n")
  cat(sprintf("  Actifs : %s vs %s\n", nameA, nameB))
  cat(sprintf("  %-5s %8s %8s\n", "Niv.", "h_j", "rho_j"))
  cat("  --------------------------\n")
  for (i in seq_along(comp_names)) {
    cat(sprintf("  %-5s %8.3f %8.3f\n", comp_names[i], hedges[i], correls[i]))
  }
  cat("  --------------------------\n")
  cat(sprintf("  GLOBAL %8.3f %8.3f\n", h_global, rho_global))


  # ── Graphiques ──
  if (save_fig) png(figname, width = 1200, height = 600, res = 120)

  par(mfrow = c(1, 2), mar = c(5, 4, 4, 2))

  # Plot Hedge
  clrs_h <- ifelse(hedges < 0, "#c00000", "#1f4e79")
  bp <- barplot(hedges, col = clrs_h, border = "white",
                main = "Hedge Ratio (h_j) par niveau\nRouge = Actif refuge",
                ylab = "h_j", ylim = c(min(0, min(hedges)*1.2), max(0, max(hedges)*1.2)))
  abline(h = h_global, col = "black", lwd = 2, lty = 2)
  abline(h = 0, col = "gray50")
  text(bp, hedges + sign(hedges)*abs(max(hedges))*0.05,
       labels = sprintf("%.3f", hedges), cex = 0.8)
  legend("bottomright", legend = sprintf("Global = %.3f", h_global),
         lty = 2, lwd = 2, bty = "n")

  # Plot Corrélations
  bp2 <- barplot(correls, col = "#538135", border = "white",
                 main = "Corrélation (rho_j) par niveau\nVarie selon l'horizon",
                 ylab = "rho_j", ylim = c(min(0, min(correls)*1.2), max(0, max(correls)*1.2)))
  abline(h = rho_global, col = "black", lwd = 2, lty = 2)
  abline(h = 0, col = "gray50")
  text(bp2, correls + sign(correls)*abs(max(correls))*0.05,
       labels = sprintf("%.3f", correls), cex = 0.8)
  legend("bottomright", legend = sprintf("Global = %.3f", rho_global),
         lty = 2, lwd = 2, bty = "n")

  if (save_fig) {
    dev.off()
    cat("Figure sauvée :", figname, "\n")
  }

  invisible(list(hedges = hedges, correls = correls))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 4 — Détection Crises via Énergie
# ─────────────────────────────────────────────────────────────

#' Détecte les régimes de crise avec la variance glissante des D_j
tp2_4_detection_crise <- function(dataset   = "sp500_gold",
                                   start     = "2006-01-01",
                                   end       = "2023-12-31",
                                   actif     = NULL,
                                   filt      = "d4",
                                   n_levels  = 4,
                                   window    = 60,
                                   save_fig  = FALSE,
                                   figname   = "tp2_4_crises.png") {

  cat(sprintf("\n[Téléchargement] %s...\n", dataset))
  df <- get_tp_dataset(dataset, start = start, end = end)

  if (is.null(actif)) actif <- colnames(df)[1]
  series <- as.numeric(df[[actif]])
  dates  <- as.Date(rownames(df))
  n      <- length(series)

  wt <- modwt(series, filter = filt, n.levels = n_levels, boundary = "periodic")

  # Variance glissante (rolling variance) -> "Énergie"
  roll_var <- function(x, w) {
    v <- rollapply(x, width = w, FUN = var, fill = NA, align = "right")
    return(v)
  }

  energies <- list()
  for (j in 1:n_levels) {
    energies[[paste0("D", j)]] <- roll_var(wt@W[[j]], window)
  }

  if (save_fig) png(figname, width = 1200, height = 250 * (n_levels + 2), res = 120)

  par(mfrow = c(n_levels + 2, 1), mar = c(2, 4, 2, 1), oma = c(2, 0, 3, 0))

  # Cumul prix
  idx_valid <- which(!is.na(df[[actif]]))
  cum_ret <- cumprod(1 + series[idx_valid])
  plot(dates[idx_valid], cum_ret, type = "l", col = "#1f4e79", log = "y",
       main = "Performance cumulée (log scale)", ylab = "Prix")
  grid(col = "gray90")

  plot(dates, series, type = "l", col = "gray40", lwd = 0.5,
       main = "Log-rendements bruts", ylab = "Ret")
  abline(h = 0, col = "black")
  grid(col = "gray90")

  clrs <- c("#c00000","#c55a11","#c7a800","#538135")
  for (j in 1:n_levels) {
    cname <- paste0("D", j)
    e <- energies[[cname]]
    clr <- clrs[j]
    plot(dates, e, type = "l", col = clr,
         main = sprintf("Énergie Ondelette %s (Fenêtre = %d j)", cname, window),
         ylab = "Variance loc.")

    # Seuil = 2 * median
    thresh <- 2 * median(e, na.rm = TRUE)
    abline(h = thresh, col = "black", lty = 2, lwd = 1.5)
    grid(col = "gray90")

    # Rapport textuel mini
    pct_crise <- sum(e > thresh, na.rm = TRUE) / length(na.omit(e)) * 100
    cat(sprintf("  %s : %.1f%% de la période en 'crise' (énergie > 2*médiane)\n", cname, pct_crise))
  }

  mtext(sprintf("Détection Crises via Énergie Ondelette — %s", actif),
        outer = TRUE, cex = 1.1, font = 2)

  if (save_fig) dev.off()
}


# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────

run_tp1_niveau2 <- function(save_all = FALSE) {
  cat("\n", strrep("=", 65), "\n")
  cat("  TP1 ONDELETTES — NIVEAU 2 : DONNÉES RÉELLES\n")
  cat(strrep("=", 65), "\n")

  cat("\n>>> EXERCICE 1 : Décomposition MODWT S&P 500\n")
  tp2_1_modwt_rendements(dataset = "sp500_gold", actif = "r_SP500",
                          save_fig = save_all, figname = "tp2_1_modwt.png")

  cat("\n>>> EXERCICE 2 : Variance par niveau (Panel)\n")
  tp2_2_variance_par_niveau(dataset = "multi_assets",
                             save_fig = save_all, figname = "tp2_2_var.png")

  cat("\n>>> EXERCICE 3 : Hedge Ratio S&P / Gold\n")
  tp2_3_hedge_ratio_echelle(dataset = "sp500_gold",
                             save_fig = save_all, figname = "tp2_3_hedge.png")

  cat("\n>>> EXERCICE 4 : Détection Crises 2008 & 2020\n")
  tp2_4_detection_crise(dataset = "sp500_gold", actif = "r_SP500",
                         save_fig = save_all, figname = "tp2_4_crises.png")

  cat("\n  TP1 NIVEAU 2 TERMINÉ.\n")
}

# Décommenter pour lancer :
# run_tp1_niveau2()
