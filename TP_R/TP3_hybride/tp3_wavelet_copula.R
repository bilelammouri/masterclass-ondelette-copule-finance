# ================================================================
# TP3_hybride/tp3_wavelet_copula.R
# NIVEAU AVANCÉ — Pipeline complet Wavelet-Copula
#
# Objectifs :
#   1. Décomposer MODWT les rendements de 2 actifs
#   2. Estimer une copule de Clayton par niveau de décomposition
#   3. Comparer avec la copule sur données brutes
#
# Packages : wavelets, copula
# ================================================================

suppressPackageStartupMessages({
  library(wavelets)
  library(copula)
})

tryCatch({
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    current_dir <- dirname(rstudioapi::getSourceEditorContext()$path)
    if (!is.null(current_dir)) setwd(current_dir)
  }
}, error = function(e) {})

if (file.exists("../utils/data_loader.R")) {
  source("../utils/data_loader.R", local = TRUE)
} else if (file.exists("utils/data_loader.R")) {
  source("utils/data_loader.R", local = TRUE)
} else {
  stop("Impossible de trouver data_loader.R")
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — Pipeline complet Wavelet-Copula
# ─────────────────────────────────────────────────────────────

#' Pipeline complet MODWT + Copule
tp3_1_pipeline_wavelet_copula <- function(dataset = "sp500_gold",
                                           start = "2005-01-01",
                                           end = "2023-12-31",
                                           filt = "d4",
                                           max_level = 5,
                                           save_fig = FALSE,
                                           figname = "tp3_1_pipeline.png") {

  cat(sprintf("\n[Téléchargement] %s...\n", dataset))
  df <- get_tp_dataset(dataset, start = start, end = end)

  r1 <- as.numeric(df[[1]])
  r2 <- as.numeric(df[[2]])
  n <- length(r1)

  # 1. Estimation brute
  U_raw <- compute_pseudo_obs(df)
  fit_raw <- fitCopula(claytonCopula(dim=2), as.matrix(U_raw), method="ml")
  alpha_raw <- fit_raw@estimate[1]
  lam_raw <- 2^(-1/max(alpha_raw, 0.01))

  # 2. Décomposition MODWT
  wt1 <- modwt(r1, filter=filt, n.levels=max_level, boundary="periodic")
  wt2 <- modwt(r2, filter=filt, n.levels=max_level, boundary="periodic")

  results <- data.frame(Niveau=character(), Alpha=numeric(), Lambda_L=numeric(), stringsAsFactors=FALSE)

  cat("\n=== Estimation par niveau d'ondelette ===\n")
  cat(sprintf("  Brut : Alpha = %.3f | Lambda_L = %.3f\n", alpha_raw, lam_raw))

  for (j in 1:max_level) {
    d1 <- wt1@W[[j]]; d2 <- wt2@W[[j]]
    uj <- rank(d1)/(n+1); vj <- rank(d2)/(n+1)

    tryCatch({
      fit_j <- fitCopula(claytonCopula(dim=2), cbind(uj, vj), method="ml")
      a_j <- fit_j@estimate[1]
      l_j <- 2^(-1/max(a_j, 0.01))
      results <- rbind(results, data.frame(Niveau=paste0("D", j), Alpha=a_j, Lambda_L=l_j))
      cat(sprintf("  D%d   : Alpha = %.3f | Lambda_L = %.3f\n", j, a_j, l_j))
    }, error = function(e) {
      cat(sprintf("  D%d   : Échec estimation\n", j))
    })
  }

  if (save_fig) png(figname, width=1200, height=500, res=120)
  par(mfrow=c(1,2), mar=c(4,4,3,1))

  bp1 <- barplot(results$Alpha, names.arg=results$Niveau, col="#c00000",
                 main="Paramètre Alpha (Clayton) par niveau", ylab="Alpha_j", ylim=c(0, max(results$Alpha, alpha_raw)*1.2))
  abline(h=alpha_raw, lty=2, lwd=2)
  text(bp1, results$Alpha+0.1, round(results$Alpha,2))

  bp2 <- barplot(results$Lambda_L, names.arg=results$Niveau, col="#7030a0",
                 main="Dépendance extrême (Lambda_L) par niveau", ylab="Lambda_L_j", ylim=c(0, 1.0))
  abline(h=lam_raw, lty=2, lwd=2)
  abline(h=0.5, col="red", lty=3)
  text(bp2, results$Lambda_L+0.05, round(results$Lambda_L,2))

  if (save_fig) dev.off()
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — Comparaison Brut vs Filtré
# ─────────────────────────────────────────────────────────────

tp3_2_compare_brut_vs_filtre <- function(dataset = "sp500_gold", target_level = 3, filt = "d4") {
  df <- get_tp_dataset(dataset)
  r1 <- as.numeric(df[[1]])
  r2 <- as.numeric(df[[2]])
  n <- length(r1)

  U_raw <- compute_pseudo_obs(df)

  wt1 <- modwt(r1, filter=filt, n.levels=max(target_level, 3), boundary="periodic")
  wt2 <- modwt(r2, filter=filt, n.levels=max(target_level, 3), boundary="periodic")

  uj <- rank(wt1@W[[target_level]])/(n+1)
  vj <- rank(wt2@W[[target_level]])/(n+1)

  par(mfrow=c(1,2), mar=c(4,4,3,1))
  plot(U_raw[[1]], U_raw[[2]], pch=20, col=adjustcolor("#1f4e79",0.3),
       main="Nuage de rangs : Brut", xlab="u", ylab="v")
  plot(uj, vj, pch=20, col=adjustcolor("#c00000",0.3),
       main=sprintf("Nuage de rangs : D%d", target_level), xlab="u", ylab="v")
}

run_tp3_hybride <- function(save_all = FALSE) {
  cat("\n=== TP3 HYBRIDE : WAVELET-COPULA ===\n")
  tp3_1_pipeline_wavelet_copula(save_fig=save_all)
  # tp3_2_compare_brut_vs_filtre()
}
