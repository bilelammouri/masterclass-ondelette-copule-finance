# ================================================================
# TP2_copules/tp2_niveau2_estimation.R
# NIVEAU 2 — ESTIMATION SUR DONNÉES RÉELLES
#
# Objectifs :
#   1. Transformer les rendements réels en pseudo-observations
#   2. Estimer les paramètres des copules (Méthode IFM / MLE)
#   3. Sélection de modèle via AIC / BIC
#
# Package clé : copula, VineCopula (optionnel pour sélection auto)
# ================================================================

suppressPackageStartupMessages({
  library(copula)
  library(quantmod)
})

if (file.exists("../utils/data_loader.R")) {
  source("../utils/data_loader.R", local = TRUE)
} else if (file.exists("utils/data_loader.R")) {
  source("utils/data_loader.R", local = TRUE)
} else {
  stop("Impossible de trouver data_loader.R")
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — Pseudo-observations sur données réelles
# ─────────────────────────────────────────────────────────────

#' Transforme les données réelles en rangs et visualise
tp_cop2_1_pseudo_observations <- function(dataset = "sp500_gold",
                                           start = "2008-01-01",
                                           end = "2023-12-31",
                                           save_fig = FALSE,
                                           figname = "cop2_1_pseudo.png") {

  df <- get_tp_dataset(dataset, start = start, end = end)
  U  <- compute_pseudo_obs(df)

  u <- U[[1]]
  v <- U[[2]]

  td <- tail_dependence_empirical(u, v)

  if (save_fig) png(figname, width = 1200, height = 600, res = 120)
  par(mfrow = c(1, 2), mar = c(4, 4, 3, 1), oma = c(0, 0, 2, 0))

  # Nuage
  plot(u, v, pch = 20, col = adjustcolor("#1f4e79", 0.3),
       main = "Nuage de rangs empirique", xlab = colnames(U)[1], ylab = colnames(U)[2])
  rect(0, 0, 0.05, 0.05, col=rgb(1,0,0,0.2), border=NA)
  rect(0.95, 0.95, 1, 1, col=rgb(0,1,0,0.2), border=NA)
  legend("bottomright", legend=sprintf("lam_L = %.3f\nlam_U = %.3f\nKendall = %.3f",
                                       td$lambda_L, td$lambda_U, td$kendall), bty="n")

  # Heatmap
  smoothScatter(u, v, main="Densité Empirique (Heatmap)",
                colramp = colorRampPalette(c("white", "yellow", "red", "darkred")),
                xlab=colnames(U)[1], ylab=colnames(U)[2])

  mtext(sprintf("Pseudo-observations — %s", dataset), outer=TRUE, font=2)
  if (save_fig) dev.off()

  invisible(U)
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — Estimation MLE + AIC/BIC
# ─────────────────────────────────────────────────────────────

#' Estime les 5 familles de copules par Maximum de Vraisemblance (MLE)
tp_cop2_2_estimer_copule_mle <- function(dataset = "sp500_gold",
                                          start = "2008-01-01",
                                          end = "2023-12-31",
                                          save_fig = FALSE,
                                          figname = "cop2_2_aic_bic.png") {

  df <- get_tp_dataset(dataset, start = start, end = end)
  U  <- compute_pseudo_obs(df)
  u_mat <- as.matrix(U)

  cops <- list(
    Gaussian = normalCopula(dim=2),
    Student  = tCopula(dim=2),
    Clayton  = claytonCopula(dim=2),
    Gumbel   = gumbelCopula(dim=2),
    Frank    = frankCopula(dim=2)
  )

  results <- data.frame(Copula=character(), LogLik=numeric(),
                        AIC=numeric(), BIC=numeric(),
                        stringsAsFactors=FALSE)

  cat("\n=== Estimation MLE (Méthode IFM) ===\n")

  for (name in names(cops)) {
    tryCatch({
      fit <- fitCopula(cops[[name]], data = u_mat, method = "ml")
      ll  <- fit@loglik
      k   <- length(fit@estimate)
      n   <- nrow(u_mat)
      aic <- -2*ll + 2*k
      bic <- -2*ll + k*log(n)

      results <- rbind(results, data.frame(
        Copula = name, LogLik = ll, AIC = aic, BIC = bic,
        Param = paste(round(fit@estimate, 3), collapse=", ")
      ))
      cat(sprintf("  %-10s : AIC=%.1f | BIC=%.1f\n", name, aic, bic))
    }, error = function(e) {
      cat(sprintf("  %-10s : ÉCHEC\n", name))
    })
  }

  results <- results[order(results$AIC), ]
  best <- results$Copula[1]
  cat(sprintf("\n  => Meilleure copule : %s\n", best))

  if (save_fig) png(figname, width = 1000, height = 500, res = 120)
  par(mfrow = c(1, 2), mar=c(4, 6, 3, 2))

  clrs <- ifelse(results$Copula == best, "#c00000", "#1f4e79")

  barplot(results$AIC, names.arg=results$Copula, horiz=TRUE, las=1, col=clrs,
          main="AIC (plus bas = meilleur)", xlab="AIC", border="white")
  barplot(results$BIC, names.arg=results$Copula, horiz=TRUE, las=1, col=clrs,
          main="BIC (plus bas = meilleur)", xlab="BIC", border="white")

  if (save_fig) dev.off()

  invisible(results)
}


# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────
run_tp2_niveau2 <- function(save_all = FALSE) {
  cat("\n=== TP2 NIVEAU 2 : ESTIMATION ===\n")
  tp_cop2_1_pseudo_observations(save_fig=save_all)
  tp_cop2_2_estimer_copule_mle(save_fig=save_all)
}
