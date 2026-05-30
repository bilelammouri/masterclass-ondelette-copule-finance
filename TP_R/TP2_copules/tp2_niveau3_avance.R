# ================================================================
# TP2_copules/tp2_niveau3_avance.R
# NIVEAU 3 — AVANCÉ : VaR Copule, DCC dynamique
#
# Objectifs :
#   1. Calculer la VaR et ES avec une copule (Monte Carlo)
#   2. Comparer avec la VaR Gaussienne classique
#   3. Estimer une copule dynamique (DCC rolling window)
#
# Package clé : copula, zoo
# ================================================================

suppressPackageStartupMessages({
  library(copula)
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
# EXERCICE 1 — VaR Copule vs VaR Gaussienne (Monte Carlo)
# ─────────────────────────────────────────────────────────────

#' VaR et Expected Shortfall : Gaussien vs Copule Clayton
tp_cop3_1_var_monte_carlo <- function(dataset = "sp500_gold",
                                       alpha_cop = 1.5,
                                       n_sim = 50000,
                                       save_fig = FALSE,
                                       figname = "cop3_1_var.png") {

  df <- get_tp_dataset(dataset)
  r1 <- as.numeric(df[[1]])
  r2 <- as.numeric(df[[2]])

  mu1 <- mean(r1); sig1 <- sd(r1)
  mu2 <- mean(r2); sig2 <- sd(r2)
  rho <- cor(r1, r2)
  w <- c(0.5, 0.5)

  # 1. Méthode Gaussienne
  library(MASS)
  cov_mat <- matrix(c(sig1^2, rho*sig1*sig2, rho*sig1*sig2, sig2^2), 2, 2)
  set.seed(42)
  sim_g <- mvrnorm(n_sim, c(mu1, mu2), cov_mat)
  port_g <- sim_g[,1]*w[1] + sim_g[,2]*w[2]

  # 2. Méthode Copule Clayton + Marginales Student
  cop <- claytonCopula(param = alpha_cop, dim = 2)
  set.seed(42)
  uv <- rCopula(n_sim, cop)
  sim_c1 <- mu1 + sig1 * scale(qt(uv[,1], df = 5))
  sim_c2 <- mu2 + sig2 * scale(qt(uv[,2], df = 5))
  port_c <- sim_c1*w[1] + sim_c2*w[2]

  # Calcul VaR et ES
  levels <- c(0.05, 0.01)
  res <- data.frame(Niveau=numeric(), VaR_G=numeric(), ES_G=numeric(),
                    VaR_C=numeric(), ES_C=numeric(), Surplus=numeric())

  for (lvl in levels) {
    q_g <- quantile(port_g, lvl)
    es_g <- mean(port_g[port_g <= q_g])

    q_c <- quantile(port_c, lvl)
    es_c <- mean(port_c[port_c <= q_c])

    surplus <- abs(q_c - q_g)/abs(q_g) * 100
    res <- rbind(res, data.frame(Niveau=lvl, VaR_G=q_g, ES_G=es_g,
                                 VaR_C=q_c, ES_C=es_c, Surplus=surplus))
  }

  cat("\n=== VaR & ES (Gaussien vs Copule) ===\n")
  print(res, digits = 4)

  if (save_fig) png(figname, width = 1000, height = 600, res=120)
  par(mfrow=c(1,1), mar=c(4,4,3,1))

  dens_g <- density(port_g)
  dens_c <- density(port_c)
  plot(dens_g, col="#1f4e79", lwd=2, xlim=c(min(port_c), 0.05),
       main="Distribution des rendements simulés", xlab="Rendement")
  lines(dens_c, col="#c00000", lwd=2)

  abline(v=res$VaR_G[1], col="#1f4e79", lty=2)
  abline(v=res$VaR_C[1], col="#c00000", lty=2)

  legend("topleft", legend=c("Gaussienne", "Copule Clayton (Queues épaisses)"),
         col=c("#1f4e79", "#c00000"), lwd=2, bty="n")

  if (save_fig) dev.off()
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — Copule Dynamique (Rolling Window)
# ─────────────────────────────────────────────────────────────

#' Estime le paramètre alpha de Clayton sur une fenêtre glissante
tp_cop3_2_copule_dynamique <- function(dataset = "sp500_gold", window = 120,
                                        save_fig = FALSE, figname = "cop3_2_dcc.png") {

  df <- get_tp_dataset(dataset)
  U  <- compute_pseudo_obs(df)
  dates <- as.Date(rownames(df))
  n <- nrow(U)

  alphas <- rep(NA, n)
  lambda_L <- rep(NA, n)

  cat(sprintf("\n=== Copule Dynamique (Rolling window = %d jours) ===\n", window))
  cat("Estimation en cours...\n")

  for (i in window:n) {
    u_w <- as.matrix(U[(i-window+1):i, ])
    tryCatch({
      fit <- fitCopula(claytonCopula(dim=2), data=u_w, method="ml")
      a <- fit@estimate[1]
      alphas[i] <- a
      lambda_L[i] <- 2^(-1/max(a, 0.01))
    }, error = function(e) {})
  }

  if (save_fig) png(figname, width = 1200, height = 800, res=120)
  par(mfrow=c(3,1), mar=c(2,4,2,1), oma=c(2,0,2,0))

  plot(dates, df[[1]], type="l", col="#1f4e79", main="Rendements Actif 1")
  grid()

  plot(dates, alphas, type="l", col="#c00000", main="Paramètre Alpha (Clayton) au cours du temps",
       ylab="Alpha_t")
  abline(h=median(alphas, na.rm=TRUE), lty=2)
  grid()

  plot(dates, lambda_L, type="l", col="#7030a0", main="Probabilité de double krach (Lambda_L)",
       ylab="Lambda_L(t)", ylim=c(0,1))
  abline(h=0.5, col="red", lty=2)
  grid()

  mtext("Modèle DCC Copula simplifié (Rolling Window)", outer=TRUE, font=2)
  if (save_fig) dev.off()
}


run_tp2_niveau3 <- function(save_all = FALSE) {
  cat("\n=== TP2 NIVEAU 3 : AVANCÉ ===\n")
  tp_cop3_1_var_monte_carlo(save_fig=save_all)
  tp_cop3_2_copule_dynamique(save_fig=save_all)
}
