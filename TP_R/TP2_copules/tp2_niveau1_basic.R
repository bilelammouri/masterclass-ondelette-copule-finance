# ================================================================
# TP2_copules/tp2_niveau1_basic.R
# NIVEAU 1 — BASIC : Intuition et visualisation des copules
#
# Objectifs :
#   1. Visualiser un nuage de rangs et identifier une copule
#   2. Simuler depuis les 4 familles (Gaussienne, Student, Clayton, Gumbel)
#   3. Visualiser la dépendance de queue graphiquement
#   4. Comparer l'impact du paramètre
#
# Package clé : copula
# ================================================================

suppressPackageStartupMessages({
  library(copula)
})

if (file.exists("../utils/data_loader.R")) {
  source("../utils/data_loader.R", local = TRUE)
} else if (file.exists("utils/data_loader.R")) {
  source("utils/data_loader.R", local = TRUE)
} else {
  stop("Impossible de trouver data_loader.R")
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 1 — Nuage de rangs et transformation
# ─────────────────────────────────────────────────────────────

#' Visualise la transformation des rendements bruts vers les rangs (copule)
tp_cop1_1_nuage_rangs <- function(copula   = "clayton",
                                   n        = 500,
                                   param    = 2.0,
                                   save_fig = FALSE,
                                   figname  = "cop1_1_nuage_rangs.png") {

  sim <- generate_bivariate_returns(n = n, copula_type = copula, param = param, seed = 42)
  u  <- sim$u
  v  <- sim$v
  r1 <- sim$r1
  r2 <- sim$r2

  td <- tail_dependence_empirical(u, v, q = 0.05)
  rho_p <- cor(r1, r2, method = "pearson")

  if (save_fig) png(figname, width = 1500, height = 500, res = 120)
  par(mfrow = c(1, 3), mar = c(4, 4, 3, 1), oma = c(1, 0, 3, 0))

  # Panel 1: Histogrammes marginaux
  hist(r1, breaks = 30, col = rgb(0.12, 0.3, 0.47, 0.5), border = "white",
       main = "1. Marginales (Distribution)", xlab = "Rendement", freq = FALSE)
  hist(r2, breaks = 30, col = rgb(0.75, 0, 0, 0.5), border = "white",
       add = TRUE, freq = FALSE)
  legend("topright", legend = c("Actif A", "Actif B"),
         fill = c(rgb(0.12, 0.3, 0.47, 0.5), rgb(0.75, 0, 0, 0.5)), bty = "n")

  # Panel 2: Nuage brut
  plot(r1, r2, pch = 20, col = rgb(0.2, 0.2, 0.2, 0.4),
       main = "2. Nuage brut (Rendements)", xlab = "r_A", ylab = "r_B")
  legend("topleft", legend = sprintf("Pearson = %.2f", rho_p), bty = "n")
  grid()

  # Panel 3: Copule (Rangs)
  clr <- switch(copula,
                "clayton" = "#c00000", "gumbel" = "#538135",
                "gaussian"= "#1f4e79", "student"= "#7030a0", "gray")

  plot(u, v, pch = 20, col = adjustcolor(clr, 0.4),
       main = sprintf("3. Copule %s (Rangs)", toupper(copula)),
       xlab = "u = Rang(r_A)", ylab = "v = Rang(r_B)",
       xlim = c(0, 1), ylim = c(0, 1))

  rect(0, 0, 0.05, 0.05, col = rgb(1,0,0,0.2), border = NA)
  rect(0.95, 0.95, 1, 1, col = rgb(0,1,0,0.2), border = NA)

  text(0.1, 0.15, sprintf("lambda_L = %.2f", td$lambda_L), col = "red", font = 2)
  text(0.9, 0.85, sprintf("lambda_U = %.2f", td$lambda_U), col = "darkgreen", font = 2)
  legend("bottomright", legend = sprintf("Kendall = %.2f", td$kendall), bty = "n")
  grid()

  mtext(sprintf("Transformation vers l'espace de Copule — N=%d", n),
        outer = TRUE, font = 2, cex = 1.2)

  if (save_fig) dev.off()

  cat("\n=== RÉSULTATS ===\n")
  cat(sprintf("Copule : %s | Param = %.2f\n", toupper(copula), param))
  cat(sprintf("Pearson : %.3f\nKendall : %.3f\nSpearman: %.3f\n",
              rho_p, td$kendall, td$spearman))
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 2 — Comparaison des 4 familles
# ─────────────────────────────────────────────────────────────

#' Simule et compare les 4 familles de copules
tp_cop1_2_simuler_copules <- function(n = 800, save_fig = FALSE, figname = "cop1_2_familles.png") {

  cops <- list(
    list(name="gaussian", param=0.65, title="Gaussienne (rho=0.65)\nPas de dépendance extrême", col="#1f4e79"),
    list(name="student",  param=0.65, title="Student (rho=0.65, nu=4)\nDépendance symétrique", col="#7030a0"),
    list(name="clayton",  param=2.0,  title="Clayton (alpha=2)\nDépendance à la BAISSE", col="#c00000"),
    list(name="gumbel",   param=2.0,  title="Gumbel (alpha=2)\nDépendance à la HAUSSE", col="#538135")
  )

  if (save_fig) png(figname, width = 1000, height = 1000, res = 120)
  par(mfrow = c(2, 2), mar = c(4, 4, 3, 1), oma = c(1, 0, 3, 0))

  for (c in cops) {
    sim <- generate_bivariate_returns(n, c$name, param=c$param, nu=4, seed=123)
    td  <- tail_dependence_empirical(sim$u, sim$v)

    plot(sim$u, sim$v, pch=20, col=adjustcolor(c$col, 0.3),
         main=c$title, xlab="u", ylab="v", xlim=c(0,1), ylim=c(0,1))
    rect(0, 0, 0.05, 0.05, col=rgb(1,0,0,0.2), border=NA)
    rect(0.95, 0.95, 1, 1, col=rgb(0,1,0,0.2), border=NA)

    legend("bottomright", legend=sprintf("tau = %.2f\nlam_L = %.2f\nlam_U = %.2f",
                                         td$kendall, td$lambda_L, td$lambda_U),
           bty="n", cex=0.9, text.col=c$col)
    grid()
  }

  mtext("Les 4 Familles de Copules Fondamentales", outer = TRUE, font = 2, cex = 1.2)
  if (save_fig) dev.off()
}


# ─────────────────────────────────────────────────────────────
# EXERCICE 3 — Impact du paramètre
# ─────────────────────────────────────────────────────────────

#' Visualise l'impact du paramètre sur la dépendance
tp_cop1_3_impact_parametre <- function(copula="clayton", params=c(0.5, 1.5, 3.0, 8.0), n=600) {
  par(mfrow=c(2,2), mar=c(3,3,2,1), oma=c(0,0,2,0))
  for (p in params) {
    sim <- generate_bivariate_returns(n, copula, param=p, seed=42)
    td <- tail_dependence_empirical(sim$u, sim$v)
    plot(sim$u, sim$v, pch=20, col=adjustcolor("#2171b5", 0.3),
         main=sprintf("Param = %.1f | lam_L = %.2f", p, td$lambda_L),
         xlab="", ylab="", xlim=c(0,1), ylim=c(0,1))
    grid()
  }
  mtext(sprintf("Impact du Paramètre — Copule %s", toupper(copula)), outer=TRUE, font=2)
}


# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────
run_tp2_niveau1 <- function(save_all = FALSE) {
  cat("\n=== TP2 NIVEAU 1 : BASIC ===\n")
  tp_cop1_1_nuage_rangs(save_fig = save_all)
  tp_cop1_2_simuler_copules(save_fig = save_all)
  # tp_cop1_3_impact_parametre()
}
# run_tp2_niveau1()
