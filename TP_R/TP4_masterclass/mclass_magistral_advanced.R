# ================================================================
# TP4_masterclass/mclass_magistral_advanced.R
# MODULE 4 — MASTERCLASS : Protocole Académique en Traitement
#            du Signal Financier
#
# Pipeline :
#   STEP 1 : Téléchargement (quantmod)
#   STEP 2 : Présentation graphique
#   STEP 3 : Stationnarité (test ADF)
#   STEP 4 : Modélisation GARCH(1,1) (rugarch)
#   STEP 5 : MODWT / MRA (wavelets)
#   STEP 6 : Wavelet Coherence (biwavelet)
#   STEP 7 : Copules (copula)
#
# Ce module respecte rigoureusement les étapes d'une recherche
# scientifique en soulignant avantages et limites de chaque méthode.
#
# Packages requis :
#   install.packages(c("quantmod","rugarch","wavelets",
#                      "biwavelet","copula","tseries","xts"))
# ================================================================

suppressPackageStartupMessages({
  library(quantmod)
  library(rugarch)
  library(wavelets)
  library(biwavelet)
  library(copula)
  library(tseries)
  library(xts)
})

# ─────────────────────────────────────────────────────────────
# OUTILS MATHÉMATIQUES — Copules
# ─────────────────────────────────────────────────────────────

#' Densité copule Gaussienne (clip aux bords)
gaussian_copula_density <- function(u, v, rho) {
  u <- pmax(pmin(u, 1 - 1e-4), 1e-4)
  v <- pmax(pmin(v, 1 - 1e-4), 1e-4)
  x <- qnorm(u); y <- qnorm(v)
  (1 / sqrt(1 - rho^2)) *
    exp(-(rho^2 * (x^2 + y^2) - 2 * rho * x * y) / (2 * (1 - rho^2)))
}

#' Log-vraisemblance négative — Copule Gaussienne
gaussian_loglik <- function(rho, u, v) {
  if (abs(rho) >= 0.99) return(Inf)
  den <- gaussian_copula_density(u, v, rho)
  den <- pmax(den, 1e-10)
  -sum(log(den))
}

#' Densité copule Clayton
clayton_copula_density <- function(u, v, theta) {
  u <- pmax(pmin(u, 1 - 1e-4), 1e-4)
  v <- pmax(pmin(v, 1 - 1e-4), 1e-4)
  tmp <- u^(-theta) + v^(-theta) - 1
  tmp <- pmax(tmp, 1e-10)
  (1 + theta) * (u * v)^(-theta - 1) * tmp^(-2 - 1/theta)
}

#' Log-vraisemblance négative — Copule Clayton
clayton_loglik <- function(theta, u, v) {
  if (theta <= 0.01) return(Inf)
  den <- clayton_copula_density(u, v, theta)
  den <- pmax(den, 1e-10)
  -sum(log(den))
}


# ─────────────────────────────────────────────────────────────
# STEP 1 : TÉLÉCHARGEMENT DES SÉRIES
# ─────────────────────────────────────────────────────────────

step1_download_series <- function(start = "2015-01-01", end = "2024-01-01") {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 1: TÉLÉCHARGEMENT DES SÉRIES (quantmod)\n")
  cat(strrep("=", 60), "\n")

  tickers <- c(Gold = "GC=F", Oil = "CL=F", EURUSD = "EURUSD=X",
               Google = "GOOGL", Amazon = "AMZN")

  cat("  Téléchargement : Or, Pétrole, EUR/USD, Google, Amazon...\n")

  prices_list <- lapply(names(tickers), function(nm) {
    tryCatch({
      sym <- tickers[nm]
      getSymbols(sym, src = "yahoo", from = start, to = end,
                 auto.assign = FALSE, warnings = FALSE)[, 6]  # Adj Close
    }, error = function(e) {
      cat(sprintf("  [!] Échec téléchargement %s : %s\n", nm, e$message))
      NULL
    })
  })
  names(prices_list) <- names(tickers)

  # Retrait des NULL
  prices_list <- Filter(Negate(is.null), prices_list)

  # Alignement et fusion
  prices <- do.call(merge, prices_list)
  colnames(prices) <- names(prices_list)
  prices <- na.omit(prices)

  # Log-rendements
  returns <- diff(log(prices))
  returns <- na.omit(returns)

  cat(sprintf("  > Succès : %d observations récupérées.\n", nrow(returns)))
  cat("\n  ✔ AVANTAGES : Données réelles reflétant la dynamique de marché.\n")
  cat("  ⚠ LIMITES   : Synchronisation imparfaite selon les places boursières.\n")

  list(prices = prices, returns = returns)
}


# ─────────────────────────────────────────────────────────────
# STEP 2 : PRÉSENTATION GRAPHIQUE
# ─────────────────────────────────────────────────────────────

step2_presentation_graphique <- function(prices, returns, save_fig = FALSE) {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 2: PRÉSENTATION GRAPHIQUE DES SÉRIES\n")
  cat(strrep("=", 60), "\n")

  if (save_fig) png("step2_presentation.png", width = 1200, height = 800, res = 120)

  par(mfrow = c(2, 1), mar = c(4, 4, 3, 2))

  # Prix normalisés (base 100)
  prices_norm <- sweep(prices, 2, as.numeric(prices[1, ]), FUN = "/") * 100
  cols <- c("#1f4e79","#c00000","#538135","#c55a11","#7030a0")
  matplot(index(prices_norm), coredata(prices_norm),
          type = "l", lty = 1, lwd = 1.5, col = cols,
          xlab = "Date", ylab = "Valeur (Base 100)",
          main = "Prix Normalisés (Base 100) — Identification des Tendances")
  legend("topleft", legend = colnames(prices_norm), col = cols,
         lty = 1, lwd = 1.5, bty = "n", cex = 0.8)
  grid(col = "gray90")

  # Log-rendements Oil et Gold
  if (all(c("Oil", "Gold") %in% colnames(returns))) {
    plot(index(returns), coredata(returns[, "Oil"]),
         type = "l", col = "gray40", lwd = 0.7, alpha = 0.7,
         xlab = "Date", ylab = "Log-Rendement",
         main = "Log-Rendements Continus — Clusters de Volatilité")
    lines(index(returns), coredata(returns[, "Gold"]), col = "gold", lwd = 1.0)
    legend("topleft", legend = c("Oil Returns", "Gold Returns"),
           col = c("gray40", "gold"), lty = 1, bty = "n", cex = 0.8)
    grid(col = "gray90")
  }

  if (save_fig) dev.off()

  cat("  > Graphique généré.\n")
  cat("  ✔ AVANTAGES : Identification visuelle des régimes de crise (ex: 2020).\n")
  cat("  ⚠ LIMITES   : Analyse purement visuelle, subjective.\n")
}


# ─────────────────────────────────────────────────────────────
# STEP 3 : STATIONNARITÉ — TEST ADF
# ─────────────────────────────────────────────────────────────

step3_stationarity <- function(returns) {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 3: STATIONNARITÉ ET STABILITÉ (Test ADF)\n")
  cat(strrep("=", 60), "\n")

  cat(sprintf("%-10s | %-10s | %-10s | %-20s\n",
              "Actif", "ADF Stat", "p-value", "Conclusion"))
  cat(strrep("-", 55), "\n")

  for (col in colnames(returns)) {
    x   <- na.omit(coredata(returns[, col]))
    res <- tryCatch(adf.test(x), error = function(e) NULL)
    if (is.null(res)) {
      cat(sprintf("%-10s | %-10s | %-10s | %-20s\n",
                  col, "NA", "NA", "Erreur ADF"))
      next
    }
    stat       <- round(res$statistic, 3)
    pval       <- res$p.value
    conclusion <- if (pval < 0.05) "Stationnaire I(0)" else "Non Stationnaire"
    cat(sprintf("%-10s | %-10.3f | %-10.3e | %-20s\n",
                col, stat, pval, conclusion))
  }

  cat("\n  ✔ AVANTAGES : Test rigoureux validant l'utilisation des modèles GARCH.\n")
  cat("  ⚠ LIMITES   : Faible puissance contre les ruptures structurelles.\n")
}


# ─────────────────────────────────────────────────────────────
# STEP 4 : MODÉLISATION GARCH(1,1)
# ─────────────────────────────────────────────────────────────

step4_garch_modeling <- function(returns, save_fig = FALSE) {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 4: MODÉLISATION GARCH (Filtrage Volatilité)\n")
  cat(strrep("=", 60), "\n")

  cat("  Ajustement GARCH(1,1) avec distribution de Student...\n")

  spec <- ugarchspec(
    variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
    mean.model     = list(armaOrder = c(0, 0), include.mean = TRUE),
    distribution.model = "std"
  )

  vols         <- xts(matrix(NA, nrow = nrow(returns), ncol = ncol(returns)),
                       order.by = index(returns))
  colnames(vols) <- colnames(returns)
  std_residuals <- vols

  for (col in colnames(returns)) {
    y <- coredata(returns[, col]) * 100
    tryCatch({
      fit      <- ugarchfit(spec = spec, data = y, solver = "hybrid")
      vols[, col]          <- sigma(fit) / 100
      std_residuals[, col] <- residuals(fit, standardize = TRUE)
      cat(sprintf("  %-10s : GARCH ajusté (omega=%.4f, alpha=%.4f, beta=%.4f)\n",
                  col,
                  coef(fit)["omega"],
                  coef(fit)["alpha1"],
                  coef(fit)["beta1"]))
    }, error = function(e) {
      cat(sprintf("  %-10s : Échec GARCH — %s\n", col, e$message))
      vols[, col]          <<- abs(coredata(returns[, col]))
      std_residuals[, col] <<- coredata(returns[, col])
    })
  }

  # Graphique pour Oil
  if ("Oil" %in% colnames(returns)) {
    if (save_fig) png("step4_garch.png", width = 1100, height = 400, res = 120)
    par(mar = c(4, 4, 3, 2))
    plot(index(returns), abs(coredata(returns[, "Oil"])),
         type = "l", col = "gray60", lwd = 0.8,
         xlab = "Date", ylab = "Amplitude",
         main = "Modélisation GARCH(1,1) du Pétrole (Volatilité Conditionnelle)")
    lines(index(vols), coredata(vols[, "Oil"]), col = "red", lwd = 1.5)
    legend("topright", legend = c("|Rendements Oil|", "Volatilité Cond. GARCH"),
           col = c("gray60", "red"), lty = 1, bty = "n", cex = 0.8)
    grid(col = "gray90")
    if (save_fig) dev.off()
  }

  cat("\n  ✔ AVANTAGES : Blanchit les séries de l'hétéroscédasticité.\n")
  cat("  ⚠ LIMITES   : GARCH symétrique ne capture pas l'effet de levier.\n")

  std_residuals
}


# ─────────────────────────────────────────────────────────────
# STEP 5 : MODWT / MRA
# ─────────────────────────────────────────────────────────────

step5_modwt_mra <- function(std_residuals, save_fig = FALSE) {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 5: DÉCOMPOSITION MODWT (Multi-Resolution Analysis)\n")
  cat(strrep("=", 60), "\n")

  target <- if ("Google" %in% colnames(std_residuals)) "Google" else
              colnames(std_residuals)[1]
  sig    <- as.numeric(na.omit(coredata(std_residuals[, target])))
  n      <- length(sig)
  level  <- 4
  filt   <- "sym4"

  cat(sprintf("  Focus sur '%s' (N=%d)\n", target, n))

  # MODWT via package wavelets
  wt <- modwt(sig, filter = filt, n.levels = level, boundary = "periodic")

  # Extraction des composantes
  D1 <- wt@W[[1]]; D2 <- wt@W[[2]]
  D3 <- wt@W[[3]]; D4 <- wt@W[[4]]
  A4 <- wt@V[[4]]

  t_axis <- index(std_residuals)[1:n]

  if (save_fig) png("step5_modwt.png", width = 1100, height = 1100, res = 120)

  par(mfrow = c(6, 1), mar = c(2, 4, 1.5, 1), oma = c(2, 0, 3, 0))
  plot(t_axis, sig[1:n], type = "l", col = "black", lwd = 0.8,
       ylab = "Signal", main = "", xaxt = "n")
  for (comp_data in list(
    list(D1, "#1f4e79", "D1 (2-4 j)"),
    list(D2, "#c00000", "D2 (4-8 j)"),
    list(D3, "#c55a11", "D3 (8-16 j)"),
    list(D4, "#538135", "D4 (16-32 j)"),
    list(A4, "#7030a0", "A4 (>32 j)")
  )) {
    d_vec <- as.numeric(comp_data[[1]])[1:n]
    clr   <- comp_data[[2]]
    lbl   <- comp_data[[3]]
    plot(t_axis, d_vec, type = "l", col = clr, lwd = 0.8,
         ylab = lbl, main = "", xaxt = "n")
    abline(h = 0, lty = 2, col = "gray60")
    grid(col = "gray95")
  }
  axis.Date(1, at = pretty(t_axis))
  mtext(sprintf("MRA (MODWT) — %s (Filtre %s)", target, filt),
        outer = TRUE, cex = 1.1, font = 2)

  if (save_fig) dev.off()

  # Extraction D2 et D4 pour tout le portfolio
  dict_d2 <- list(); dict_d4 <- list()
  for (col in colnames(std_residuals)) {
    s    <- as.numeric(na.omit(coredata(std_residuals[, col])))
    wt_c <- modwt(s, filter = filt, n.levels = level, boundary = "periodic")
    dict_d2[[col]] <- as.numeric(wt_c@W[[2]])[1:n]
    dict_d4[[col]] <- as.numeric(wt_c@W[[4]])[1:n]
  }

  df_d2 <- as.data.frame(dict_d2)
  df_d4 <- as.data.frame(dict_d4)

  cat("  > MRA générée avec succès.\n")
  cat("  ✔ AVANTAGES : Alignement temporel parfait (MODWT), sépare bruit et fondamentaux.\n")
  cat("  ⚠ LIMITES   : Effets de bord gérés par padding périodique.\n")

  list(df_d2 = df_d2, df_d4 = df_d4,
       dates = index(std_residuals)[1:n])
}


# ─────────────────────────────────────────────────────────────
# STEP 6 : WAVELET COHERENCE (WTC)
# ─────────────────────────────────────────────────────────────

step6_wtc_modeling <- function(std_residuals, save_fig = FALSE) {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 6: WAVELET COHERENCE BIVARIÉE (WTC)\n")
  cat(strrep("=", 60), "\n")

  cols_avail <- intersect(c("Gold", "Oil"), colnames(std_residuals))
  if (length(cols_avail) < 2) {
    cat("  [!] Gold ou Oil manquant — utilisation des 2 premières colonnes.\n")
    cols_avail <- colnames(std_residuals)[1:2]
  }

  y1 <- as.numeric(na.omit(coredata(std_residuals[, cols_avail[1]])))
  y2 <- as.numeric(na.omit(coredata(std_residuals[, cols_avail[2]])))
  n  <- min(length(y1), length(y2))
  y1 <- y1[1:n]; y2 <- y2[1:n]

  cat(sprintf("  Calcul WTC entre %s et %s (Résidus GARCH)...\n",
              cols_avail[1], cols_avail[2]))

  t_seq <- seq_len(n)
  d1    <- cbind(t_seq, y1)
  d2    <- cbind(t_seq, y2)

  wtc_res <- wtc(d1, d2, nrands = 0, mother = "morlet")

  if (save_fig) png("step6_wtc.png", width = 1100, height = 600, res = 120)

  par(oma = c(0, 0, 2, 1), mar = c(4, 4, 2, 1))
  plot(wtc_res,
       type       = "power.corr",
       plot.cb    = TRUE,
       plot.phase = TRUE,
       arrow.lwd  = 0.03,
       arrow.len  = 0.06,
       arrow.cutoff = 0.5,
       main       = sprintf("Wavelet Coherence : %s vs %s (Résidus Standardisés)",
                            cols_avail[1], cols_avail[2]),
       xlab       = "Temps (indice)",
       ylab       = "Période (log2 jours)")
  mtext(sprintf("WTC — %s / %s — Résidus GARCH(1,1)",
                cols_avail[1], cols_avail[2]),
        outer = TRUE, cex = 1.1, font = 2)

  if (save_fig) dev.off()

  cat("  ✔ AVANTAGES : Révèle la corrélation dynamique dans le temps ET la fréquence.\n")
  cat("  ⚠ LIMITES   : Lourd numériquement. Incertitude d'Heisenberg (temps vs fréquence).\n")

  invisible(wtc_res)
}


# ─────────────────────────────────────────────────────────────
# STEP 7 : MODÉLISATION COPULES
# ─────────────────────────────────────────────────────────────

step7_copulas_modeling <- function(df_d2, df_d4, dates, save_fig = FALSE) {
  cat("\n", strrep("=", 60), "\n")
  cat(" STEP 7: MODÉLISATION DES COPULES (Contours Bivariés)\n")
  cat(strrep("=", 60), "\n")

  # Pseudo-observations par classement empirique
  to_pseudo <- function(s) rank(s) / (length(s) + 1)

  # Vérification des colonnes Google et Amazon
  cols_d4 <- intersect(c("Google", "Amazon"), colnames(df_d4))
  if (length(cols_d4) < 2) {
    cols_d4 <- colnames(df_d4)[1:min(2, ncol(df_d4))]
  }

  u <- to_pseudo(df_d4[[cols_d4[1]]])
  v <- to_pseudo(df_d4[[cols_d4[2]]])

  cat(sprintf("  Ajustement MLE — Copules Gaussienne et Clayton (%s vs %s, D4)...\n",
              cols_d4[1], cols_d4[2]))

  # MLE Gaussienne
  opt_g <- optim(0.5, gaussian_loglik, u = u, v = v,
                 method = "Brent", lower = -0.99, upper = 0.99)
  rho_est   <- opt_g$par

  # MLE Clayton
  opt_c <- optim(1.0, clayton_loglik, u = u, v = v,
                 method = "Brent", lower = 0.01, upper = 10)
  theta_est <- opt_c$par

  cat(sprintf("  > Gaussienne estimée : rho   = %.3f\n", rho_est))
  cat(sprintf("  > Clayton estimée    : theta = %.3f  (λ_L = %.3f)\n",
              theta_est, 2^(-1/theta_est)))

  # Grille de densité
  grid_vals <- seq(0.02, 0.98, length.out = 40)
  G         <- expand.grid(u = grid_vals, v = grid_vals)
  Z_gauss   <- matrix(gaussian_copula_density(G$u, G$v, rho_est),   nrow = 40)
  Z_clay    <- matrix(clayton_copula_density(G$u,  G$v, theta_est), nrow = 40)
  Z_clay    <- pmin(Z_clay, 15)

  if (save_fig) png("step7_copulas.png", width = 1200, height = 600, res = 120)

  par(mfrow = c(1, 2), mar = c(4, 4, 3, 2))

  filled.contour(
    grid_vals, grid_vals, Z_gauss,
    color.palette = colorRampPalette(c("white", "#1f4e79")),
    xlab = sprintf("Quantiles U (%s D4)", cols_d4[1]),
    ylab = sprintf("Quantiles V (%s D4)", cols_d4[2]),
    main = sprintf("Copule Gaussienne\n(rho=%.2f)", rho_est),
    plot.axes = {
      axis(1); axis(2)
      points(u, v, pch = 16, col = rgb(1, 1, 1, 0.3), cex = 0.4)
    }
  )

  filled.contour(
    grid_vals, grid_vals, Z_clay,
    color.palette = colorRampPalette(c("white", "#c00000")),
    xlab = sprintf("Quantiles U (%s D4)", cols_d4[1]),
    ylab = sprintf("Quantiles V (%s D4)", cols_d4[2]),
    main = sprintf("Copule de Clayton\n(theta=%.2f, λ_L=%.3f)",
                   theta_est, 2^(-1/theta_est)),
    plot.axes = {
      axis(1); axis(2)
      points(u, v, pch = 16, col = rgb(1, 1, 1, 0.3), cex = 0.4)
    }
  )

  if (save_fig) dev.off()

  cat("  ✔ AVANTAGES : Sépare la dépendance des marginales. Clayton capture les krachs.\n")
  cat("  ⚠ LIMITES   : Modèles statiques. Extension naturelle : DCC-Copula dynamique.\n")

  invisible(list(rho = rho_est, theta = theta_est,
                 lambda_L = 2^(-1/theta_est)))
}


# ─────────────────────────────────────────────────────────────
# RUNNER GLOBAL
# ─────────────────────────────────────────────────────────────

#' Lance l'intégralité du protocole académique masterclass
#' @param save_all logical — Sauvegarder toutes les figures
run_mclass_advanced <- function(save_all = FALSE) {
  cat("\n", strrep("★", 65), "\n")
  cat("   LANCEMENT MASTERCLASS : PROTOCOLE ACADÉMIQUE DE RECHERCHE\n")
  cat(strrep("★", 65), "\n")

  t0 <- Sys.time()

  # STEP 1 — Téléchargement
  data <- tryCatch(
    step1_download_series(start = "2015-01-01", end = "2024-01-01"),
    error = function(e) {
      cat(sprintf("\n  [ERREUR STEP 1] %s\n", e$message))
      cat("  Vérifiez votre connexion internet et le package quantmod.\n")
      return(NULL)
    }
  )
  if (is.null(data)) return(invisible(NULL))

  prices  <- data$prices
  returns <- data$returns

  # STEP 2 — Graphiques
  tryCatch(
    step2_presentation_graphique(prices, returns, save_fig = save_all),
    error = function(e) cat(sprintf("  [!] STEP 2 : %s\n", e$message))
  )

  # STEP 3 — Stationnarité
  tryCatch(
    step3_stationarity(returns),
    error = function(e) cat(sprintf("  [!] STEP 3 : %s\n", e$message))
  )

  # STEP 4 — GARCH
  std_res <- tryCatch(
    step4_garch_modeling(returns, save_fig = save_all),
    error = function(e) {
      cat(sprintf("  [!] STEP 4 : %s\n", e$message))
      returns  # Fallback : rendements bruts
    }
  )

  # STEP 5 — MODWT
  mra_data <- tryCatch(
    step5_modwt_mra(std_res, save_fig = save_all),
    error = function(e) {
      cat(sprintf("  [!] STEP 5 : %s\n", e$message))
      NULL
    }
  )

  # STEP 6 — WTC
  tryCatch(
    step6_wtc_modeling(std_res, save_fig = save_all),
    error = function(e) cat(sprintf("  [!] STEP 6 : %s\n", e$message))
  )

  # STEP 7 — Copules
  if (!is.null(mra_data)) {
    tryCatch(
      step7_copulas_modeling(mra_data$df_d2, mra_data$df_d4,
                              mra_data$dates, save_fig = save_all),
      error = function(e) cat(sprintf("  [!] STEP 7 : %s\n", e$message))
    )
  }

  elapsed <- round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1)

  cat("\n", strrep("★", 65), "\n")
  cat(sprintf("   PROTOCOLE TERMINÉ AVEC SUCCÈS — Durée : %s s\n", elapsed))
  cat(strrep("★", 65), "\n")
}

# Décommenter pour lancer :
run_mclass_advanced(save_all = FALSE)

