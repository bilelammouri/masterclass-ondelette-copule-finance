# ================================================================
# TP5_PhD_Advanced/tp5_4_pwc_multivariee.R
# NIVEAU Ph.D. — Module 4 : Partial Wavelet Coherence (PWC) Multivariée
# ================================================================

tp5_4_pwc_multivariee <- function(dataset = "multi_assets", save_all = FALSE) {
  cat("\n================================================================\n")
  cat("  [TP5 - Mod 4] Partial Wavelet Coherence (PWC) Multivariée\n")
  cat("================================================================\n")
  
  if (!requireNamespace("biwavelet", quietly = TRUE)) {
    stop("Package 'biwavelet' non installé.")
  }
  library(biwavelet)
  
  if (file.exists("../utils/data_loader.R")) {
    source("../utils/data_loader.R", local = TRUE)
  } else if (file.exists("utils/data_loader.R")) {
    source("utils/data_loader.R", local = TRUE)
  } else {
    stop("Impossible de trouver data_loader.R")
  }
  
  df <- get_tp_dataset(dataset, start = "2018-01-01", end = "2023-12-31")
  df <- na.omit(df)
  
  if (ncol(df) < 3) {
    stop("Le dataset doit contenir au moins 3 variables (Y, X1, X2).")
  }
  
  Y  <- as.numeric(df[, 1])
  X1 <- as.numeric(df[, 2])
  X2 <- as.numeric(df[, 3]) # Facteur de contrôle
  
  n1 <- colnames(df)[1]
  n2 <- colnames(df)[2]
  n3 <- colnames(df)[3]
  
  cat(sprintf("\nCalcul de la PWC : Cohérence(%s, %s | %s)\n", n1, n2, n3))
  
  # Formatage pour biwavelet (matrice n x 2 avec t, val)
  t <- 1:length(Y)
  dt_Y  <- cbind(t, Y)
  dt_X1 <- cbind(t, X1)
  dt_X2 <- cbind(t, X2)
  
  cat("  Calcul des WTC bivariées (Y-X1, Y-X2, X1-X2)...\n")
  wtc_Y_X1 <- wtc(dt_Y, dt_X1, nrands = 0) # nrands=0 pour la vitesse pédagogique
  wtc_Y_X2 <- wtc(dt_Y, dt_X2, nrands = 0)
  wtc_X1_X2 <- wtc(dt_X1, dt_X2, nrands = 0)
  
  cat("  Calcul de la PWC Multivariée...\n")
  # pwc() dans biwavelet calcule la partial wavelet coherence
  pwc_res <- pwc(wtc_Y_X1, wtc_Y_X2, wtc_X1_X2, nrands = 0)
  
  cat("\nGénération des graphes comparatifs...\n")
  
  if (save_all) {
    png("tp5_4_pwc_multivariee.png", width = 1200, height = 500)
    par(mfrow = c(1, 2))
    
    # 1. Apparente
    plot(wtc_Y_X1, plot.cb = TRUE, plot.phase = TRUE,
         main = sprintf("WTC Apparente (%s vs %s)", n1, n2))
         
    # 2. Partielle
    plot(pwc_res, plot.cb = TRUE, plot.phase = TRUE,
         main = sprintf("PWC Nette (%s vs %s | %s)", n1, n2, n3))
    
    dev.off()
    par(mfrow = c(1, 1))
    cat("  Figure sauvée : tp5_4_pwc_multivariee.png\n")
  } else {
    par(mfrow = c(1, 2))
    plot(wtc_Y_X1, plot.cb = TRUE, plot.phase = TRUE,
         main = sprintf("WTC Apparente (%s vs %s)", n1, n2))
    plot(pwc_res, plot.cb = TRUE, plot.phase = TRUE,
         main = sprintf("PWC Nette (%s vs %s | %s)", n1, n2, n3))
    par(mfrow = c(1, 1))
  }
  
  cat("================================================================\n")
}
