# ================================================================
# TP5_PhD_Advanced/tp5_3_dcc_copula.R
# NIVEAU Ph.D. — Module 3 : DCC-GARCH Copula (Dynamique Pure)
# ================================================================

tp5_3_dcc_copula <- function(dataset = "sp500_gold", save_all = FALSE) {
  cat("\n================================================================\n")
  cat("  [TP5 - Mod 3] DCC-GARCH Copula (Dynamique Pure)\n")
  cat("================================================================\n")
  
  if (!requireNamespace("rmgarch", quietly = TRUE)) {
    stop("Package 'rmgarch' non installé.")
  }
  library(rmgarch)
  library(rugarch)
  
  if (file.exists("../utils/data_loader.R")) {
    source("../utils/data_loader.R", local = TRUE)
  } else if (file.exists("utils/data_loader.R")) {
    source("utils/data_loader.R", local = TRUE)
  } else {
    stop("Impossible de trouver data_loader.R")
  }
  
  df <- get_tp_dataset(dataset, start = "2015-01-01", end = "2023-12-31")
  df <- na.omit(df)
  
  cat("Modélisation DCC-Copula GARCH (C-GARCH)...\n")
  
  # 1. Spécification des marginales (GARCH(1,1) normaux)
  uspec <- ugarchspec(
    variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
    mean.model = list(armaOrder = c(0, 0), include.mean = FALSE),
    distribution.model = "norm"
  )
  
  # Duplication pour les 2 séries
  uspec_mult <- multispec(replicate(2, uspec))
  
  # 2. Spécification de la copule DCC (Gaussian Copula)
  # Le package rmgarch permet d'estimer un cgarch (Copula GARCH)
  cgarch_spec <- cgarchspec(
    uspec = uspec_mult, 
    VAR = FALSE, 
    robust = FALSE, 
    dccOrder = c(1, 1), 
    asymmetric = FALSE,
    distribution.model = list(copula = "mvnorm", method = "Kendall", time.varying = TRUE, transformation = "parametric")
  )
  
  cat("Estimation du modèle (peut prendre quelques secondes)...\n")
  tryCatch({
    # 3. Estimation
    cgarch_fit <- cgarchfit(cgarch_spec, data = df, solver = "solnp", fit.control = list(eval.se = FALSE))
    
    cat("\nRésumé de la Copule DCC-GARCH :\n")
    print(cgarch_fit)
    
    # 4. Extraction de la corrélation dynamique
    rcor <- rcor(cgarch_fit) # Array (2, 2, T)
    rho_t <- rcor[1, 2, ]    # Extraction de la série temporelle de corrélation
    dates <- index(df)
    
    # 5. Visualisation
    if (save_all) {
      png("tp5_3_dcc_copula.png", width = 800, height = 400)
      plot(dates, rho_t, type = "l", col = "purple", lwd = 1.5,
           main = "Corrélation Dynamique (DCC-Copula Gaussienne)",
           ylab = "rho_t", xlab = "Date")
      grid()
      dev.off()
      cat("  Figure sauvée : tp5_3_dcc_copula.png\n")
    } else {
      plot(dates, rho_t, type = "l", col = "purple", lwd = 1.5,
           main = "Corrélation Dynamique (DCC-Copula Gaussienne)",
           ylab = "rho_t", xlab = "Date")
      grid()
    }
  }, error = function(e) {
    cat("\n[ERREUR] Problème lors de l'estimation DCC :", e$message, "\n")
  })
  
  cat("================================================================\n")
}
