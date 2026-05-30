# ================================================================
# TP5_PhD_Advanced/tp5_2_wavelet_lstm.R
# NIVEAU Ph.D. — Module 2 : Wavelet-LSTM (Deep Learning)
# ================================================================

tp5_2_wavelet_lstm <- function(dataset = "sp500_gold", epochs = 10, save_all = FALSE) {
  cat("\n================================================================\n")
  cat("  [TP5 - Mod 2] Wavelet-LSTM (Deep Learning)\n")
  cat("================================================================\n")
  
  if (!requireNamespace("keras", quietly = TRUE)) {
    stop("Package 'keras' non installé.")
  }
  if (!requireNamespace("wavelets", quietly = TRUE)) {
    stop("Package 'wavelets' non installé.")
  }
  
  library(keras)
  library(wavelets)
  
  if (file.exists("../utils/data_loader.R")) {
    source("../utils/data_loader.R", local = TRUE)
  } else if (file.exists("utils/data_loader.R")) {
    source("utils/data_loader.R", local = TRUE)
  } else {
    stop("Impossible de trouver data_loader.R")
  }
  
  df <- get_tp_dataset(dataset, start = "2010-01-01", end = "2023-12-31")
  df <- na.omit(df)
  r_sp500 <- as.numeric(df[, 1])
  
  # Cible (binaire) : 1 si rendement positif, 0 sinon
  target <- ifelse(r_sp500 > 0, 1, 0)
  
  cat("\nDécomposition MODWT (extraction des caractéristiques D1 à D4)...\n")
  wt <- modwt(r_sp500, filter = "sym4", n.levels = 4)
  
  # Matrice des features (N x 4)
  features <- cbind(
    wt@W$W1,
    wt@W$W2,
    wt@W$W3,
    wt@W$W4
  )
  
  time_steps <- 10
  n_samples <- nrow(features) - time_steps
  
  # Création du tenseur (samples, time_steps, features)
  X <- array(0, dim = c(n_samples, time_steps, 4))
  y <- numeric(n_samples)
  
  for (i in 1:n_samples) {
    X[i, , ] <- features[i:(i + time_steps - 1), ]
    y[i] <- target[i + time_steps]
  }
  
  split <- floor(0.8 * n_samples)
  X_train <- X[1:split, , ]
  y_train <- y[1:split]
  X_test <- X[(split + 1):n_samples, , ]
  y_test <- y[(split + 1):n_samples]
  
  cat("Set d'entraînement :", dim(X_train), "\n")
  
  cat("\nConstruction du modèle LSTM avec Keras...\n")
  # Note: cela nécessite que python/tensorflow soit configuré via reticulate
  tryCatch({
    model <- keras_model_sequential() %>%
      layer_lstm(units = 32, input_shape = c(time_steps, 4), return_sequences = FALSE) %>%
      layer_dropout(rate = 0.2) %>%
      layer_dense(units = 16, activation = "relu") %>%
      layer_dense(units = 1, activation = "sigmoid")
    
    model %>% compile(
      optimizer = "adam",
      loss = "binary_crossentropy",
      metrics = c("accuracy")
    )
    
    cat(sprintf("\nEntraînement (%d epochs)...\n", epochs))
    history <- model %>% fit(
      X_train, y_train,
      epochs = epochs,
      batch_size = 32,
      validation_split = 0.1,
      verbose = 1
    )
    
    results <- model %>% evaluate(X_test, y_test, verbose = 0)
    cat(sprintf("\nPrécision sur le Test Set : %.2f%%\n", results["accuracy"] * 100))
    
    if (save_all) {
      png("tp5_2_lstm_history.png", width = 800, height = 400)
      plot(history)
      dev.off()
    } else {
      print(plot(history))
    }
  }, error = function(e) {
    cat("\n[ERREUR] Impossible d'exécuter le LSTM. Vérifiez que TensorFlow est installé via install_keras().\n")
    cat("Détails :", e$message, "\n")
  })
  
  cat("================================================================\n")
}
