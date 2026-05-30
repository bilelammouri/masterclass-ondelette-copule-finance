# ================================================================
# TP5_PhD_Advanced/tp5_1_vine_copulas.R
# NIVEAU Ph.D. — Module 1 : Vine Copulas (Multidimensionnel)
# ================================================================

tp5_1_vine_copulas <- function(dataset = "multi_assets", save_all = FALSE) {
  cat("\n================================================================\n")
  cat("  [TP5 - Mod 1] Vine Copulas (Multidimensionnel)\n")
  cat("================================================================\n")
  
  if (!requireNamespace("VineCopula", quietly = TRUE)) {
    stop("Package 'VineCopula' non installé. Exécutez install.packages('VineCopula').")
  }
  library(VineCopula)
  
  if (file.exists("../utils/data_loader.R")) {
    source("../utils/data_loader.R", local = TRUE)
  } else if (file.exists("utils/data_loader.R")) {
    source("utils/data_loader.R", local = TRUE)
  } else {
    stop("Impossible de trouver data_loader.R")
  }
  
  cat(sprintf("Téléchargement du dataset : %s...\n", dataset))
  df <- get_tp_dataset(dataset, start = "2015-01-01", end = "2023-12-31")
  df <- na.omit(df)
  
  # On se limite à 4 actifs pour la lisibilité
  if (ncol(df) > 4) df <- df[, 1:4]
  
  cat("Actifs analysés : ", paste(colnames(df), collapse=", "), "\n")
  
  # Transformation en pseudo-observations
  U <- compute_pseudo_observations(df)
  
  cat("\nAjustement de la Vine Copula (Sélection automatique via R-Vine)...\n")
  # RVineStructureSelect sélectionne la structure (arbres) et les familles de copules bivariées
  vine_fit <- RVineStructureSelect(data = U, familyset = NA) # NA = toutes les familles
  
  cat("\nRésumé du modèle estimé :\n")
  summary(vine_fit)
  
  cat("\nGénération du graphe de la structure (Tree 1)...\n")
  
  if (save_all) {
    png("tp5_1_vine_tree.png", width = 800, height = 800)
    # plot(vine_fit) peut afficher les graphes des différents arbres
    plot(vine_fit, tree = 1, type = 1)
    title("Structure R-Vine (Arbre 1)")
    dev.off()
    cat("  Figure sauvée : tp5_1_vine_tree.png\n")
  } else {
    plot(vine_fit, tree = 1, type = 1)
    title("Structure R-Vine (Arbre 1)")
  }
  
  cat("\nSimulation de scénarios (N=1000)...\n")
  sim_data <- RVineSim(1000, RVM = vine_fit)
  cat(sprintf("Dimension des données simulées : %d x %d\n", nrow(sim_data), ncol(sim_data)))
  
  cat("================================================================\n")
}
