# ================================================================
# run_all_tp.R
# Script principal — Lance tous les TPs dans l'ordre pédagogique.
#
# Usage (depuis RStudio ou Rscript) :
#   source("run_all_tp.R")
#
# Modules disponibles :
#   TP1 N1 — DWT signal synthétique
#   TP1 N2 — MODWT données réelles (quantmod)
#   TP1 N3 — WTC & PWC (Cohérence Ondelettes)  [NOUVEAU]
#   TP2 N1 — Copules simulation et visualisation
#   TP2 N2 — Estimation MLE + AIC/BIC
#   TP2 N3 — VaR Monte Carlo + DCC dynamique
#   TP3 N1 — Wavelet-Copula pipeline complet
#   TP3 N2 — Visualisations CWT avancées + Copules 3D  [NOUVEAU]
#   TP4    — Masterclass protocole académique 7 étapes  [NOUVEAU]
# ================================================================

# On s'assure d'être dans le bon dossier
tryCatch({
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    current_dir <- dirname(rstudioapi::getSourceEditorContext()$path)
    if (!is.null(current_dir)) setwd(current_dir)
  }
}, error = function(e) {
  # Ignore error and just use getwd() if not in RStudio
})

# ─────────────────────────────────────────────────────────────
# INSTALLATION DES DÉPENDANCES
# ─────────────────────────────────────────────────────────────
check_and_install_packages <- function() {
  cat("\n=== Vérification des dépendances ===\n")
  source("packages.R")
  cat("====================================\n\n")
}

# ─────────────────────────────────────────────────────────────
# EXÉCUTION SÉQUENTIELLE
# ─────────────────────────────────────────────────────────────
run_all <- function(save_all = FALSE) {

  cat(strrep("=", 65), "\n")
  cat("  LANCEMENT SÉQUENTIEL DE TOUS LES TPs (R)\n")
  cat(strrep("=", 65), "\n")

  t0 <- Sys.time()
  errors <- list()

  modules <- list(
    list(name="TP1 Ondelettes N1", file="TP1_ondelettes/tp1_niveau1_basic.R",          func="run_tp1_niveau1"),
    list(name="TP1 Ondelettes N2", file="TP1_ondelettes/tp1_niveau2_finance.R",         func="run_tp1_niveau2"),
    list(name="TP1 Ondelettes N3", file="TP1_ondelettes/tp1_niveau3_wtc.R",             func="run_tp1_niveau3"),
    list(name="TP2 Copules N1",    file="TP2_copules/tp2_niveau1_basic.R",              func="run_tp2_niveau1"),
    list(name="TP2 Copules N2",    file="TP2_copules/tp2_niveau2_estimation.R",         func="run_tp2_niveau2"),
    list(name="TP2 Copules N3",    file="TP2_copules/tp2_niveau3_avance.R",             func="run_tp2_niveau3"),
    list(name="TP3 Hybride N1",    file="TP3_hybride/tp3_wavelet_copula.R",             func="run_tp3_hybride"),
    list(name="TP3 Hybride N2",    file="TP3_hybride/tp3_niveau2_visualisation.R",      func="run_tp3_niveau2"),
    list(name="TP4 Masterclass",   file="TP4_masterclass/mclass_magistral_advanced.R",  func="run_mclass_advanced"),
    list(name="TP5 Ph.D Vine",     file="TP5_PhD_Advanced/tp5_1_vine_copulas.R",        func="tp5_1_vine_copulas"),
    list(name="TP5 Ph.D LSTM",     file="TP5_PhD_Advanced/tp5_2_wavelet_lstm.R",        func="tp5_2_wavelet_lstm"),
    list(name="TP5 Ph.D DCC",      file="TP5_PhD_Advanced/tp5_3_dcc_copula.R",          func="tp5_3_dcc_copula"),
    list(name="TP5 Ph.D PWC",      file="TP5_PhD_Advanced/tp5_4_pwc_multivariee.R",     func="tp5_4_pwc_multivariee")
  )

  for (mod in modules) {
    cat(sprintf("\n%s\n  Démarrage : %s\n%s\n",
                strrep("-", 65), mod$name, strrep("-", 65)))
    tryCatch({
      source(mod$file, local = TRUE)
      func_call <- get(mod$func)
      func_call(save_all = save_all)
    }, error = function(e) {
      cat(sprintf("\n  [ERREUR] %s : %s\n", mod$name, e$message))
      errors[[mod$name]] <<- e$message
    })
  }

  elapsed <- round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1)
  cat("\n", strrep("=", 65), "\n")
  cat(sprintf("  TOUS LES TPs TERMINÉS — Durée totale : %s s\n", elapsed))

  if (length(errors) > 0) {
    cat(sprintf("\n  [!] %d erreur(s) rencontrée(s) :\n", length(errors)))
    for (n in names(errors)) {
      cat(sprintf("    - %s : %s\n", n, errors[[n]]))
    }
  } else {
    cat("  Aucune erreur — Félicitations !\n")
  }
  cat(strrep("=", 65), "\n")
}

# ─────────────────────────────────────────────────────────────
# MENU INTERACTIF
# ─────────────────────────────────────────────────────────────
menu_interactif <- function() {
  while (TRUE) {
    cat("\n╔══════════════════════════════════════════════════════════════╗\n")
    cat("║     FORMATION ONDELETTES & COPULES EN FINANCE DE MARCHÉ      ║\n")
    cat("║     Travaux Pratiques R — Du Basic à la Publication          ║\n")
    cat("╠══════════════════════════════════════════════════════════════╣\n")
    cat("║                                                              ║\n")
    cat("║  MODULE 1 — ONDELETTES                                       ║\n")
    cat("║    [1] Niveau 1 : Décomposition DWT (signal synthétique)     ║\n")
    cat("║    [2] Niveau 2 : MODWT sur données réelles (quantmod)       ║\n")
    cat("║    [3] Niveau 3 : WTC & PWC (Cohérence Ondelettes)          ║\n")
    cat("║                                                              ║\n")
    cat("║  MODULE 2 — COPULES                                          ║\n")
    cat("║    [4] Niveau 1 : Simulation et visualisation                ║\n")
    cat("║    [5] Niveau 2 : Estimation MLE + AIC/BIC (données réelles) ║\n")
    cat("║    [6] Niveau 3 : VaR Monte Carlo + DCC dynamique            ║\n")
    cat("║                                                              ║\n")
    cat("║  MODULE 3 — HYBRIDE                                          ║\n")
    cat("║    [7] Niveau 1 : Wavelet-Copula pipeline complet            ║\n")
    cat("║    [8] Niveau 2 : Visualisations CWT avancées + Copules 3D  ║\n")
    cat("║                                                              ║\n")
    cat("║  MODULE 4 — MASTERCLASS                                      ║\n")
    cat("║    [9] Protocole académique complet (7 étapes)               ║\n")
    cat("║                                                              ║\n")
    cat("║  MODULE 5 — Ph.D. ADVANCED                                   ║\n")
    cat("║    [10] Vine Copulas (Multidimensionnel)                     ║\n")
    cat("║    [11] Wavelet-LSTM (Deep Learning)                         ║\n")
    cat("║    [12] DCC-GARCH Copula (Dynamique Pure)                    ║\n")
    cat("║    [13] Partial Wavelet Coherence (PWC) Multivariée          ║\n")
    cat("║                                                              ║\n")
    cat("║    [A] Lancer TOUS les TPs séquentiellement                  ║\n")
    cat("║    [Q] Quitter                                               ║\n")
    cat("╚══════════════════════════════════════════════════════════════╝\n")

    choice <- toupper(trimws(readline(prompt = "Votre choix : ")))

    if (choice == "Q") {
      cat("\n  Au revoir !\n")
      break
    } else if (choice == "1") {
      source("TP1_ondelettes/tp1_niveau1_basic.R", local = TRUE); run_tp1_niveau1()
    } else if (choice == "2") {
      source("TP1_ondelettes/tp1_niveau2_finance.R", local = TRUE); run_tp1_niveau2()
    } else if (choice == "3") {
      source("TP1_ondelettes/tp1_niveau3_wtc.R", local = TRUE); run_tp1_niveau3()
    } else if (choice == "4") {
      source("TP2_copules/tp2_niveau1_basic.R", local = TRUE); run_tp2_niveau1()
    } else if (choice == "5") {
      source("TP2_copules/tp2_niveau2_estimation.R", local = TRUE); run_tp2_niveau2()
    } else if (choice == "6") {
      source("TP2_copules/tp2_niveau3_avance.R", local = TRUE); run_tp2_niveau3()
    } else if (choice == "7") {
      source("TP3_hybride/tp3_wavelet_copula.R", local = TRUE); run_tp3_hybride()
    } else if (choice == "8") {
      source("TP3_hybride/tp3_niveau2_visualisation.R", local = TRUE); run_tp3_niveau2()
    } else if (choice == "9") {
      source("TP4_masterclass/mclass_magistral_advanced.R", local = TRUE); run_mclass_advanced()
    } else if (choice == "10") {
      source("TP5_PhD_Advanced/tp5_1_vine_copulas.R", local = TRUE); tp5_1_vine_copulas()
    } else if (choice == "11") {
      source("TP5_PhD_Advanced/tp5_2_wavelet_lstm.R", local = TRUE); tp5_2_wavelet_lstm()
    } else if (choice == "12") {
      source("TP5_PhD_Advanced/tp5_3_dcc_copula.R", local = TRUE); tp5_3_dcc_copula()
    } else if (choice == "13") {
      source("TP5_PhD_Advanced/tp5_4_pwc_multivariee.R", local = TRUE); tp5_4_pwc_multivariee()
    } else if (choice == "A") {
      run_all()
    } else {
      cat(sprintf("\n  Choix '%s' invalide. Réessayer.\n", choice))
    }
  }
}

# Lancement par défaut du menu (décommenter si utilisé en session interactive)
# check_and_install_packages()
menu_interactif()
