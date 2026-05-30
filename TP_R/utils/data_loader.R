# ================================================================
# utils/data_loader.R
# Module de téléchargement de données financières GRATUITES
# Sources : Yahoo Finance (quantmod) et FRED (quantmod/Quandl)
#
# Usage :
#   source("utils/data_loader.R")
#   df <- load_yahoo(c("SPY", "GLD"), start = "2010-01-01")
# ================================================================

suppressPackageStartupMessages({
  library(quantmod)
  library(zoo)
  library(xts)
  library(dplyr)
})


# ─────────────────────────────────────────────────────────────
# SECTION 1 : YAHOO FINANCE
# ─────────────────────────────────────────────────────────────

#' Télécharge un actif Yahoo Finance et retourne les log-rendements
#'
#' @param ticker  character — Symbole Yahoo (ex: "^GSPC", "GLD", "BTC-USD")
#' @param start   character — Date début "YYYY-MM-DD"
#' @param end     character — Date fin (NULL = aujourd'hui)
#' @param returns logical   — TRUE = log-rendements, FALSE = prix
#' @return xts — Série temporelle
#'
#' Tickers utiles
#' --------------
#' Indices   : "^GSPC" (S&P500), "^FCHI" (CAC40), "^GDAXI" (DAX)
#' Matières  : "GC=F" (Gold), "CL=F" (WTI), "SI=F" (Silver)
#' Crypto    : "BTC-USD", "ETH-USD"
#' ETF       : "SPY", "GLD", "EWG" (DAX), "EWQ" (CAC), "TLT" (Bonds)
#' Volatil.  : "^VIX"
load_yahoo <- function(ticker,
                        start   = "2010-01-01",
                        end     = Sys.Date(),
                        returns = TRUE) {
  tryCatch({
    getSymbols(ticker, src = "yahoo",
               from = start, to = end,
               auto.assign = TRUE, warnings = FALSE)
    sym_clean <- gsub("\\^|=|-", ".", ticker)
    prices <- Cl(get(sym_clean))

    if (returns) {
      r <- diff(log(prices))
      r <- na.omit(r)
      colnames(r) <- paste0("r_", ticker)
      return(r)
    }
    colnames(prices) <- ticker
    return(prices)

  }, error = function(e) {
    stop(paste("Erreur Yahoo Finance pour", ticker, ":", conditionMessage(e)))
  })
}


#' Télécharge plusieurs actifs et retourne un data.frame aligné
#'
#' @param tickers character vector — Symboles Yahoo
#' @param start   character — Date début
#' @param end     character — Date fin
#' @param returns logical — TRUE = log-rendements
#' @return data.frame — Colonnes = actifs, lignes = dates
load_multi_yahoo <- function(tickers,
                              start   = "2010-01-01",
                              end     = Sys.Date(),
                              returns = TRUE) {
  data_list <- lapply(tickers, function(t) {
    tryCatch(
      load_yahoo(t, start = start, end = end, returns = returns),
      error = function(e) {
        warning(paste("Impossible de télécharger", t, ":", e$message))
        NULL
      }
    )
  })

  # Supprimer les NULLs
  data_list <- data_list[!sapply(data_list, is.null)]
  if (length(data_list) == 0) stop("Aucune donnée téléchargée.")

  # Aligner sur dates communes
  merged <- Reduce(function(a, b) merge(a, b, join = "inner"), data_list)
  merged <- na.omit(merged)

  # Nettoyer les noms de colonnes
  colnames(merged) <- gsub("\\^|=|-", "_", tickers[seq_along(data_list)])
  if (returns) colnames(merged) <- paste0("r_", colnames(merged))

  return(as.data.frame(merged))
}


# ─────────────────────────────────────────────────────────────
# SECTION 2 : FRED (Federal Reserve Economic Data)
# ─────────────────────────────────────────────────────────────

#' Télécharge une série macroéconomique depuis FRED (gratuit, sans clé)
#'
#' @param series_id character — Identifiant FRED
#' @param start     character — Date début
#' @return xts — Série temporelle
#'
#' Séries FRED utiles
#' ------------------
#' "VIXCLS"          — VIX (volatilité S&P 500)
#' "DGS10"           — Taux US 10 ans
#' "FEDFUNDS"        — Taux directeur FED
#' "DCOILWTICO"      — Prix WTI (pétrole)
#' "GOLDAMGBD228NLBM"— Prix de l'Or (LBMA)
#' "CPIAUCSL"        — CPI (inflation US)
load_fred <- function(series_id,
                       start = "2000-01-01",
                       end   = Sys.Date()) {
  tryCatch({
    getSymbols(series_id, src = "FRED",
               from = start, to = end,
               auto.assign = TRUE, warnings = FALSE)
    s <- get(series_id)
    s <- na.omit(s)
    return(s)
  }, error = function(e) {
    stop(paste("Erreur FRED pour", series_id, ":", conditionMessage(e)))
  })
}


# ─────────────────────────────────────────────────────────────
# SECTION 3 : DATASETS PRÉDÉFINIS POUR LES TPs
# ─────────────────────────────────────────────────────────────

#' Retourne un dataset prêt à l'emploi pour un TP donné
#'
#' @param dataset_name character — Nom du dataset
#' @param start        character — Date début
#' @param end          character — Date fin
#' @return data.frame — Log-rendements alignés
#'
#' Datasets disponibles
#' --------------------
#' "sp500_gold"    : SPY + GLD (refuge, contagion)
#' "sp500_vix"     : SPY + VIX (non-linéaire)
#' "sp500_cac"     : SPY + EWQ (corrélation internationale)
#' "oil_usd"       : USO + UUP (lead-lag)
#' "btc_sp500"     : BTC-USD + SPY (crypto)
#' "rates_equities": SPY + TLT (bonds vs actions)
#' "multi_assets"  : 5 actifs diversifiés
get_tp_dataset <- function(dataset_name,
                            start = "2010-01-01",
                            end   = "2024-12-31") {

  datasets <- list(
    "sp500_gold"     = c("SPY", "GLD"),
    "sp500_vix"      = c("SPY", "^VIX"),
    "sp500_cac"      = c("SPY", "EWQ"),
    "oil_usd"        = c("USO", "UUP"),
    "btc_sp500"      = c("BTC-USD", "SPY"),
    "rates_equities" = c("SPY", "TLT"),
    "multi_assets"   = c("SPY", "GLD", "TLT", "USO", "EWQ")
  )

  if (!dataset_name %in% names(datasets)) {
    stop(paste("Dataset inconnu:", dataset_name,
               "\nChoisir parmi:", paste(names(datasets), collapse=", ")))
  }

  tickers <- datasets[[dataset_name]]
  df      <- load_multi_yahoo(tickers, start = start, end = end, returns = TRUE)

  # Renommer pour lisibilité
  rename_map <- c(
    "r_SPY"="r_SP500", "r_GLD"="r_Gold", "r_TLT"="r_Bonds",
    "r_USO"="r_Oil",   "r_EWQ"="r_CAC40","r_UUP"="r_USD",
    "r_BTC_USD"="r_Bitcoin", "r__VIX"="r_VIX"
  )
  for (old in names(rename_map)) {
    if (old %in% colnames(df))
      colnames(df)[colnames(df) == old] <- rename_map[old]
  }

  return(na.omit(df))
}


# ─────────────────────────────────────────────────────────────
# SECTION 4 : DONNÉES SYNTHÉTIQUES (sans internet)
# ─────────────────────────────────────────────────────────────

#' Génère un signal synthétique avec structure multi-fréquences
#'
#' @param n          integer — Nombre de points
#' @param scenario   character — "multi_freq", "flash_crash", "regime_change"
#' @param noise_sd   numeric  — Écart-type du bruit gaussien
#' @param seed       integer  — Reproductibilité
#' @return list(t, signal, components)
generate_synthetic_signal <- function(n          = 512,
                                       scenario   = "multi_freq",
                                       noise_sd   = 0.1,
                                       seed       = 42) {
  set.seed(seed)
  t     <- seq(0, 1, length.out = n)
  noise <- rnorm(n, 0, noise_sd)

  if (scenario == "multi_freq") {
    low  <- 0.8 * sin(2 * pi * 0.05 * n * t)
    mid  <- 0.5 * sin(2 * pi * 0.20 * n * t)
    high <- 0.3 * sin(2 * pi * 0.80 * n * t)
    x    <- low + mid + high + noise
    return(list(t=t, signal=x,
                components=list(low=low, mid=mid, high=high, noise=noise)))
  }

  if (scenario == "flash_crash") {
    stable <- 0.5 * sin(2 * pi * 0.05 * n * t) + noise * 0.3
    crash  <- rep(0, n)
    idx    <- n %/% 2
    crash[idx:(idx+4)] <- -3.0
    recovery <- rep(0, n)
    if (idx + 5 <= n) {
      recovery[(idx+5):min(idx+50, n)] <-
        -3.0 * exp(-0.1 * seq_len(min(46, n-idx-4)))
    }
    x <- stable + crash + recovery
    return(list(t=t, signal=x,
                components=list(stable=stable, crash=crash, recovery=recovery)))
  }

  if (scenario == "regime_change") {
    vol_low  <- rnorm(n %/% 2, 0, 0.1)
    vol_high <- rnorm(n - n %/% 2, 0, 0.8)
    trend    <- 0.3 * sin(2 * pi * 0.03 * n * t)
    x        <- trend + c(vol_low, vol_high)
    return(list(t=t, signal=x,
                components=list(trend=trend,
                                vol_low=vol_low, vol_high=vol_high)))
  }

  stop(paste("Scénario inconnu:", scenario))
}


#' Simule des rendements bivariés depuis une copule donnée
#'
#' @param n           integer — Nombre d'observations
#' @param copula_type character — "gaussian","student","clayton","gumbel","frank"
#' @param param       numeric  — Paramètre principal (rho ou alpha)
#' @param nu          numeric  — Degrés de liberté (Student uniquement)
#' @param seed        integer  — Reproductibilité
#' @return data.frame(u, v, r1, r2)
generate_bivariate_returns <- function(n           = 500,
                                        copula_type = "clayton",
                                        param       = 2.0,
                                        nu          = 4,
                                        seed        = 42) {
  library(copula)
  set.seed(seed)

  cop <- switch(copula_type,
    "gaussian" = normalCopula(param = min(max(param, -0.99), 0.99), dim = 2),
    "student"  = tCopula(param = min(max(param, -0.99), 0.99),
                          dim = 2, df = nu),
    "clayton"  = claytonCopula(param = max(param, 0.01), dim = 2),
    "gumbel"   = gumbelCopula(param  = max(param, 1.0),  dim = 2),
    "frank"    = frankCopula(param   = param,             dim = 2),
    stop(paste("Copule inconnue:", copula_type))
  )

  uv  <- rCopula(n, cop)
  r1  <- qt(uv[,1], df = 5) * 0.010 + 0.0002
  r2  <- qt(uv[,2], df = 5) * 0.008 + 0.0001

  return(data.frame(u = uv[,1], v = uv[,2], r1 = r1, r2 = r2))
}


# ─────────────────────────────────────────────────────────────
# SECTION 5 : UTILITAIRES STATISTIQUES
# ─────────────────────────────────────────────────────────────

#' Calcule les pseudo-observations (rangs normalisés) d'un data.frame
#'
#' @param df data.frame — Rendements
#' @return data.frame — Pseudo-observations dans (0,1)
compute_pseudo_obs <- function(df) {
  n   <- nrow(df)
  out <- as.data.frame(lapply(df, function(x) {
    rank(x, ties.method = "average") / (n + 1)
  }))
  colnames(out) <- gsub("^r_", "u_", colnames(df))
  return(out)
}


#' Statistiques descriptives complètes pour les rendements
#'
#' @param df data.frame — Log-rendements
#' @return data.frame — Tableau de statistiques
describe_returns <- function(df) {
  do.call(rbind, lapply(names(df), function(col) {
    r  <- na.omit(df[[col]])
    n  <- length(r)
    mu <- mean(r) * 252
    sg <- sd(r) * sqrt(252)
    sk <- sum((r - mean(r))^3 / sd(r)^3) / n
    ku <- sum((r - mean(r))^4 / sd(r)^4) / n - 3
    data.frame(
      Actif      = col,
      N          = n,
      Rend_ann   = round(mu, 4),
      Vol_ann    = round(sg, 4),
      Skewness   = round(sk, 4),
      Ex_Kurtosis= round(ku, 4),
      VaR_1pct   = round(quantile(r, 0.01), 4),
      VaR_5pct   = round(quantile(r, 0.05), 4),
      Min        = round(min(r), 4),
      Max        = round(max(r), 4),
      stringsAsFactors = FALSE
    )
  }))
}


#' Calcul empirique des coefficients de queue
#'
#' @param u numeric — Pseudo-observations actif A
#' @param v numeric — Pseudo-observations actif B
#' @param q numeric — Quantile (0.05 = queue à 5%)
#' @return list(lambda_L, lambda_U, spearman, kendall)
tail_dependence_empirical <- function(u, v, q = 0.05) {
  n <- length(u)
  mask_L   <- u <= q
  mask_U   <- u >= (1 - q)
  lambda_L <- sum((v <= q) & mask_L) / (sum(mask_L) + 1e-9)
  lambda_U <- sum((v >= (1-q)) & mask_U) / (sum(mask_U) + 1e-9)
  rho_s    <- cor(u, v, method = "spearman")
  tau_k    <- cor(u, v, method = "kendall")
  list(lambda_L = lambda_L, lambda_U = lambda_U,
       spearman  = rho_s,   kendall   = tau_k)
}


# ─────────────────────────────────────────────────────────────
# AUTO-TEST (si lancé directement)
# ─────────────────────────────────────────────────────────────

if (sys.nframe() == 0) {
  cat("=== TEST data_loader.R ===\n")

  # Test signal synthétique (sans internet)
  cat("\n[1] Signal synthétique...\n")
  sig <- generate_synthetic_signal(n = 256, scenario = "flash_crash")
  cat(sprintf("    N=%d  min=%.2f  max=%.2f\n",
              length(sig$signal), min(sig$signal), max(sig$signal)))

  # Test données bivariées simulées
  cat("\n[2] Simulation copule Clayton (alpha=2)...\n")
  sim <- generate_bivariate_returns(n = 200, copula_type = "clayton", param = 2)
  cat(sprintf("    u in [%.3f, %.3f]\n", min(sim$u), max(sim$u)))

  # Test téléchargement Yahoo (nécessite internet)
  cat("\n[3] Téléchargement SPY + GLD (Yahoo Finance)...\n")
  tryCatch({
    df <- get_tp_dataset("sp500_gold",
                          start = "2018-01-01", end = "2023-12-31")
    cat(sprintf("    N=%d  Colonnes: %s\n",
                nrow(df), paste(names(df), collapse=", ")))
    print(describe_returns(df))
  }, error = function(e) {
    cat(sprintf("    [ATTENTION] Internet requis: %s\n", e$message))
  })

  cat("\n[OK] data_loader.R fonctionnel.\n")
}
