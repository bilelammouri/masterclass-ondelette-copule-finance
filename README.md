<p align="center">
  <h1 align="center">📈 MasterClass — Wavelets & Copulas in Financial Econometrics</h1>
  <p align="center">
    <em>A comprehensive, tri-lingual pedagogical and research framework<br>for advanced financial time-series analysis.</em>
  </p>
</p>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Status-Complete-2ea44f?style=for-the-badge" alt="Status"></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="#"><img src="https://img.shields.io/badge/R-4.0+-276DC3?style=for-the-badge&logo=r&logoColor=white" alt="R"></a>
  <a href="#"><img src="https://img.shields.io/badge/MATLAB-R2022a+-EF6C00?style=for-the-badge" alt="MATLAB"></a>
  <a href="#"><img src="https://img.shields.io/badge/Level-Master%20→%20Ph.D.-8A2BE2?style=for-the-badge" alt="Level"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"></a>
</p>

---

## 🎯 Overview

This repository delivers a **production-grade educational framework** combining **Time-Frequency Analysis (Wavelet Transforms)** with **Dependence Structure Modeling (Copulas)** — two of the most powerful techniques in modern quantitative finance.

Whether you are a **Master's student**, **Ph.D. researcher**, or **Quant professional**, this project takes you from foundational signal processing to cutting-edge applications including **Vine Copulas**, **DCC-GARCH**, and **Wavelet-LSTM deep learning** for financial forecasting.

### ✨ Key Highlights

- 🌐 **Tri-lingual parity** — Every module implemented in Python, R, and MATLAB with identical methodology
- 📓 **14 interactive Jupyter Notebooks** with pre-computed outputs for immediate exploration
- 📖 **3 Masterclass PDF documents** providing rigorous theoretical foundations
- 🧪 **5 progressive modules** — from basics to Ph.D.-level research applications
- 🎛️ **Interactive CLI runners** — menu-driven execution in every language
- 📊 **Real financial data** — automated Yahoo Finance ingestion (S&P 500, DJIA, VIX, and more)

---

## 🏗️ Repository Architecture

```
MasterClass_Wavelet_Copulas_in_finance/
│
├── 📂 Docs/                          # Masterclass course materials (PDF)
│   ├── 1- ondelettes.pdf             # Wavelet theory & applications
│   ├── 2- Copules.pdf                # Copula theory & modeling
│   └── 3- Comparaison Ondelette_Copules.pdf  # Hybrid methodology
│
├── 📂 TP_Python/                     # Python implementation
│   ├── Notebook/                     # 14 Jupyter Notebooks (with outputs)
│   ├── TP1_ondelettes/               # Module 1: Wavelet analysis
│   ├── TP2_copules/                  # Module 2: Copula modeling
│   ├── TP3_hybride/                  # Module 3: Wavelet-Copula pipeline
│   ├── TP4_masterclass/              # Module 4: Full research protocol
│   ├── TP5_PhD_Advanced/             # Module 5: Advanced research topics
│   ├── utils/                        # Shared utilities
│   ├── requirements.txt              # Python dependencies
│   └── run_all_tp.py                 # Interactive CLI launcher
│
├── 📂 TP_R/                          # R implementation
│   ├── TP1_ondelettes/ → TP5_PhD_Advanced/
│   ├── utils/
│   ├── packages.R                    # Dependency installer
│   └── run_all_tp.R                  # Interactive CLI launcher
│
├── 📂 TP_Matlab/                     # MATLAB implementation
│   ├── TP1_ondelettes/ → TP5_PhD_Advanced/
│   ├── utils/
│   ├── check_toolboxes.m             # Toolbox verification
│   └── run_all_tp.m                  # Interactive CLI launcher
│
└── README.md
```

---

## 📚 Curriculum — Module Breakdown

### Module 1 · Wavelets (`TP1_ondelettes`)

| Level | Topic | Techniques |
|:---:|---|---|
| 🟢 Basic | DWT on synthetic signals | Haar, Daubechies, Multi-Resolution Analysis |
| 🟡 Finance | MODWT on real log-returns | S&P 500 variance decomposition across time horizons |
| 🔴 Advanced | Bivariate Wavelet Coherence | WTC, Partial WTC, phase arrow lead/lag dynamics |

### Module 2 · Copulas (`TP2_copules`)

| Level | Topic | Techniques |
|:---:|---|---|
| 🟢 Basic | Parametric copula simulation | Gaussian, Student-t, Clayton, Gumbel, Frank |
| 🟡 Estimation | MLE & model selection | IFM method, AIC/BIC comparison on real data |
| 🔴 Advanced | Risk & dynamics | Monte Carlo VaR (Copula vs. Gaussian), rolling-window copulas |

### Module 3 · Hybrid Models (`TP3_hybride`)

| Level | Topic | Techniques |
|:---:|---|---|
| 🟢 Pipeline | Wavelet-Copula integration | MODWT decomposition → scale-by-scale copula estimation |
| 🟡 Visualization | Advanced plotting | CWT scalograms, 3D copula density surfaces |

### Module 4 · Masterclass (`TP4_masterclass`)

A complete **7-step academic research protocol** suitable for a Master's thesis or publication:

```
 1. Data Ingestion (Yahoo Finance)     →  Automated download & cleaning
 2. Visual Exploration                 →  Time-series plots & log-returns
 3. Stationarity Testing               →  Augmented Dickey-Fuller (ADF)
 4. Volatility Filtering               →  GARCH(1,1) → standardized residuals
 5. Wavelet Decomposition              →  MODWT multi-resolution analysis
 6. Wavelet Coherence                  →  Time-frequency co-movement maps
 7. Copula Modeling                    →  Scale-dependent dependence structures
```

### Module 5 · Ph.D. & Quant Advanced (`TP5_PhD_Advanced`)

| Topic | Description |
|---|---|
| **Vine Copulas** | C-Vine / R-Vine multivariate dependence networks for complex portfolios |
| **Wavelet-LSTM** | MODWT detail coefficients as features for LSTM market direction prediction |
| **DCC-GARCH Copula** | Time-varying copula parameters via Dynamic Conditional Correlation |
| **Multivariate PWC** | Partial wavelet coherence — isolating pair co-movement from macro factors |

---

## 🚀 Quick Start

### Python 🐍

```bash
cd TP_Python
pip install -r requirements.txt
python run_all_tp.py
```

### R 📊

```r
setwd("TP_R")
source("packages.R")     # Run once to install dependencies
source("run_all_tp.R")
menu_interactif()
```

### MATLAB 🟦

```matlab
>> cd('TP_Matlab')
>> check_toolboxes       % Verify required toolboxes
>> run_all_tp            % Launch interactive menu
```

> **MATLAB Toolboxes Required:** Wavelet Toolbox · Statistics & Machine Learning Toolbox · Econometrics Toolbox · Deep Learning Toolbox

---

## 🛠️ Dependencies

| Language | Core Libraries |
|---|---|
| **Python** | `PyWavelets` · `scipy` · `arch` · `yfinance` · `tensorflow` · `pyvinecopulib` · `matplotlib` · `seaborn` |
| **R** | `wavelets` · `biwavelet` · `rugarch` · `rmgarch` · `copula` · `VineCopula` · `keras` |
| **MATLAB** | Wavelet Toolbox · Statistics & ML Toolbox · Econometrics Toolbox · Deep Learning Toolbox |

---

## 📖 Documentation

The `Docs/` folder contains three comprehensive **Masterclass PDF documents** covering the theoretical foundations:

| Document | Content |
|---|---|
| `1- ondelettes.pdf` | Wavelet theory — DWT, MODWT, CWT, wavelet families, multi-resolution analysis |
| `2- Copules.pdf` | Copula theory — Sklar's theorem, Archimedean families, estimation, tail dependence |
| `3- Comparaison Ondelette_Copules.pdf` | Hybrid methodology — combining wavelets and copulas for financial analysis |

---

## 🎓 Who Is This For?

| Audience | Recommended Path |
|---|---|
| **Master's students** (Finance / Econometrics) | Modules 1–4 + Masterclass protocol |
| **Ph.D. researchers** (Quantitative Finance) | All modules + Module 5 advanced topics |
| **Quant professionals** | Module 4 (protocol) + Module 5 (production techniques) |
| **Self-learners** | Start with Jupyter Notebooks in `TP_Python/Notebook/` |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a pull request.

---

## ⭐ Support

If you find this project useful for your research or coursework, please consider giving it a ⭐ on GitHub — it helps others discover the resource!

---

<p align="center">
  <em>Developed for advanced pedagogical training in Financial Econometrics and Signal Processing.</em><br>
  <strong>Wavelets × Copulas × Quant Finance</strong>
</p>
