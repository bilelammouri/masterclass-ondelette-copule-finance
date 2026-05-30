"""
run_all_tp.py
==============
Script principal — Lance tous les TPs dans l'ordre pédagogique.
Chaque TP peut être lancé indépendamment ou en séquence complète.

Usage
-----
    # Tout lancer (avec sauvegarde des figures)
    python run_all_tp.py --all --save

    # Un seul module
    python run_all_tp.py --tp1
    python run_all_tp.py --tp2
    python run_all_tp.py --tp3

    # Un niveau spécifique
    python run_all_tp.py --tp1-n1   # Ondelettes Niveau 1 (synthétique)
    python run_all_tp.py --tp1-n2   # Ondelettes Niveau 2 (données réelles)
    python run_all_tp.py --tp2-n1   # Copules Niveau 1
    python run_all_tp.py --tp2-n2   # Copules Niveau 2
    python run_all_tp.py --tp2-n3   # Copules Niveau 3
    python run_all_tp.py --tp3      # Hybride Wavelet-Copula
"""

import sys
import os
import argparse
import time

# ─────────────────────────────────────────────────────
# VÉRIFICATION DES DÉPENDANCES
# ─────────────────────────────────────────────────────

def check_dependencies() -> dict:
    """
    Vérifie que les packages requis sont installés.
    Retourne un dict {package: installed (bool)}.
    """
    packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'scipy': 'scipy',
        'pywt': 'PyWavelets',
        'yfinance': 'yfinance',
        'arch': 'arch',
        'seaborn': 'seaborn',
    }
    status = {}
    for mod_name, pkg_name in packages.items():
        try:
            __import__(mod_name)
            status[pkg_name] = True
        except ImportError:
            status[pkg_name] = False
    return status


def print_dependency_report(status: dict) -> bool:
    """Affiche le rapport de dépendances. Retourne True si tout est OK."""
    print("\n" + "="*55)
    print("  VÉRIFICATION DES DÉPENDANCES")
    print("="*55)
    all_ok = True
    for pkg, installed in status.items():
        icon = "✓" if installed else "✗"
        print(f"  [{icon}] {pkg}")
        if not installed:
            all_ok = False

    if not all_ok:
        print("\n  [!] Packages manquants. Exécuter :")
        print("      pip install -r requirements.txt")
    else:
        print("\n  Toutes les dépendances sont présentes !")
    print("="*55)
    return all_ok


# ─────────────────────────────────────────────────────
# MENU INTERACTIF
# ─────────────────────────────────────────────────────

MENU = """
╔══════════════════════════════════════════════════════════════╗
║     FORMATION ONDELETTES & COPULES EN FINANCE DE MARCHÉ      ║
║     Travaux Pratiques Python — Du Basic à la Publication     ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  MODULE 1 — ONDELETTES                                       ║
║    [1] Niveau 1 : Décomposition DWT (signal synthétique)     ║
║    [2] Niveau 2 : MODWT sur données réelles (yfinance)       ║
║    [3] Niveau 3 : WTC Cohérence et Phase (avancé)            ║
║                                                              ║
║  MODULE 2 — COPULES                                          ║
║    [4] Niveau 1 : Simulation et visualisation                ║
║    [5] Niveau 2 : Estimation MLE + AIC/BIC (données réelles) ║
║    [6] Niveau 3 : VaR Monte Carlo + DCC dynamique            ║
║                                                              ║
║  MODULE 3 — HYBRIDE                                          ║
║    [7] Niveau 1 : Pipeline Wavelet-Copula complet            ║
║    [8] Niveau 2 : Visuels Avancés (Phase CWT & Copules 3D)   ║
║                                                              ║
║  MODULE 4 — MASTERCLASS                                      ║
║    [9] Pipeline Magistral : GARCH + Ondelettes + Copules     ║
║                                                              ║
║  MODULE 5 — Ph.D. ADVANCED                                   ║
║    [10] Vine Copulas (Multidimensionnel)                     ║
║    [11] Wavelet-LSTM (Deep Learning)                         ║
║    [12] DCC-GARCH Copula (Dynamique Pure)                    ║
║    [13] Partial Wavelet Coherence (PWC) Multivariée          ║
║                                                              ║
║    [A] Lancer TOUS les TPs séquentiellement                  ║
║    [Q] Quitter                                               ║
╚══════════════════════════════════════════════════════════════╝

Votre choix : """


def run_interactive():
    """Mode interactif avec menu."""
    while True:
        choice = input(MENU).strip().upper()

        if choice == 'Q':
            print("\n  Au revoir !\n")
            break

        elif choice == '1':
            from TP1_ondelettes.tp1_niveau1_basic import run_tp1_niveau1
            run_tp1_niveau1(save_all=False)

        elif choice == '2':
            from TP1_ondelettes.tp1_niveau2_finance import run_tp1_niveau2
            run_tp1_niveau2(save_all=False)

        elif choice == '3':
            from TP1_ondelettes.tp1_niveau3_wtc import run_tp1_niveau3
            run_tp1_niveau3(save_all=False)

        elif choice == '4':
            from TP2_copules.tp2_niveau1_basic import run_tp2_niveau1
            run_tp2_niveau1(save_all=False)

        elif choice == '5':
            from TP2_copules.tp2_niveau2_estimation import run_tp2_niveau2
            run_tp2_niveau2(save_all=False)

        elif choice == '6':
            from TP2_copules.tp2_niveau3_avance import run_tp2_niveau3
            run_tp2_niveau3(save_all=False)

        elif choice == '7':
            from TP3_hybride.tp3_wavelet_copula import run_tp3_hybride
            run_tp3_hybride(save_all=False)

        elif choice == '8':
            from TP3_hybride.tp3_niveau2_visualisation import run_tp3_niveau2
            run_tp3_niveau2(save_all=False)

        elif choice == '9':
            from TP4_masterclass.mclass_magistral_advanced import run_mclass_advanced
            run_mclass_advanced(save_all=False)

        elif choice == '10':
            from TP5_PhD_Advanced.tp5_1_vine_copulas import run_tp5_1
            run_tp5_1(save_all=False)

        elif choice == '11':
            from TP5_PhD_Advanced.tp5_2_wavelet_lstm import run_tp5_2
            run_tp5_2(save_all=False)

        elif choice == '12':
            from TP5_PhD_Advanced.tp5_3_dcc_copula import run_tp5_3
            run_tp5_3(save_all=False)

        elif choice == '13':
            from TP5_PhD_Advanced.tp5_4_pwc_multivariee import run_tp5_4
            run_tp5_4(save_all=False)

        elif choice == 'A':
            run_all_sequential(save_all=False)

        else:
            print(f"\n  Choix '{choice}' invalide. Réessayer.")

        input("\n  [Appuyer sur Entrée pour continuer...]")


def run_all_sequential(save_all: bool = False):
    """Lance tous les TPs dans l'ordre pédagogique."""
    print("\n" + "="*65)
    print("  LANCEMENT SÉQUENTIEL DE TOUS LES TPs")
    print("="*65)

    t0 = time.time()
    errors = []

    modules = [
        ("TP1 Ondelettes — Niveau 1 (Synthétique)",
         "TP1_ondelettes.tp1_niveau1_basic", "run_tp1_niveau1"),
        ("TP1 Ondelettes — Niveau 2 (Données Réelles)",
         "TP1_ondelettes.tp1_niveau2_finance", "run_tp1_niveau2"),
        ("TP1 Ondelettes — Niveau 3 (WTC & PWC)",
         "TP1_ondelettes.tp1_niveau3_wtc", "run_tp1_niveau3"),
        ("TP2 Copules — Niveau 1 (Simulation)",
         "TP2_copules.tp2_niveau1_basic", "run_tp2_niveau1"),
        ("TP2 Copules — Niveau 2 (Estimation MLE)",
         "TP2_copules.tp2_niveau2_estimation", "run_tp2_niveau2"),
        ("TP2 Copules — Niveau 3 (VaR + DCC)",
         "TP2_copules.tp2_niveau3_avance", "run_tp2_niveau3"),
        ("TP3 Hybride — Wavelet-Copula",
         "TP3_hybride.tp3_wavelet_copula", "run_tp3_hybride"),
        ("TP3 Hybride — Niveau 2 (Visuels Avancés)",
         "TP3_hybride.tp3_niveau2_visualisation", "run_tp3_niveau2"),
        ("TP4 Masterclass — Pipeline Magistral",
         "TP4_masterclass.mclass_magistral_advanced", "run_mclass_advanced"),
        ("TP5 Ph.D. — Vine Copulas",
         "TP5_PhD_Advanced.tp5_1_vine_copulas", "run_tp5_1"),
        ("TP5 Ph.D. — Wavelet-LSTM",
         "TP5_PhD_Advanced.tp5_2_wavelet_lstm", "run_tp5_2"),
        ("TP5 Ph.D. — DCC-GARCH Copula",
         "TP5_PhD_Advanced.tp5_3_dcc_copula", "run_tp5_3"),
        ("TP5 Ph.D. — Partial Wavelet Coherence",
         "TP5_PhD_Advanced.tp5_4_pwc_multivariee", "run_tp5_4"),
    ]

    for name, module_path, func_name in modules:
        print(f"\n{'─'*65}")
        print(f"  Démarrage : {name}")
        print(f"{'─'*65}")
        try:
            import importlib
            mod  = importlib.import_module(module_path)
            func = getattr(mod, func_name)
            func(save_all=save_all)
        except Exception as e:
            print(f"\n  [ERREUR] {name} : {e}")
            errors.append((name, str(e)))

    elapsed = time.time() - t0
    print("\n" + "="*65)
    print(f"  TOUS LES TPs TERMINÉS — Durée totale : {elapsed:.1f}s")
    if errors:
        print(f"\n  [!] {len(errors)} erreur(s) rencontrée(s) :")
        for n, e in errors:
            print(f"    - {n} : {e}")
    else:
        print("  Aucune erreur — Félicitations !")
    print("="*65)


# ─────────────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────────────

if __name__ == "__main__":
    # Ajouter le répertoire courant au path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    # Vérifier les dépendances
    dep_status = check_dependencies()
    print_dependency_report(dep_status)

    # Parser arguments CLI
    parser = argparse.ArgumentParser(
        description="TPs Formation Ondelettes & Copules"
    )
    parser.add_argument('--all',   action='store_true', help='Lancer tous les TPs')
    parser.add_argument('--save',  action='store_true', help='Sauvegarder les figures')
    parser.add_argument('--tp1',   action='store_true', help='Module Ondelettes complet')
    parser.add_argument('--tp1-n1',action='store_true', help='Ondelettes Niveau 1')
    parser.add_argument('--tp1-n2',action='store_true', help='Ondelettes Niveau 2')
    parser.add_argument('--tp1-n3',action='store_true', help='Ondelettes Niveau 3')
    parser.add_argument('--tp2',   action='store_true', help='Module Copules complet')
    parser.add_argument('--tp2-n1',action='store_true', help='Copules Niveau 1')
    parser.add_argument('--tp2-n2',action='store_true', help='Copules Niveau 2')
    parser.add_argument('--tp2-n3',action='store_true', help='Copules Niveau 3')
    parser.add_argument('--tp3',   action='store_true', help='Module Hybride complet')
    parser.add_argument('--tp3-n2',action='store_true', help='Hybride Niveau 2')
    parser.add_argument('--tp4',   action='store_true', help='Module Masterclass Pipeline Complet')
    parser.add_argument('--menu',  action='store_true', help='Menu interactif')
    args = parser.parse_args()

    save = args.save

    if args.all:
        run_all_sequential(save_all=save)
    elif args.tp1:
        from TP1_ondelettes.tp1_niveau1_basic import run_tp1_niveau1
        from TP1_ondelettes.tp1_niveau2_finance import run_tp1_niveau2
        from TP1_ondelettes.tp1_niveau3_wtc import run_tp1_niveau3
        run_tp1_niveau1(save_all=save)
        run_tp1_niveau2(save_all=save)
        run_tp1_niveau3(save_all=save)
    elif getattr(args, 'tp1_n1', False):
        from TP1_ondelettes.tp1_niveau1_basic import run_tp1_niveau1
        run_tp1_niveau1(save_all=save)
    elif getattr(args, 'tp1_n2', False):
        from TP1_ondelettes.tp1_niveau2_finance import run_tp1_niveau2
        run_tp1_niveau2(save_all=save)
    elif getattr(args, 'tp1_n3', False):
        from TP1_ondelettes.tp1_niveau3_wtc import run_tp1_niveau3
        run_tp1_niveau3(save_all=save)
    elif args.tp2:
        from TP2_copules.tp2_niveau1_basic import run_tp2_niveau1
        from TP2_copules.tp2_niveau2_estimation import run_tp2_niveau2
        from TP2_copules.tp2_niveau3_avance import run_tp2_niveau3
        run_tp2_niveau1(save_all=save)
        run_tp2_niveau2(save_all=save)
        run_tp2_niveau3(save_all=save)
    elif getattr(args, 'tp2_n1', False):
        from TP2_copules.tp2_niveau1_basic import run_tp2_niveau1
        run_tp2_niveau1(save_all=save)
    elif getattr(args, 'tp2_n2', False):
        from TP2_copules.tp2_niveau2_estimation import run_tp2_niveau2
        run_tp2_niveau2(save_all=save)
    elif getattr(args, 'tp2_n3', False):
        from TP2_copules.tp2_niveau3_avance import run_tp2_niveau3
        run_tp2_niveau3(save_all=save)
    elif args.tp3:
        from TP3_hybride.tp3_wavelet_copula import run_tp3_hybride
        from TP3_hybride.tp3_niveau2_visualisation import run_tp3_niveau2
        run_tp3_hybride(save_all=save)
        run_tp3_niveau2(save_all=save)
    elif getattr(args, 'tp3_n2', False):
        from TP3_hybride.tp3_niveau2_visualisation import run_tp3_niveau2
        run_tp3_niveau2(save_all=save)
    elif args.tp4:
        from TP4_masterclass.mclass_magistral_advanced import run_mclass_advanced
        run_mclass_advanced(save_all=save)
    else:
        # Par défaut : menu interactif
        run_interactive()
