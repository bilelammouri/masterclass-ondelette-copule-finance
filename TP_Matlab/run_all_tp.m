% ================================================================
% run_all_tp.m
% Script principal — Lance tous les TPs MATLAB
%
% Usage :
%   run_all_tp
% ================================================================

function run_all_tp()
    clc;
    
    fprintf('\n================================================================\n');
    fprintf('     FORMATION ONDELETTES & COPULES EN FINANCE DE MARCHÉ      \n');
    fprintf('     Travaux Pratiques MATLAB — Du Basic à la Publication     \n');
    fprintf('================================================================\n');
    
    % Vérification des dépendances
    check_toolboxes();
    
    while true
        fprintf('\n╔══════════════════════════════════════════════════════════════╗\n');
        fprintf('║  MODULE 1 — ONDELETTES                                       ║\n');
        fprintf('║    [1] Niveau 1 : Décomposition DWT (signal synthétique)     ║\n');
        fprintf('║    [2] Niveau 2 : MODWT sur données réelles                  ║\n');
        fprintf('║    [3] Niveau 3 : WTC & PWC (Cohérence Ondelettes)           ║\n');
        fprintf('║                                                              ║\n');
        fprintf('║  MODULE 2 — COPULES                                          ║\n');
        fprintf('║    [4] Niveau 1 : Simulation et visualisation                ║\n');
        fprintf('║    [5] Niveau 2 : Estimation MLE + AIC/BIC                   ║\n');
        fprintf('║    [6] Niveau 3 : VaR Monte Carlo + Copule Dynamique         ║\n');
        fprintf('║                                                              ║\n');
        fprintf('║  MODULE 3 — HYBRIDE                                          ║\n');
        fprintf('║    [7] Niveau 1 : Wavelet-Copula pipeline complet            ║\n');
        fprintf('║    [8] Niveau 2 : Visualisations CWT avancées + Copules 3D   ║\n');
        fprintf('║                                                              ║\n');
        fprintf('║  MODULE 4 — MASTERCLASS                                      ║\n');
        fprintf('║    [9] Protocole académique complet (7 étapes)               ║\n');
        fprintf('║                                                              ║\n');
        fprintf('║  MODULE 5 — Ph.D. ADVANCED                                   ║\n');
        fprintf('║    [10] Vine Copulas (Multidimensionnel)                     ║\n');
        fprintf('║    [11] Wavelet-LSTM (Deep Learning)                         ║\n');
        fprintf('║    [12] DCC-GARCH Copula (Dynamique Pure)                    ║\n');
        fprintf('║    [13] Partial Wavelet Coherence (PWC) Multivariée          ║\n');
        fprintf('║                                                              ║\n');
        fprintf('║    [A] Lancer TOUS les TPs séquentiellement                  ║\n');
        fprintf('║    [Q] Quitter                                               ║\n');
        fprintf('╚══════════════════════════════════════════════════════════════╝\n');
        
        choice = upper(strtrim(input('Votre choix : ', 's')));
        
        if strcmp(choice, 'Q')
            fprintf('\n  Au revoir !\n');
            break;
        end
        
        try
            switch choice
                case '1'
                    cd('TP1_ondelettes'); tp1_niveau1_basic(); cd('..');
                case '2'
                    cd('TP1_ondelettes'); tp1_niveau2_finance(); cd('..');
                case '3'
                    cd('TP1_ondelettes'); tp1_niveau3_wtc(); cd('..');
                case '4'
                    cd('TP2_copules'); tp2_niveau1_basic(); cd('..');
                case '5'
                    cd('TP2_copules'); tp2_niveau2_estimation(); cd('..');
                case '6'
                    cd('TP2_copules'); tp2_niveau3_avance(); cd('..');
                case '7'
                    cd('TP3_hybride'); tp3_wavelet_copula(); cd('..');
                case '8'
                    cd('TP3_hybride'); tp3_niveau2_visualisation(); cd('..');
                case '9'
                    cd('TP4_masterclass'); mclass_magistral_advanced(); cd('..');
                case '10'
                    cd('TP5_PhD_Advanced'); tp5_1_vine_copulas(); cd('..');
                case '11'
                    cd('TP5_PhD_Advanced'); tp5_2_wavelet_lstm(); cd('..');
                case '12'
                    cd('TP5_PhD_Advanced'); tp5_3_dcc_copula(); cd('..');
                case '13'
                    cd('TP5_PhD_Advanced'); tp5_4_pwc_multivariee(); cd('..');
                case 'A'
                    run_all_sequential();
                otherwise
                    fprintf('\n  Choix "%s" invalide. Réessayer.\n', choice);
            end
        catch ME
            cd(fileparts(mfilename('fullpath'))); % Retour au dossier racine en cas d'erreur
            fprintf('\n  [ERREUR] L''exécution a échoué : %s\n', ME.message);
        end
    end
end

function run_all_sequential()
    fprintf('\n================================================================\n');
    fprintf('  LANCEMENT SÉQUENTIEL DE TOUS LES TPs (MATLAB)\n');
    fprintf('================================================================\n');
    
    t0 = tic;
    
    cd('TP1_ondelettes'); tp1_niveau1_basic(); cd('..');
    cd('TP1_ondelettes'); tp1_niveau2_finance(); cd('..');
    cd('TP1_ondelettes'); tp1_niveau3_wtc(); cd('..');
    
    cd('TP2_copules'); tp2_niveau1_basic(); cd('..');
    cd('TP2_copules'); tp2_niveau2_estimation(); cd('..');
    cd('TP2_copules'); tp2_niveau3_avance(); cd('..');
    
    cd('TP3_hybride'); tp3_wavelet_copula(); cd('..');
    cd('TP3_hybride'); tp3_niveau2_visualisation(); cd('..');
    
    cd('TP4_masterclass'); mclass_magistral_advanced(); cd('..');
    
    cd('TP5_PhD_Advanced'); tp5_1_vine_copulas(); cd('..');
    cd('TP5_PhD_Advanced'); tp5_2_wavelet_lstm(); cd('..');
    cd('TP5_PhD_Advanced'); tp5_3_dcc_copula(); cd('..');
    cd('TP5_PhD_Advanced'); tp5_4_pwc_multivariee(); cd('..');
    
    elapsed = toc(t0);
    fprintf('\n================================================================\n');
    fprintf('  TOUS LES TPs TERMINÉS — Durée totale : %.1f s\n', elapsed);
    fprintf('================================================================\n');
end
