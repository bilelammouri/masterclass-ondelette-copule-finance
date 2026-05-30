% ================================================================
% TP1_ondelettes/tp1_niveau3_wtc.m
% NIVEAU 3 — AVANCÉ : Wavelet Coherence (WTC)
% ================================================================

function tp1_niveau3_wtc(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP1 ONDELETTES — NIVEAU 3 : Wavelet Coherence (WTC)\n');
    fprintf('================================================================\n');

    fprintf('\n>>> EXERCICE 1 : WTC sur signaux couplés\n');
    [data, dates, names] = data_loader('synthetic_coupled');
    y1 = data(:, 1);
    y2 = data(:, 2);
    
    % La fonction wcoherence dans MATLAB calcule la cohérence par ondelettes
    % et gère nativement le cône d'influence (COI) et les flèches de phase.
    
    fig = figure('Name', 'Wavelet Coherence', 'Position', [100, 100, 1000, 600]);
    
    % MATLAB Wavelet Toolbox: wcoherence
    % wcoherence affiche directement le graphe si aucun argument de sortie
    % n'est spécifié, avec flèches de phase et COI.
    wcoherence(y1, y2, hours(1)); 
    title('Wavelet Coherence (WTC) avec Flèches de Phase');
    
    if save_all
        saveas(fig, 'tp1_n3_wtc.png');
    end

    fprintf('\n  => Interprétation des flèches de phase (MATLAB) :\n');
    fprintf('     → (droite)  : En phase\n');
    fprintf('     ← (gauche)  : Anti-phase\n');
    fprintf('     ↓ (bas)     : Y1 en avance sur Y2\n');
    fprintf('     ↑ (haut)    : Y2 en avance sur Y1\n');

    fprintf('\n================================================================\n');
    fprintf('  TP1 NIVEAU 3 TERMINÉ\n');
    fprintf('================================================================\n');
end
