% ================================================================
% TP3_hybride/tp3_wavelet_copula.m
% NIVEAU 1 — BASIC : Pipeline Complet Ondelettes + Copules
% ================================================================

function tp3_wavelet_copula(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP3 HYBRIDE — NIVEAU 1 : PIPELINE COMPLET\n');
    fprintf('================================================================\n');

    fprintf('\n>>> 1. Chargement et MODWT...\n');
    [data, ~, names] = data_loader('sp500_gold');
    r_sp500 = data(:, 1);
    r_gold = data(:, 2);
    
    level = 4;
    wavelet_name = 'sym4';
    
    wt1 = modwt(r_sp500, wavelet_name, level);
    wt2 = modwt(r_gold, wavelet_name, level);
    
    fprintf('\n>>> 2. Estimation de Copules par Échelle de temps...\n');
    % On s'intéresse aux échelles D1 (court terme) et D4 (long terme)
    
    % Extraction D1 (Ligne 1 de modwt) et D4 (Ligne 4)
    d1_sp500 = wt1(1, :)'; d1_gold = wt2(1, :)';
    d4_sp500 = wt1(4, :)'; d4_gold = wt2(4, :)';
    
    % Pseudo obs
    U_d1 = compute_pseudo_obs([d1_sp500, d1_gold]);
    U_d4 = compute_pseudo_obs([d4_sp500, d4_gold]);
    
    % Copulafit (Clayton)
    alpha_d1 = copulafit('Clayton', U_d1);
    alpha_d4 = copulafit('Clayton', U_d4);
    
    fprintf('  Paramètre Clayton sur D1 (Court terme) : %.4f\n', alpha_d1);
    fprintf('  Paramètre Clayton sur D4 (Long terme)  : %.4f\n', alpha_d4);
    
    fig = figure('Name', 'Hybride MODWT-Copules', 'Position', [100, 100, 1000, 500]);
    
    subplot(1,2,1);
    scatter(U_d1(:,1), U_d1(:,2), 10, 'b', '.');
    title(sprintf('Dépendance Court Terme (D1)\n\\alpha = %.2f', alpha_d1));
    axis square; grid on;
    
    subplot(1,2,2);
    scatter(U_d4(:,1), U_d4(:,2), 10, 'r', '.');
    title(sprintf('Dépendance Long Terme (D4)\n\\alpha = %.2f', alpha_d4));
    axis square; grid on;
    
    if save_all
        saveas(fig, 'tp3_n1_hybride.png');
    end

    fprintf('\n================================================================\n');
    fprintf('  TP3 NIVEAU 1 TERMINÉ\n');
    fprintf('================================================================\n');
end
