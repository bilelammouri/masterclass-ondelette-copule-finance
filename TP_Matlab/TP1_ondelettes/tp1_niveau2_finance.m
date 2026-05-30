% ================================================================
% TP1_ondelettes/tp1_niveau2_finance.m
% NIVEAU 2 — INTERMÉDIAIRE : MODWT sur données réelles
% ================================================================

function tp1_niveau2_finance(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP1 ONDELETTES — NIVEAU 2 : MODWT (Données Réelles)\n');
    fprintf('================================================================\n');

    % 1. Chargement des données
    fprintf('\n>>> Chargement des données (S&P 500 et Gold)...\n');
    [data, dates, names] = data_loader('sp500_gold');
    r_sp500 = data(:, 1);
    
    % 2. MODWT
    fprintf('\n>>> EXERCICE 1 : Décomposition MODWT (S&P 500)\n');
    level = 4;
    wavelet_name = 'sym4';
    
    % modwt retourne une matrice (Level+1) x N
    % Lignes 1 à L : Détails (D1 à DL)
    % Ligne L+1 : Approximation (AL)
    wt = modwt(r_sp500, wavelet_name, level);
    
    % 3. MRA (Multi-Resolution Analysis)
    % imodwt avec sélection de coefficients permet de reconstruire chaque composante
    mra_res = zeros(level + 1, length(r_sp500));
    for j = 1:level+1
        w = zeros(size(wt));
        w(j, :) = wt(j, :);
        mra_res(j, :) = imodwt(w, wavelet_name);
    end
    
    fig = figure('Name', 'MODWT S&P 500', 'Position', [100, 100, 1200, 900]);
    
    subplot(level+2, 1, 1);
    plot(r_sp500, 'k');
    title('Log-Rendements S&P 500'); axis tight;
    
    for i = 1:level
        subplot(level+2, 1, i+1);
        plot(mra_res(i, :), 'Color', [0.8, 0.2, 0.2]);
        title(sprintf('Détail D%d (MODWT)', i)); axis tight;
    end
    
    subplot(level+2, 1, level+2);
    plot(mra_res(level+1, :), 'b');
    title(sprintf('Approximation A%d', level)); axis tight;
    
    if save_all
        saveas(fig, 'tp1_n2_modwt.png');
    end

    % 4. Analyse de Variance
    fprintf('\n>>> EXERCICE 2 : Décomposition de la Variance par Échelle\n');
    var_total = var(r_sp500);
    var_scales = var(mra_res, 0, 2);
    
    fprintf('  Variance Totale : %.6f\n', var_total);
    for i = 1:level
        fprintf('  D%d (Jours %d-%d) : %.2f%%\n', i, 2^i, 2^(i+1), 100 * var_scales(i)/sum(var_scales));
    end
    fprintf('  A%d (> %d Jours) : %.2f%%\n', level, 2^(level+1), 100 * var_scales(level+1)/sum(var_scales));

    fprintf('\n================================================================\n');
    fprintf('  TP1 NIVEAU 2 TERMINÉ\n');
    fprintf('================================================================\n');
end
