% ================================================================
% TP4_masterclass/mclass_magistral_advanced.m
% MODULE 4 — MASTERCLASS : Protocole Académique en 7 Étapes
%
% Pipeline :
%   STEP 1 : Téléchargement (S&P 500, Gold)
%   STEP 2 : Présentation graphique
%   STEP 3 : Stationnarité (Test ADF)
%   STEP 4 : Modélisation GARCH(1,1)
%   STEP 5 : MODWT / MRA
%   STEP 6 : Wavelet Coherence (WTC)
%   STEP 7 : Modélisation Copules
% ================================================================

function mclass_magistral_advanced(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP4 MASTERCLASS — PROTOCOLE ACADÉMIQUE DE RECHERCHE\n');
    fprintf('================================================================\n');

    t0 = tic;

    %% STEP 1: Téléchargement
    fprintf('\n>>> STEP 1: Téléchargement des Séries\n');
    [data, dates, names] = data_loader('sp500_gold');
    r_sp500 = data(:, 1);
    r_gold = data(:, 2);

    %% STEP 2: Présentation
    fprintf('\n>>> STEP 2: Présentation Graphique\n');
    fig1 = figure('Name', 'STEP 2: Séries Temporelles', 'Position', [100, 100, 1000, 400]);
    plot(dates, r_sp500, 'b', 'LineWidth', 0.5); hold on;
    plot(dates, r_gold, 'r', 'LineWidth', 0.5);
    title('Log-Rendements S&P 500 et Gold');
    legend('S&P 500', 'Gold'); grid on;
    if save_all, saveas(fig1, 'step2_presentation.png'); end

    %% STEP 3: Stationnarité
    fprintf('\n>>> STEP 3: Stationnarité (Test ADF)\n');
    [h_sp500, p_sp500] = adftest(r_sp500);
    [h_gold, p_gold]   = adftest(r_gold);
    fprintf('  S&P 500 : p-value = %.4e -> %s\n', p_sp500, check_stat(h_sp500));
    fprintf('  Gold    : p-value = %.4e -> %s\n', p_gold, check_stat(h_gold));

    %% STEP 4: GARCH
    fprintf('\n>>> STEP 4: Modélisation GARCH(1,1)\n');
    % Modèle GARCH(1,1) pour extraire les résidus standardisés
    mdl = garch(1,1);
    [~, ~, v_sp500] = estimate(mdl, r_sp500, 'Display', 'off');
    [~, ~, v_gold]  = estimate(mdl, r_gold, 'Display', 'off');
    
    res_sp500 = r_sp500 ./ sqrt(v_sp500);
    res_gold  = r_gold ./ sqrt(v_gold);

    %% STEP 5: MODWT
    fprintf('\n>>> STEP 5: Décomposition MODWT\n');
    level = 4;
    wt_sp500 = modwt(res_sp500, 'sym4', level);
    wt_gold  = modwt(res_gold, 'sym4', level);

    % On extrait D4 pour l'analyse de copule (Long terme)
    d4_sp500 = wt_sp500(4, :)';
    d4_gold  = wt_gold(4, :)';

    %% STEP 6: Wavelet Coherence
    fprintf('\n>>> STEP 6: Wavelet Coherence (WTC)\n');
    fig2 = figure('Name', 'STEP 6: WTC', 'Position', [150, 150, 1000, 600]);
    wcoherence(res_sp500, res_gold, hours(1));
    title('WTC sur Résidus GARCH (S&P 500 vs Gold)');
    if save_all, saveas(fig2, 'step6_wtc.png'); end

    %% STEP 7: Copules
    fprintf('\n>>> STEP 7: Modélisation Copules sur D4\n');
    U_d4 = compute_pseudo_obs([d4_sp500, d4_gold]);
    
    % Estimation Clayton
    alpha_clayton = copulafit('Clayton', U_d4);
    lambda_L = 2^(-1/alpha_clayton);
    fprintf('  Copule Clayton sur D4 : alpha = %.4f (lambda_L = %.4f)\n', alpha_clayton, lambda_L);
    
    fig3 = figure('Name', 'STEP 7: Copules', 'Position', [200, 200, 600, 500]);
    scatter(U_d4(:,1), U_d4(:,2), 10, 'r', '.');
    title(sprintf('Dépendance Long Terme (D4)\n\\alpha_{Clayton} = %.2f', alpha_clayton));
    axis square; grid on;
    if save_all, saveas(fig3, 'step7_copulas.png'); end

    elapsed = toc(t0);
    fprintf('\n================================================================\n');
    fprintf('  PROTOCOLE TERMINÉ AVEC SUCCÈS — Durée : %.1f s\n', elapsed);
    fprintf('================================================================\n');
end

function str = check_stat(h)
    if h == 1
        str = 'Stationnaire';
    else
        str = 'Non Stationnaire';
    end
end
