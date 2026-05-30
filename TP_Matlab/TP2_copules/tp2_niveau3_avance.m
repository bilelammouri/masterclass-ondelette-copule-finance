% ================================================================
% TP2_copules/tp2_niveau3_avance.m
% NIVEAU 3 — AVANCÉ : VaR Monte Carlo et Copule Dynamique (Rolling)
% ================================================================

function tp2_niveau3_avance(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP2 COPULES — NIVEAU 3 : AVANCÉ (VaR et Dynamique)\n');
    fprintf('================================================================\n');

    fprintf('\n>>> Chargement données...\n');
    [data, dates, names] = data_loader('sp500_gold');
    r_sp500 = data(:, 1);
    r_gold = data(:, 2);
    
    fprintf('\n>>> EXERCICE 1 : VaR Monte Carlo (Copule vs Gaussienne)\n');
    ex1_var_monte_carlo(r_sp500, r_gold, save_all);

    fprintf('\n>>> EXERCICE 2 : Copule Dynamique (Rolling Window)\n');
    ex2_dynamic_copula(data, dates, save_all);

    fprintf('\n================================================================\n');
    fprintf('  TP2 NIVEAU 3 TERMINÉ\n');
    fprintf('================================================================\n');
end

% -------------------------------------------------------------
% EXERCICE 1 : VaR Monte Carlo
% -------------------------------------------------------------
function ex1_var_monte_carlo(r1, r2, save_fig)
    n_sim = 50000;
    w = [0.5, 0.5]; % Portefeuille équipondéré
    
    % Statistiques marginales
    mu1 = mean(r1); sig1 = std(r1);
    mu2 = mean(r2); sig2 = std(r2);
    rho = corr(r1, r2);
    
    % 1. Simulation Gaussienne
    cov_mat = [sig1^2, rho*sig1*sig2; rho*sig1*sig2, sig2^2];
    sim_gauss = mvnrnd([mu1, mu2], cov_mat, n_sim);
    port_gauss = sim_gauss * w';
    
    % 2. Simulation Copule Clayton (alpha = 2.0) + Marginales Student
    u_clayton = copularnd('Clayton', 2.0, n_sim);
    nu_fit = 5;
    r1_sim = tinv(u_clayton(:,1), nu_fit) * sig1 + mu1;
    r2_sim = tinv(u_clayton(:,2), nu_fit) * sig2 + mu2;
    port_cop = r1_sim * w(1) + r2_sim * w(2);
    
    % 3. Calcul VaR à 95% et 99%
    var95_g = prctile(port_gauss, 5);
    var95_c = prctile(port_cop, 5);
    
    fprintf('  VaR 95%% (Gaussienne) : %.4f\n', var95_g);
    fprintf('  VaR 95%% (Copule)     : %.4f\n', var95_c);
    
    fig = figure('Name', 'VaR Monte Carlo', 'Position', [100, 100, 800, 500]);
    histogram(port_gauss, 100, 'Normalization', 'pdf', 'FaceColor', 'b', 'FaceAlpha', 0.5);
    hold on;
    histogram(port_cop, 100, 'Normalization', 'pdf', 'FaceColor', 'r', 'FaceAlpha', 0.5);
    xline(var95_g, 'b--', 'VaR 95% Gauss', 'LineWidth', 2);
    xline(var95_c, 'r-', 'VaR 95% Copule', 'LineWidth', 2);
    xlim([-0.05, 0.05]);
    title('Distribution Portefeuille : Gaussienne vs Copule Clayton');
    legend('Gaussienne', 'Copule', 'Location', 'NorthWest');
    grid on;
    
    if save_fig
        saveas(fig, 'tp2_n3_ex1_var.png');
    end
end

% -------------------------------------------------------------
% EXERCICE 2 : Copule Dynamique (Rolling Window)
% -------------------------------------------------------------
function ex2_dynamic_copula(data, dates, save_fig)
    n = size(data, 1);
    window = 120;
    alphas = NaN(n, 1);
    
    fprintf('  Estimation roulante sur %d jours (peut prendre quelques instants)...\n', window);
    
    for i = window:n
        window_data = data(i-window+1:i, :);
        U_win = compute_pseudo_obs(window_data);
        
        try
            paramHat = copulafit('Clayton', U_win);
            alphas(i) = paramHat;
        catch
            alphas(i) = NaN;
        end
    end
    
    lambda_L = 2 .^ (-1 ./ alphas); % Coefficient de dépendance de queue inférieure
    
    fig = figure('Name', 'Copule Dynamique', 'Position', [150, 150, 1000, 600]);
    
    subplot(2,1,1);
    plot(dates, alphas, 'r');
    title('Paramètre \alpha_t dynamique (Copule Clayton)');
    ylabel('\alpha'); grid on;
    
    subplot(2,1,2);
    plot(dates, lambda_L, 'm');
    yline(0.5, 'k--', 'Seuil d''alerte');
    title('Coefficient de dépendance de queue (\lambda_L) - Probabilité de krach simultané');
    ylabel('\lambda_L'); grid on;
    
    if save_fig
        saveas(fig, 'tp2_n3_ex2_dynamic.png');
    end
end
