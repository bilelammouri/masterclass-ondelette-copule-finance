% ================================================================
% TP2_copules/tp2_niveau2_estimation.m
% NIVEAU 2 — INTERMÉDIAIRE : Estimation IFM (Maximum de Vraisemblance)
% ================================================================

function tp2_niveau2_estimation(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP2 COPULES — NIVEAU 2 : ESTIMATION MLE\n');
    fprintf('================================================================\n');

    fprintf('\n>>> Chargement données S&P 500 / Gold...\n');
    [data, ~, names] = data_loader('sp500_gold');
    
    % 1. Pseudo-observations (Rangs)
    U = compute_pseudo_obs(data);
    u = U(:,1); v = U(:,2);
    
    fig1 = figure('Name', 'Pseudo-Observations', 'Position', [100, 100, 600, 500]);
    scatter(u, v, 10, 'b', '.');
    title('Nuage de Rangs Empiriques (S&P 500 vs Gold)');
    xlabel('Rangs S&P 500'); ylabel('Rangs Gold');
    axis square; grid on;
    
    if save_all
        saveas(fig1, 'tp2_n2_pseudo_obs.png');
    end

    % 2. Estimation MLE pour plusieurs familles via copulafit
    fprintf('\n>>> Estimation des Paramètres (Maximum de Vraisemblance)\n');
    
    families = {'Gaussian', 't', 'Clayton', 'Gumbel', 'Frank'};
    n = length(u);
    results = cell(length(families), 4); % Famille, Paramètre, AIC, BIC
    
    for i = 1:length(families)
        fam = families{i};
        try
            [paramHat, paramCI] = copulafit(fam, U);
            
            % Calcul de la Log-Vraisemblance via copulapdf
            pdf_vals = copulapdf(fam, U, paramHat);
            pdf_vals = max(pdf_vals, 1e-10); % Éviter log(0)
            LL = sum(log(pdf_vals));
            
            % Paramètres k
            if strcmp(fam, 't'), k = 2; else, k = 1; end
            
            aic = -2*LL + 2*k;
            bic = -2*LL + k*log(n);
            
            % Formatage des paramètres pour l'affichage
            if length(paramHat) == 1
                p_str = sprintf('%.4f', paramHat);
            else
                p_str = sprintf('rho=%.4f, nu=%.2f', paramHat(1,2), paramHat(2)); % Cas Student (Matrice + ddl)
            end
            
            results(i, :) = {fam, p_str, aic, bic};
            fprintf('  %10s : Param(s) = %s | AIC = %.2f | BIC = %.2f\n', fam, p_str, aic, bic);
            
        catch ME
            fprintf('  %10s : Erreur lors de l''estimation (%s)\n', fam, ME.message);
        end
    end

    fprintf('\n================================================================\n');
    fprintf('  TP2 NIVEAU 2 TERMINÉ\n');
    fprintf('================================================================\n');
end
