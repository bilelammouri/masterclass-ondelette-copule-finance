% ================================================================
% TP5_PhD_Advanced/tp5_3_dcc_copula.m
% NIVEAU Ph.D. — Module 3 : DCC-GARCH Copula (Dynamique Pure)
% ================================================================

function tp5_3_dcc_copula(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  [TP5 - Mod 3] DCC-GARCH Copula (Dynamique Pure)\n');
    fprintf('================================================================\n');

    v = ver;
    if ~any(strcmp({v.Name}, 'Econometrics Toolbox'))
        fprintf('  [ERREUR] Econometrics Toolbox non installée.\n');
        return;
    end

    fprintf('  Chargement des données...\n');
    [data, dates, names] = data_loader('sp500_gold');
    
    % Modélisation DCC-GARCH (1,1) multivariée dans MATLAB
    % C'est équivalent conceptuellement à une copule gaussienne DCC
    fprintf('  Spécification et estimation du modèle DCC(1,1)...\n');
    
    % Création du modèle DCC
    dcc_mdl = dcc(2, 0, 1, 1); % 2 variables, p=1, q=1 pour la matrice R
    
    % Estimation
    % dcc.estimate estime le modèle et renvoie la matrice de covariance dynamique (Ht)
    try
        [estMdl, ~, Ht] = estimate(dcc_mdl, data, 'Display', 'off');
        
        fprintf('\n  Résumé des paramètres DCC estimés :\n');
        disp(estMdl);
        
        % Extraction de la corrélation dynamique à partir de Ht (Covariance dynamique)
        T = size(data, 1);
        rho_t = zeros(T, 1);
        
        for t = 1:T
            cov_matrix = Ht(:,:,t);
            % Corrélation = Cov(1,2) / sqrt(Var(1)*Var(2))
            rho_t(t) = cov_matrix(1,2) / sqrt(cov_matrix(1,1) * cov_matrix(2,2));
        end
        
        % Visualisation
        fig = figure('Name', 'DCC-GARCH', 'Position', [100, 100, 1000, 400]);
        plot(dates, rho_t, 'Color', [0.5, 0, 0.5], 'LineWidth', 1.5);
        title('Corrélation Dynamique Estimée (DCC-GARCH)');
        ylabel('\rho_t'); xlabel('Date');
        grid on;
        
        if save_all
            saveas(fig, 'tp5_3_dcc_copula.png');
            fprintf('  Figure sauvée : tp5_3_dcc_copula.png\n');
        end
        
    catch ME
        fprintf('  [ERREUR] Lors de l''estimation DCC : %s\n', ME.message);
    end

    fprintf('\n================================================================\n');
end
