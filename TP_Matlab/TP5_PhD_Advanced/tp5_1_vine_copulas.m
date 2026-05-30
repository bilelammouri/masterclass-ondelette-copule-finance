% ================================================================
% TP5_PhD_Advanced/tp5_1_vine_copulas.m
% NIVEAU Ph.D. — Module 1 : Vine Copulas (C-Vine simplifié 3D)
% ================================================================

function tp5_1_vine_copulas(save_all)
    if nargin < 1, save_all = false; end
    addpath('../../TP_Matlab/utils'); % Ajuster selon le besoin
    
    fprintf('\n================================================================\n');
    fprintf('  [TP5 - Mod 1] Vine Copulas (Multidimensionnel)\n');
    fprintf('================================================================\n');

    fprintf('NOTE: MATLAB (Statistics Toolbox) ne possède pas de fonction native\n');
    fprintf('pour les Vine Copulas. Nous implémentons ici un C-Vine bivarié (3 variables)\n');
    fprintf('à but pédagogique (Y, X1, X2).\n\n');

    % 1. Données simulées (3 variables corrélées)
    n = 1000;
    cov_mat = [1, 0.7, 0.5; 0.7, 1, 0.4; 0.5, 0.4, 1];
    data = mvnrnd([0, 0, 0], cov_mat, n);
    
    % 2. Pseudo-observations
    U = zeros(n, 3);
    for i=1:3
        U(:,i) = tiedrank(data(:,i)) / (n+1);
    end
    
    % Arbre 1 : Dépendances inconditionnelles avec le noeud racine (Variable 1)
    % C12
    rho_12 = copulafit('Gaussian', [U(:,1), U(:,2)]);
    fprintf('  Arbre 1 (C12) - Paramètre Gaussien : %.4f\n', rho_12);
    
    % C13
    rho_13 = copulafit('Gaussian', [U(:,1), U(:,3)]);
    fprintf('  Arbre 1 (C13) - Paramètre Gaussien : %.4f\n', rho_13);
    
    % Arbre 2 : Dépendance conditionnelle C23|1
    % On calcule les observations conditionnelles h-functions
    % h(v|u, rho) = P(V <= v | U = u)
    % Pour une copule gaussienne : h(v|u, rho) = normcdf( (norminv(v) - rho*norminv(u)) / sqrt(1-rho^2) )
    
    h2_1 = normcdf( (norminv(U(:,2)) - rho_12*norminv(U(:,1))) / sqrt(1-rho_12^2) );
    h3_1 = normcdf( (norminv(U(:,3)) - rho_13*norminv(U(:,1))) / sqrt(1-rho_13^2) );
    
    rho_23_1 = copulafit('Gaussian', [h2_1, h3_1]);
    fprintf('  Arbre 2 (C23|1) - Paramètre Gaussien conditionnel : %.4f\n', rho_23_1);
    
    % --- Visualisation ---
    fig = figure('Name', 'C-Vine Copula (3D)', 'Position', [100, 100, 1200, 400]);
    
    subplot(1,3,1);
    scatter(U(:,1), U(:,2), 10, 'b', '.');
    title(sprintf('Arbre 1 : C12\n\\rho = %.2f', rho_12));
    xlabel('U1'); ylabel('U2'); axis square; grid on;
    
    subplot(1,3,2);
    scatter(U(:,1), U(:,3), 10, 'r', '.');
    title(sprintf('Arbre 1 : C13\n\\rho = %.2f', rho_13));
    xlabel('U1'); ylabel('U3'); axis square; grid on;
    
    subplot(1,3,3);
    scatter(h2_1, h3_1, 10, 'g', '.');
    title(sprintf('Arbre 2 : C23|1\n\\rho_{23|1} = %.2f', rho_23_1));
    xlabel('V2|1'); ylabel('V3|1'); axis square; grid on;
    
    if save_all
        saveas(fig, 'tp5_1_cvine.png');
    end

    fprintf('\n================================================================\n');
end
