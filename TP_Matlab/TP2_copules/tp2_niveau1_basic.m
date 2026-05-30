% ================================================================
% TP2_copules/tp2_niveau1_basic.m
% NIVEAU 1 — BASIC : Simulation et Visualisation des Copules
%
% Objectifs pédagogiques :
%   1. Simuler différentes familles de copules (Gaussienne, Student, Clayton, Gumbel, Frank)
%   2. Visualiser les nuages de dépendance (scatter plots)
%   3. Inverser les marginales pour obtenir des distributions spécifiques
% ================================================================

function tp2_niveau1_basic(save_all)
    if nargin < 1, save_all = false; end
    
    fprintf('\n================================================================\n');
    fprintf('  TP2 COPULES — NIVEAU 1 : SIMULATION ET VISUALISATION\n');
    fprintf('================================================================\n');

    fprintf('\n>>> EXERCICE 1 : Simulation des Copules (Rangs uniformes)\n');
    ex1_simulate_copulas(save_all);

    fprintf('\n>>> EXERCICE 2 : Transformation des Marginales\n');
    ex2_transform_marginals(save_all);

    fprintf('\n================================================================\n');
    fprintf('  TP2 NIVEAU 1 TERMINÉ\n');
    fprintf('================================================================\n');
end

% -------------------------------------------------------------
% EXERCICE 1 : Simulation de Copules
% -------------------------------------------------------------
function ex1_simulate_copulas(save_fig)
    n = 2000;
    
    % Gaussienne (rho = 0.7)
    u_gauss = copularnd('Gaussian', [1, 0.7; 0.7, 1], n);
    
    % Student-t (rho = 0.7, nu = 4)
    u_t = copularnd('t', [1, 0.7; 0.7, 1], 4, n);
    
    % Clayton (alpha = 2)
    u_clayton = copularnd('Clayton', 2, n);
    
    % Gumbel (alpha = 2)
    u_gumbel = copularnd('Gumbel', 2, n);
    
    % Frank (alpha = 5)
    u_frank = copularnd('Frank', 5, n);
    
    fig = figure('Name', 'Familles de Copules (Uniformes)', 'Position', [100, 100, 1500, 500]);
    
    subplot(1,5,1); scatter(u_gauss(:,1), u_gauss(:,2), 5, 'b', 'filled'); 
    title('Gaussienne (\rho=0.7)'); axis square;
    
    subplot(1,5,2); scatter(u_t(:,1), u_t(:,2), 5, 'c', 'filled'); 
    title('Student-t (\rho=0.7, \nu=4)'); axis square;
    
    subplot(1,5,3); scatter(u_clayton(:,1), u_clayton(:,2), 5, 'r', 'filled'); 
    title('Clayton (\alpha=2)'); axis square;
    
    subplot(1,5,4); scatter(u_gumbel(:,1), u_gumbel(:,2), 5, 'm', 'filled'); 
    title('Gumbel (\alpha=2)'); axis square;
    
    subplot(1,5,5); scatter(u_frank(:,1), u_frank(:,2), 5, 'g', 'filled'); 
    title('Frank (\alpha=5)'); axis square;
    
    if save_fig
        saveas(fig, 'tp2_n1_ex1_copulas.png');
    end
end

% -------------------------------------------------------------
% EXERCICE 2 : Marginales
% -------------------------------------------------------------
function ex2_transform_marginals(save_fig)
    n = 2000;
    u_clayton = copularnd('Clayton', 3, n); % Forte dépendance inférieure
    
    % Inversion Gaussienne
    x_norm = norminv(u_clayton(:,1), 0, 1);
    y_norm = norminv(u_clayton(:,2), 0, 1);
    
    % Inversion Student-t
    x_t = tinv(u_clayton(:,1), 3);
    y_t = tinv(u_clayton(:,2), 3);
    
    fig = figure('Name', 'Transformation Marginales', 'Position', [200, 200, 1200, 500]);
    
    subplot(1,3,1); scatter(u_clayton(:,1), u_clayton(:,2), 10, 'r', '.');
    title('Uniformes (Copule Pure)'); axis square; grid on;
    
    subplot(1,3,2); scatter(x_norm, y_norm, 10, 'b', '.');
    title('Marginales Normales'); axis square; grid on;
    
    subplot(1,3,3); scatter(x_t, y_t, 10, 'g', '.');
    title('Marginales Student-t'); axis square; grid on;
    
    if save_fig
        saveas(fig, 'tp2_n1_ex2_marginals.png');
    end
end
