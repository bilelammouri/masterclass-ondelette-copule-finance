% ================================================================
% TP3_hybride/tp3_niveau2_visualisation.m
% NIVEAU 2 — VISUALISATIONS AVANCÉES : CWT et Copules 3D
% ================================================================

function tp3_niveau2_visualisation(save_all)
    if nargin < 1, save_all = false; end
    
    fprintf('\n================================================================\n');
    fprintf('  TP3 HYBRIDE — NIVEAU 2 : VISUALISATIONS AVANCÉES\n');
    fprintf('================================================================\n');

    fprintf('\n>>> EXERCICE 1 : Scalogramme CWT\n');
    ex1_cwt_scalogram(save_all);

    fprintf('\n>>> EXERCICE 2 : Densités de Copules en 3D\n');
    ex2_copula_3d(save_all);

    fprintf('\n================================================================\n');
    fprintf('  TP3 NIVEAU 2 TERMINÉ\n');
    fprintf('================================================================\n');
end

% -------------------------------------------------------------
% EXERCICE 1 : Scalogramme CWT
% -------------------------------------------------------------
function ex1_cwt_scalogram(save_fig)
    fs = 100;
    t = 0:1/fs:2;
    % Signal combinant deux fréquences distinctes dans le temps
    y = cos(2*pi*10*t) .* (t<1) + cos(2*pi*30*t) .* (t>=1);
    
    fig = figure('Name', 'CWT Scalogram', 'Position', [100, 100, 1000, 600]);
    
    % La fonction cwt dans MATLAB génère le scalogramme (magnitude) directement
    cwt(y, fs);
    title('Scalogramme CWT : Magnitude (Ondelette Morse par défaut)');
    
    if save_fig
        saveas(fig, 'tp3_n2_ex1_cwt.png');
    end
end

% -------------------------------------------------------------
% EXERCICE 2 : Densités de Copules 3D
% -------------------------------------------------------------
function ex2_copula_3d(save_fig)
    u = linspace(0.01, 0.99, 50);
    v = linspace(0.01, 0.99, 50);
    [U, V] = meshgrid(u, v);
    
    % Densité Gaussienne (rho=0.7)
    pdf_gauss = copulapdf('Gaussian', [U(:), V(:)], [1, 0.7; 0.7, 1]);
    Z_gauss = reshape(pdf_gauss, size(U));
    
    % Densité Clayton (alpha=2)
    pdf_clayton = copulapdf('Clayton', [U(:), V(:)], 2);
    Z_clayton = reshape(pdf_clayton, size(U));
    
    fig = figure('Name', 'Copules 3D', 'Position', [150, 150, 1200, 500]);
    
    subplot(1,2,1);
    surf(U, V, Z_gauss, 'EdgeColor', 'none');
    title('Densité Copule Gaussienne (\rho = 0.7)');
    xlabel('U'); ylabel('V'); zlabel('Densité');
    colormap(gca, parula); colorbar;
    
    subplot(1,2,2);
    surf(U, V, min(Z_clayton, 10), 'EdgeColor', 'none'); % Clip pour l'affichage
    title('Densité Copule Clayton (\alpha = 2)');
    xlabel('U'); ylabel('V'); zlabel('Densité');
    colormap(gca, hot); colorbar;
    
    if save_fig
        saveas(fig, 'tp3_n2_ex2_copula3d.png');
    end
end
