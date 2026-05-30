% ================================================================
% TP5_PhD_Advanced/tp5_4_pwc_multivariee.m
% NIVEAU Ph.D. — Module 4 : Partial Wavelet Coherence (PWC) Multivariée
% ================================================================

function tp5_4_pwc_multivariee(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  [TP5 - Mod 4] Partial Wavelet Coherence (PWC) Multivariée\n');
    fprintf('================================================================\n');

    fprintf('  Simulation pédagogique : Cohérence(Y, X1 | X2)...\n');
    
    % Génération de 3 signaux : Y dépend de X1 et X2, X1 dépend de X2
    n = 1000;
    fs = 1;
    t = (1:n)';
    
    % X2 est le facteur commun (basse fréquence)
    X2 = sin(2*pi*0.02*t) + 0.1*randn(n, 1);
    
    % X1 est corrélé à X2 + sa dynamique propre (haute fréquence)
    X1 = 0.8*X2 + sin(2*pi*0.1*t) + 0.1*randn(n, 1);
    
    % Y dépend de X1 mais la vraie cause est X2
    Y = 0.5*X1 + 0.9*X2 + 0.1*randn(n, 1);
    
    fprintf('  Calcul de WTC_YX1, WTC_YX2, WTC_X1X2...\n');
    
    % On extrait uniquement la magnitude au carré (R2) de wcoherence
    [~, R2_YX1, period, ~] = wcoherence(Y, X1, fs);
    [~, R2_YX2, ~, ~]      = wcoherence(Y, X2, fs);
    [~, R2_X1X2, ~, ~]     = wcoherence(X1, X2, fs);
    
    % Calcul de la PWC : R2(Y, X1 | X2)
    num = (sqrt(R2_YX1) - sqrt(R2_YX2).*sqrt(R2_X1X2)).^2;
    den = (1 - R2_YX2) .* (1 - R2_X1X2);
    den(den < 1e-5) = 1e-5; % Éviter la division par zéro
    
    PWC = num ./ den;
    PWC(PWC > 1) = 1;
    PWC(PWC < 0) = 0;
    
    % Visualisation comparative
    fig = figure('Name', 'Partial Wavelet Coherence', 'Position', [100, 100, 1200, 500]);
    
    % R2 Y-X1 Apparent
    subplot(1, 2, 1);
    imagesc(t, log2(period), R2_YX1);
    colormap(gca, jet); colorbar;
    set(gca, 'YDir', 'reverse');
    title('WTC Apparente (Y vs X1)');
    xlabel('Temps'); ylabel('Période (log2)');
    
    % PWC Y-X1 | X2 Nette
    subplot(1, 2, 2);
    imagesc(t, log2(period), PWC);
    colormap(gca, jet); colorbar;
    set(gca, 'YDir', 'reverse');
    title('PWC Nette (Y vs X1 | X2)');
    xlabel('Temps'); ylabel('Période (log2)');
    
    if save_all
        saveas(fig, 'tp5_4_pwc.png');
        fprintf('  Figure sauvée : tp5_4_pwc.png\n');
    end

    fprintf('\n================================================================\n');
end
