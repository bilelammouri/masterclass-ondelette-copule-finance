% ================================================================
% TP1_ondelettes/tp1_niveau1_basic.m
% NIVEAU 1 — BASIC : Décomposition DWT sur signal synthétique
%
% Objectifs pédagogiques :
%   1. Comprendre la limitation de la transformée de Fourier
%   2. Effectuer une décomposition en ondelettes discrète (DWT)
%   3. Reconstruire le signal (MRA)
%   4. Comparer les familles d'ondelettes (Daubechies vs Haar)
% ================================================================

function tp1_niveau1_basic(save_all)
    if nargin < 1, save_all = false; end
    
    % Assure l'accès au module utils
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  TP1 ONDELETTES — NIVEAU 1 : DWT (Signal Synthétique)\n');
    fprintf('================================================================\n');

    fprintf('\n>>> EXERCICE 1 : Analyse de Fourier vs Ondelettes\n');
    ex1_fourier_vs_wavelets(save_all);

    fprintf('\n>>> EXERCICE 2 : DWT et Reconstruction (MRA)\n');
    ex2_dwt_mra(save_all);

    fprintf('\n>>> EXERCICE 3 : Comparaison des familles d''ondelettes\n');
    ex3_compare_wavelets(save_all);

    fprintf('\n================================================================\n');
    fprintf('  TP1 NIVEAU 1 TERMINÉ\n');
    fprintf('================================================================\n');
end

% -------------------------------------------------------------
% EXERCICE 1 : Fourier vs Ondelettes
% -------------------------------------------------------------
function ex1_fourier_vs_wavelets(save_fig)
    [~, signal, comp] = data_loader('synthetic_basic');
    n = length(signal);
    t = (1:n)';
    
    % Transformée de Fourier rapide (FFT)
    fft_res = fft(signal);
    freqs = (0:n/2-1) * (1/n); % Fréquences normalisées
    magnitudes = abs(fft_res(1:n/2));
    
    fig = figure('Name', 'Fourier vs Signal Temporel', 'Position', [100, 100, 1200, 600]);
    
    subplot(2,1,1);
    plot(t, signal, 'k', 'LineWidth', 1);
    title('Signal Temporel Original (t)');
    xlabel('Temps'); ylabel('Amplitude');
    grid on;
    
    subplot(2,1,2);
    plot(freqs, magnitudes, 'r', 'LineWidth', 1.5);
    title('Spectre de Fourier (Amplitude vs Fréquence)');
    xlabel('Fréquence normalisée'); ylabel('Magnitude');
    grid on;
    xlim([0, 0.1]);
    
    if save_fig
        saveas(fig, 'tp1_n1_ex1_fourier.png');
        fprintf('  Figure sauvée : tp1_n1_ex1_fourier.png\n');
    end
end

% -------------------------------------------------------------
% EXERCICE 2 : DWT et MRA
% -------------------------------------------------------------
function ex2_dwt_mra(save_fig)
    [~, signal, ~] = data_loader('synthetic_basic');
    wavelet_name = 'sym4';
    level = 4;
    
    % Décomposition DWT
    [c, l] = wavedec(signal, level, wavelet_name);
    
    % Approximation A4
    a4 = wrcoef('a', c, l, wavelet_name, level);
    
    % Détails D1 à D4
    d = zeros(length(signal), level);
    for i = 1:level
        d(:, i) = wrcoef('d', c, l, wavelet_name, i);
    end
    
    % Reconstruction
    signal_rec = waverec(c, l, wavelet_name);
    mse = mean((signal - signal_rec').^2);
    fprintf('  Erreur de reconstruction (MSE) = %e\n', mse);
    
    fig = figure('Name', 'Décomposition DWT', 'Position', [150, 150, 1200, 800]);
    
    subplot(level+2, 1, 1);
    plot(signal, 'k');
    title('Signal Original'); axis tight;
    
    subplot(level+2, 1, 2);
    plot(a4, 'm');
    title('Approximation A4 (Tendance lente)'); axis tight;
    
    colors = lines(level);
    for i = 1:level
        subplot(level+2, 1, i+2);
        plot(d(:, level-i+1), 'Color', colors(i,:));
        title(sprintf('Détail D%d', level-i+1)); axis tight;
    end
    
    if save_fig
        saveas(fig, 'tp1_n1_ex2_mra.png');
        fprintf('  Figure sauvée : tp1_n1_ex2_mra.png\n');
    end
end

% -------------------------------------------------------------
% EXERCICE 3 : Comparaison des familles
% -------------------------------------------------------------
function ex3_compare_wavelets(save_fig)
    % Signal avec flash crash
    n = 1024;
    t = linspace(0, 1, n)';
    signal = 0.5 * sin(2 * pi * 5 * t) + 0.1 * randn(n, 1);
    idx = n / 2;
    signal(idx:idx+5) = -3;
    
    level = 3;
    [c_db, l_db] = wavedec(signal, level, 'db4');
    d3_db = wrcoef('d', c_db, l_db, 'db4', 3);
    
    [c_haar, l_haar] = wavedec(signal, level, 'haar');
    d3_haar = wrcoef('d', c_haar, l_haar, 'haar', 3);
    
    fig = figure('Name', 'Haar vs Daubechies', 'Position', [200, 200, 1000, 800]);
    
    subplot(3,1,1);
    plot(t, signal, 'k');
    title('Signal Original (avec Choc)');
    
    subplot(3,1,2);
    plot(t, d3_haar, 'r');
    title('Détail D3 - Haar (Idéal pour les chocs brutaux)');
    
    subplot(3,1,3);
    plot(t, d3_db, 'b');
    title('Détail D3 - Daubechies 4 (Oscillations parasites)');
    
    if save_fig
        saveas(fig, 'tp1_n1_ex3_families.png');
    end
end
