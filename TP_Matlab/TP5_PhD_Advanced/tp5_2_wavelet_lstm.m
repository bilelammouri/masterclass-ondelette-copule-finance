% ================================================================
% TP5_PhD_Advanced/tp5_2_wavelet_lstm.m
% NIVEAU Ph.D. — Module 2 : Wavelet-LSTM (Deep Learning)
% ================================================================

function tp5_2_wavelet_lstm(save_all)
    if nargin < 1, save_all = false; end
    addpath('../utils');
    
    fprintf('\n================================================================\n');
    fprintf('  [TP5 - Mod 2] Wavelet-LSTM (Deep Learning)\n');
    fprintf('================================================================\n');

    % Vérification de la Toolbox
    v = ver;
    if ~any(strcmp({v.Name}, 'Deep Learning Toolbox'))
        fprintf('  [ERREUR] Deep Learning Toolbox non installée.\n');
        return;
    end

    fprintf('  Chargement des données...\n');
    [data, ~, ~] = data_loader('sp500_gold');
    r_sp500 = data(:, 1);
    
    % Cible binaire
    target = (r_sp500 > 0);
    
    % Extraction des features avec MODWT
    fprintf('  Décomposition MODWT...\n');
    level = 4;
    wt = modwt(r_sp500, 'sym4', level);
    
    % Features (D1 à D4)
    features = wt(1:4, :)'; % N x 4
    
    % Préparation des séquences pour le LSTM
    time_steps = 10;
    n_samples = size(features, 1) - time_steps;
    
    X = cell(n_samples, 1);
    Y = categorical(zeros(n_samples, 1));
    
    for i = 1:n_samples
        % MATLAB LSTM demande une matrice (Features x TimeSteps) par séquence
        X{i} = features(i:i+time_steps-1, :)'; 
        Y(i) = categorical(target(i + time_steps));
    end
    
    split = floor(0.8 * n_samples);
    XTrain = X(1:split);
    YTrain = Y(1:split);
    XTest = X(split+1:end);
    YTest = Y(split+1:end);
    
    fprintf('  Set d''entraînement : %d séquences\n', split);
    
    % Architecture du réseau
    numFeatures = 4;
    numHiddenUnits = 32;
    numClasses = 2;
    
    layers = [ ...
        sequenceInputLayer(numFeatures)
        lstmLayer(numHiddenUnits, 'OutputMode', 'last')
        dropoutLayer(0.2)
        fullyConnectedLayer(16)
        reluLayer
        fullyConnectedLayer(numClasses)
        softmaxLayer
        classificationLayer];
        
    options = trainingOptions('adam', ...
        'MaxEpochs', 10, ... % Faible pour la démo
        'MiniBatchSize', 32, ...
        'ValidationData', {XTest, YTest}, ...
        'Plots', 'training-progress', ...
        'Verbose', 0);
        
    fprintf('  Entraînement du modèle LSTM (ouverture de l''interface graphique)...\n');
    net = trainNetwork(XTrain, YTrain, layers, options);
    
    % Évaluation
    YPred = classify(net, XTest);
    accuracy = sum(YPred == YTest) / numel(YTest);
    fprintf('\n  Précision sur le Test Set : %.2f%%\n', accuracy * 100);

    fprintf('\n================================================================\n');
end
