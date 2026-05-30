% ================================================================
% utils/data_loader.m
% Module de téléchargement de données et génération de signaux
% ================================================================

function [data, dates, names] = data_loader(dataset_name, start_date, end_date)
    % DATA_LOADER Télécharge ou génère des données pour les TPs
    %
    % datasets:
    %   - "synthetic_basic": Signal synthétique simple
    %   - "sp500_gold": S&P500 et Gold (Simulés ou via webread)
    
    if nargin < 2
        start_date = '2010-01-01';
    end
    if nargin < 3
        end_date = datestr(now, 'yyyy-mm-dd');
    end

    fprintf('\n[Chargement des données] %s\n', dataset_name);
    
    switch dataset_name
        case 'synthetic_basic'
            % Génération d'un signal avec 3 fréquences
            fs = 1;
            n = 1024;
            t = linspace(0, n/fs, n)';
            low = 0.8 * sin(2 * pi * 0.05 * t);
            mid = 0.5 * sin(2 * pi * 0.20 * t);
            high = 0.3 * sin(2 * pi * 0.80 * t);
            noise = 0.1 * randn(n, 1);
            
            data = low + mid + high + noise;
            dates = (1:n)';
            names = {'Synthetic_Signal'};
            
        case 'synthetic_coupled'
            % Génération de deux signaux couplés (pour WTC)
            n = 512;
            t = linspace(0, 10, n)';
            y1 = sin(2 * pi * 1.5 * t) + sin(2 * pi * 3.0 * t) + 0.5 * randn(n, 1);
            y2 = sin(2 * pi * 1.5 * t - pi/4) + cos(2 * pi * 3.0 * t) + 0.5 * randn(n, 1);
            data = [y1, y2];
            dates = t;
            names = {'Signal1', 'Signal2'};

        case 'sp500_gold'
            % Pour éviter la dépendance stricte à des API externes complexes
            % dans ce cadre pédagogique MATLAB, on simule des log-rendements 
            % réalistes avec une corrélation dynamique typique, ou on tente
            % de charger un fichier CSV local s'il existe.
            
            % Vérifie si un fichier CSV existe localement
            if exist('sp500_gold.csv', 'file')
                T = readtable('sp500_gold.csv');
                dates = T.Date;
                data = [T.r_SP500, T.r_Gold];
                names = {'r_SP500', 'r_Gold'};
                fprintf('  Données chargées depuis le fichier local.\n');
            else
                fprintf('  Simulation de log-rendements réalistes (SP500 & Gold)...\n');
                % Simulation d'une période de 3000 jours
                n = 3000;
                dates = (today-n+1:today)';
                
                % Matrice de covariance basique
                cov_mat = [0.00015, -0.00002; -0.00002, 0.00012];
                data = mvnrnd([0.0002, 0.0001], cov_mat, n);
                
                % Ajout de quelques chocs (queues épaisses)
                chocs = rand(n, 2) > 0.98;
                data(chocs(:,1), 1) = data(chocs(:,1), 1) - 0.05 * rand(sum(chocs(:,1)), 1);
                data(chocs(:,2), 2) = data(chocs(:,2), 2) + 0.04 * rand(sum(chocs(:,2)), 1);
                
                names = {'r_SP500', 'r_Gold'};
            end
            
        otherwise
            error('Dataset non reconnu: %s', dataset_name);
    end
end
