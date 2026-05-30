% ================================================================
% check_toolboxes.m
% Vérifie la présence des Toolboxes MATLAB nécessaires pour les TP
% ================================================================

function check_toolboxes()
    fprintf('\n=== Vérification des Toolboxes MATLAB ===\n');
    
    required_toolboxes = {
        'Statistics and Machine Learning Toolbox', 
        'Wavelet Toolbox', 
        'Econometrics Toolbox'
    };
    
    v = ver;
    installed_toolboxes = {v.Name};
    
    all_ok = true;
    for i = 1:length(required_toolboxes)
        tb = required_toolboxes{i};
        if any(strcmp(installed_toolboxes, tb))
            fprintf('  [OK] %s\n', tb);
        else
            fprintf('  [MANQUANT] %s\n', tb);
            all_ok = false;
        end
    end
    
    fprintf('-----------------------------------------\n');
    if all_ok
        fprintf('Toutes les Toolboxes requises sont installées.\n\n');
    else
        fprintf('ATTENTION : Certaines toolboxes sont manquantes.\n');
        fprintf('Certains scripts pourraient ne pas fonctionner correctement.\n\n');
    end
end
