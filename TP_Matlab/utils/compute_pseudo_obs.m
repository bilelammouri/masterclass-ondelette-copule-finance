% ================================================================
% utils/compute_pseudo_obs.m
% Transforme les rendements en pseudo-observations (rangs)
% ================================================================

function U = compute_pseudo_obs(data)
    % COMPUTE_PSEUDO_OBS Calcule les rangs empiriques u_i = rang(x_i) / (n+1)
    %
    % Input:
    %   data : Matrice (N x D) de rendements
    % Output:
    %   U    : Matrice (N x D) de pseudo-observations dans (0, 1)
    
    [n, d] = size(data);
    U = zeros(n, d);
    
    for i = 1:d
        % tiedrank gère les égalités (ex-aequo) de manière équivalente 
        % à la méthode 'average' de pandas en Python.
        ranks = tiedrank(data(:, i));
        U(:, i) = ranks / (n + 1);
    end
    
    % S'assure que les valeurs sont strictement dans (0, 1) pour 
    % éviter les infinis lors des transformations qnorm ou log.
    U = max(min(U, 1 - 1e-9), 1e-9);
end
