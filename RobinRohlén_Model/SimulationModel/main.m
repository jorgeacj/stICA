%% Identificação da Resposta Mecânica de Unidades Motoras
% Código de processamento de sinais de ultrassom para identificação da
% resposta mecânica de unidades motoras por algoritmos de SVD e stICA.
%
% Pipeline:
%   1. Load simulation data
%   2. Vectorize 3-D data → 2-D matrix
%   3. SVD dimensionality reduction
%   4. Spatio-temporal ICA (stICA)
%   5. Post-processing: extract spatial maps & temporal activations
%   6. Visualization & ground-truth comparison

%% 1. Inicialização
clear all; close all; clc

%% 2. Leitura dos dados de simulação
load data_sim.mat
% Expected variables: Y (Nx x Ny x T), y_MAT (T x K), true_label_MAT (Nx x Ny x K)

y_MAT = S;
true_label_MAT = A;

[Nx, Ny, T] = size(Y);
fprintf('Data loaded: %d x %d spatial, %d frames\n', Nx, Ny, T);

% Number of MUs (from ground truth)
K = size(y_MAT, 2);
fprintf('Number of motor units (ground truth): %d\n', K);

%% 3. Visualização de um frame
figure(1)
imagesc(Y(:, :, floor(T * rand(1)) + 1));
title('Frame aleatório da simulação');
xlabel('Eixo lateral (mm)');
ylabel('Eixo de profundidade (mm)');
colormap hot;
colorbar;

%% 4. Vetorização espacial: Y(Nx, Ny, T) → Y_hat(Nx*Ny, T)
Y_hat = reshape(Y, Nx * Ny, T);
fprintf('Vectorized data: %d pixels x %d frames\n', size(Y_hat, 1), size(Y_hat, 2));

%% 5. SVD - Redução de dimensionalidade
% Use only k largest singular values for efficiency
k = min(K * 5, min(size(Y_hat)));  % Use 5*K components (generous margin)
fprintf('Computing SVD with k = %d components...\n', k);

[U, S, V] = svds(Y_hat, k);

% Relative reconstruction error
Y_approx = U * S * V';
err = norm(Y_hat - Y_approx, 'fro') / norm(Y_hat, 'fro');
fprintf('Relative reconstruction error (k=%d): %.6f\n', k, err);

%% 6. Visualização do espectro de valores singulares
figure(2)
singular_vals = diag(S);
subplot(1, 2, 1)
bar(singular_vals);
title('Valores Singulares');
xlabel('Componente');
ylabel('Valor Singular');

subplot(1, 2, 2)
bar(cumsum(singular_vals.^2) / sum(singular_vals.^2) * 100);
title('Variância Acumulada (%)');
xlabel('Componente');
ylabel('Variância Explicada (%)');
ylim([0 105]);

%% 7. Preparação dos dados para stICA
% PCA-reduced temporal signals: V_reduced = S * V' has dimensions (k x T)
V_reduced = S * V';
fprintf('PCA-reduced data for stICA: %d components x %d samples\n', size(V_reduced, 1), size(V_reduced, 2));

% Center and whiten the reduced data
[V_centered, mu_v] = centerRows(V_reduced);
[V_whitened, T_w] = whitenRows(V_centered);

%% 8. Aplicação do stICA
L = 5;          % Filter length (odd number, short for initial test)
numiter = 200;  % Maximum iterations per component
type = 'kurtosis';  % 'kurtosis' or 'negentropy'

fprintf('Running stICA (type=%s, L=%d, numiter=%d)...\n', type, L, numiter);
[y_ica, W_ica] = stfica1(V_whitened, L, numiter, type, 1);
fprintf('stICA complete. Extracted %d components.\n', size(y_ica, 1));

%% 9. Pós-processamento: Extração de mapas espaciais
% Back-project to pixel space: A_spatial = U * pinv(y_ica * pinv(Y_hat))
% Simplified: project the spatial modes through the ICA unmixing
% The mixing matrix in PCA space: columns of inv(W_ica_spatial) ≈ pinv(y_ica) * V_reduced
% For spatial maps, compute correlation between each pixel and each IC temporal waveform.

n_components = size(y_ica, 1);
A_spatial = zeros(Nx, Ny, n_components);

% Compute spatial maps via correlation of each pixel's time series with IC waveforms
Y_hat_centered = Y_hat - mean(Y_hat, 2);
for comp = 1:n_components
    ic_signal = y_ica(comp, :);
    ic_signal = ic_signal - mean(ic_signal);
    ic_norm = norm(ic_signal);
    if ic_norm > 0
        % Correlation map
        corr_map = (Y_hat_centered * ic_signal') / (ic_norm * T);
        A_spatial(:, :, comp) = reshape(corr_map, Nx, Ny);
    end
end

%% 10. Detecção de picos (firing times)
% Simple peak detection on temporal activations
firing_times = cell(1, n_components);
for comp = 1:n_components
    ic_signal = y_ica(comp, :);
    % Normalize
    ic_signal = ic_signal / max(abs(ic_signal));
    % Simple threshold-based peak detection
    threshold = 0.3;
    [pks, locs] = findpeaks(abs(ic_signal), 'MinPeakHeight', threshold, 'MinPeakDistance', 50);
    firing_times{comp} = locs;
end

%% 11. Comparação com Ground Truth
% Match extracted components to true MUs based on spatial correlation
fprintf('\n=== Ground Truth Comparison ===\n');

% Build spatial correlation matrix between extracted and true spatial maps
spatial_corr = zeros(n_components, K);
for i = 1:n_components
    map_i = A_spatial(:, :, i);
    map_i = map_i(:);
    for j = 1:K
        map_j = true_label_MAT(:, :, j);
        map_j = map_j(:);
        c = corrcoef(map_i, map_j);
        spatial_corr(i, j) = abs(c(1, 2));
    end
end

% Build temporal correlation matrix
temporal_corr = zeros(n_components, K);
for i = 1:n_components
    for j = 1:K
        c = corrcoef(y_ica(i, :)', y_MAT(:, j));
        temporal_corr(i, j) = abs(c(1, 2));
    end
end

% Find best match for each true MU
fprintf('%-12s %-12s %-18s %-18s\n', 'True MU', 'Best IC', 'Spatial Corr', 'Temporal Corr');
fprintf('%s\n', repmat('-', 1, 60));
for j = 1:K
    [best_spatial, best_ic_s] = max(spatial_corr(:, j));
    [best_temporal, best_ic_t] = max(temporal_corr(:, j));
    fprintf('MU %-9d IC %-8d %.4f            %.4f\n', j, best_ic_s, best_spatial, temporal_corr(best_ic_s, j));
end

%% 12. Visualização dos resultados
% Plot top K extracted components vs ground truth
n_show = min(K, n_components);

% Spatial maps comparison
figure(3)
for j = 1:n_show
    [~, best_ic] = max(spatial_corr(:, j));

    subplot(2, n_show, j)
    imagesc(true_label_MAT(:, :, j));
    title(sprintf('True MU %d', j));
    colormap hot; axis equal tight;

    subplot(2, n_show, n_show + j)
    imagesc(A_spatial(:, :, best_ic));
    title(sprintf('IC %d (r=%.2f)', best_ic, spatial_corr(best_ic, j)));
    colormap hot; axis equal tight;
end
sgtitle('Mapas Espaciais: Ground Truth (topo) vs stICA (baixo)');

% Temporal waveforms comparison
figure(4)
for j = 1:n_show
    [~, best_ic] = max(temporal_corr(:, j));

    subplot(n_show, 2, (j - 1) * 2 + 1)
    plot(y_MAT(:, j));
    title(sprintf('True MU %d', j));
    xlabel('Amostras'); ylabel('Velocidade');

    subplot(n_show, 2, (j - 1) * 2 + 2)
    plot(y_ica(best_ic, :));
    title(sprintf('IC %d (r=%.2f)', best_ic, temporal_corr(best_ic, j)));
    xlabel('Amostras'); ylabel('Amplitude');
end
sgtitle('Formas de Onda Temporais: Ground Truth (esq.) vs stICA (dir.)');

fprintf('\nProcessing complete.\n');