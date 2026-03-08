%% test_stICA_pipeline.m
% Unit tests for the stICA processing pipeline.
% Uses small synthetic data — no large .mat files needed.
% Run: matlab -batch "run('test_stICA_pipeline.m')"
%
% Each test prints PASSED or FAILED. The script errors if any test fails.

clear all; close all; clc
fprintf('=== stICA Pipeline Unit Tests ===\n\n');

nPassed = 0;
nFailed = 0;
failedTests = {};

%% Test 1: centerRows
try
    fprintf('Test 1: centerRows ... ');
    rng(42);
    Z = randn(5, 200) + repmat([3; -2; 7; 0.5; -1], 1, 200);
    [Zc, mu] = centerRows(Z);

    % Check zero-mean
    row_means = mean(Zc, 2);
    assert(all(abs(row_means) < 1e-10), 'Row means are not zero');

    % Check reconstruction
    Z_recon = Zc + repmat(mu, 1, size(Z, 2));
    assert(max(abs(Z(:) - Z_recon(:))) < 1e-10, 'Reconstruction failed');

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'centerRows';
end

%% Test 2: whitenRows
try
    fprintf('Test 2: whitenRows ... ');
    rng(42);
    % Create correlated data
    A = [1 0.5; 0.5 2];
    Z = A * randn(2, 1000);
    [Zc, ~] = centerRows(Z);
    [Zw, T_w] = whitenRows(Zc);

    % Check identity covariance
    C = cov(Zw');
    I2 = eye(size(C));
    max_dev = max(max(abs(C - I2)));
    assert(max_dev < 0.15, ...
        sprintf('Covariance not identity. Max deviation: %.4f', max_dev));

    % Check reconstruction (T_w is invertible)
    Z_recon = T_w \ Zw;
    assert(max(abs(Zc(:) - Z_recon(:))) < 1e-8, 'Reconstruction failed');

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'whitenRows';
end

%% Test 3: reshape vectorization
try
    fprintf('Test 3: reshape_vectorization ... ');
    rng(42);
    Nx = 8; Ny = 8; T = 100;
    Y = randn(Nx, Ny, T);

    % Manual loop (original approach)
    Y_loop = zeros(Nx * Ny, T);
    for i = 1:T
        col = 1;
        for j = 1:Ny
            Y_loop(col:col + Nx - 1, i) = Y(:, j, i);
            col = col + Nx;
        end
    end

    % reshape approach
    Y_reshape = reshape(Y, Nx * Ny, T);

    % They should be identical (MATLAB column-major matches column-by-column loop)
    assert(max(abs(Y_loop(:) - Y_reshape(:))) < 1e-15, 'Reshape does not match manual loop');

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'reshape_vectorization';
end

%% Test 4: SVD dimensionality reduction
try
    fprintf('Test 4: svds_reconstruction ... ');
    rng(42);
    % Create low-rank data (rank 3) with noise
    m = 50; n = 200;
    A_true = randn(m, 3);
    S_true = randn(3, n);
    X = A_true * S_true + 0.01 * randn(m, n);

    % Full SVD reconstruction with k=3 should capture almost all variance
    [U, S, V] = svds(X, 3);
    X_approx = U * S * V';
    rel_err = norm(X - X_approx, 'fro') / norm(X, 'fro');

    assert(rel_err < 0.05, sprintf('Reconstruction error too high: %.4f', rel_err));

    % With k=1 should have higher error
    [U1, S1, V1] = svds(X, 1);
    X_approx1 = U1 * S1 * V1';
    rel_err1 = norm(X - X_approx1, 'fro') / norm(X, 'fro');
    assert(rel_err1 > rel_err, 'k=1 error should be higher than k=3');

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'svds_reconstruction';
end

%% Test 5: stfica1 separation (kurtosis)
try
    fprintf('Test 5: stfica1_kurtosis ... ');
    rng(42);
    N = 2000;
    t = (1:N) / N;

    % Two independent sources: a sine and a sawtooth
    s1 = sin(2 * pi * 5 * t);
    s2 = sawtooth(2 * pi * 3 * t);
    S_src = [s1; s2];

    % Mix with known matrix
    A_mix = [0.7 0.3; 0.4 0.6];
    X = A_mix * S_src;

    % Center and whiten
    [Xc, ~] = centerRows(X);
    [Xw, ~] = whitenRows(Xc);

    % Apply stICA (L=1 reduces to standard ICA)
    [y_ica, ~] = stfica1(Xw, 1, 100, 'kurtosis', 0);

    % Check separation: each IC should correlate highly with exactly one source
    C = abs(corrcoef([y_ica; S_src]'));
    % Extract the cross-correlation block: IC vs Sources
    C_cross = C(1:2, 3:4);

    % Each row should have one high correlation
    max_corr = max(C_cross, [], 2);
    assert(all(max_corr > 0.85), ...
        sprintf('Source separation failed. Max correlations: [%.3f, %.3f]', max_corr(1), max_corr(2)));

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'stfica1_kurtosis';
end

%% Test 6: stfica1 separation (negentropy)
try
    fprintf('Test 6: stfica1_negentropy ... ');
    rng(42);
    N = 2000;
    t = (1:N) / N;

    % Two independent sources
    s1 = sin(2 * pi * 5 * t);
    s2 = sawtooth(2 * pi * 3 * t);
    S_src = [s1; s2];

    A_mix = [0.7 0.3; 0.4 0.6];
    X = A_mix * S_src;

    [Xc, ~] = centerRows(X);
    [Xw, ~] = whitenRows(Xc);

    % Apply stICA with negentropy
    [y_ica, ~] = stfica1(Xw, 1, 100, 'negentropy', 0);

    C = abs(corrcoef([y_ica; S_src]'));
    C_cross = C(1:2, 3:4);
    max_corr = max(C_cross, [], 2);
    assert(all(max_corr > 0.85), ...
        sprintf('Source separation failed. Max correlations: [%.3f, %.3f]', max_corr(1), max_corr(2)));

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'stfica1_negentropy';
end

%% Test 7: End-to-end pipeline (small synthetic data)
try
    fprintf('Test 7: pipeline_endtoend ... ');
    rng(42);

    % Create a small synthetic 3-D ultrasound-like dataset
    Nx = 10; Ny = 10; T = 500;
    K_true = 2;

    % Source 1: periodic bursts at position (3,3) with radius 2
    s1 = zeros(1, T);
    for p = 50:100:T
        idx = max(1, p-10):min(T, p+10);
        s1(idx) = sin(pi * (0:length(idx)-1) / length(idx));
    end

    % Source 2: periodic bursts at position (7,7) with radius 2
    s2 = zeros(1, T);
    for p = 80:120:T
        idx = max(1, p-10):min(T, p+10);
        s2(idx) = sin(pi * (0:length(idx)-1) / length(idx));
    end

    % Create spatial maps
    [xx, yy] = meshgrid(1:Ny, 1:Nx);
    map1 = exp(-((xx - 3).^2 + (yy - 3).^2) / (2 * 2^2));
    map2 = exp(-((xx - 7).^2 + (yy - 7).^2) / (2 * 2^2));

    % Build 3-D data: Y(x,y,t) = sum_k map_k(x,y) * s_k(t)
    Y_test = zeros(Nx, Ny, T);
    for t_idx = 1:T
        Y_test(:, :, t_idx) = map1 * s1(t_idx) + map2 * s2(t_idx);
    end
    % Add small noise
    Y_test = Y_test + 0.01 * randn(Nx, Ny, T);

    % Pipeline: vectorize
    Y_hat = reshape(Y_test, Nx * Ny, T);

    % SVD reduction
    k = 5;
    [U, S_svd, V] = svds(Y_hat, k);
    V_reduced = S_svd * V';

    % Center and whiten
    [Vc, ~] = centerRows(V_reduced);
    [Vw, ~] = whitenRows(Vc);

    % stICA (L=1 for this simple case)
    [y_ica, W_ica] = stfica1(Vw, 1, 100, 'kurtosis', 0);

    % Extract spatial maps via correlation
    Y_hat_c = Y_hat - mean(Y_hat, 2);
    A_spatial = zeros(Nx, Ny, size(y_ica, 1));
    for comp = 1:size(y_ica, 1)
        ic_sig = y_ica(comp, :) - mean(y_ica(comp, :));
        ic_n = norm(ic_sig);
        if ic_n > 0
            corr_map = (Y_hat_c * ic_sig') / (ic_n * T);
            A_spatial(:, :, comp) = reshape(corr_map, Nx, Ny);
        end
    end

    % Check that at least one IC correlates well with each true source
    maps_true = cat(3, map1, map2);
    srcs_true = [s1; s2];
    found = false(1, K_true);

    for j = 1:K_true
        for i = 1:size(y_ica, 1)
            c_spatial = corrcoef(A_spatial(:,:,i), maps_true(:,:,j));
            c_temporal = corrcoef(y_ica(i,:)', srcs_true(j,:)');
            if abs(c_spatial(1,2)) > 0.7 && abs(c_temporal(1,2)) > 0.7
                found(j) = true;
                break;
            end
        end
    end

    assert(all(found), ...
        sprintf('End-to-end failed: only found %d/%d sources', sum(found), K_true));

    fprintf('PASSED\n');
    nPassed = nPassed + 1;
catch ME
    fprintf('FAILED: %s\n', ME.message);
    nFailed = nFailed + 1;
    failedTests{end+1} = 'pipeline_endtoend';
end

%% Summary
fprintf('\n=== Results: %d PASSED, %d FAILED ===\n', nPassed, nFailed);
if nFailed > 0
    fprintf('Failed tests: %s\n', strjoin(failedTests, ', '));
    error('test_stICA_pipeline:failed', '%d test(s) failed.', nFailed);
else
    fprintf('All tests passed!\n');
end
