function [y, W] = stfica1(v, L, numiter, type, verbose)
% STFICA1  Spatio-temporal FastICA via deflation.
%
% Syntax:
%   [y, W] = stfica1(v, L, numiter)
%   [y, W] = stfica1(v, L, numiter, type)
%   [y, W] = stfica1(v, L, numiter, type, verbose)
%
% Inputs:
%   v        - (m x N) whitened/centered data matrix (m channels, N samples)
%   L        - filter length (will be forced to odd)
%   numiter  - maximum number of iterations per component
%   type     - nonlinearity: 'kurtosis' (default) or 'negentropy'
%   verbose  - 0 = silent (default), 1 = print convergence info
%
% Outputs:
%   y  - (m x N) extracted independent components
%   W  - (m*L x m) demixing filter matrix
%
% Reference:
%   Hyvärinen, A. (1999). "Fast and robust fixed-point algorithms for
%   independent component analysis." IEEE Trans. Neural Networks, 10(3).
%
%   Adapted for spatio-temporal filtering as in:
%   Rohlén et al. (2020). IEEE Access, 8, 50299-50311.

% --- Parse inputs ---
if nargin < 4 || isempty(type)
    type = 'kurtosis';
end
if nargin < 5 || isempty(verbose)
    verbose = 0;
end

% Select nonlinearity
if strncmpi(type, 'kurtosis', 1)
    useKurtosis = true;
elseif strncmpi(type, 'negentropy', 1)
    useKurtosis = false;
else
    error('stfica1:badType', 'Unsupported type ''%s''. Use ''kurtosis'' or ''negentropy''.', type);
end

% --- Constants ---
TOL = 1e-4;  % Convergence tolerance

% Force L to be odd
L = L + rem((L + 1), 2);

[m, N] = size(v);

% Initialize demixing matrix W: each column is a delta filter for channel i
W = kron(eye(m), [zeros((L - 1) / 2, 1); 1; zeros((L - 1) / 2, 1)]);

% Build delay-embedded (Toeplitz) observation matrix V: (m*L x N)
V = zeros(m * L, N);
for i = 1:m
    V((i - 1) * L + 1 : i * L, :) = toeplitz([v(i, 1); zeros(L - 1, 1)], v(i, :));
end

% --- Deflation loop: extract one component at a time ---
y = zeros(m, N);
for i = 1:m
    Wold = zeros(m * L, 1);
    k = 0;
    y(i, :) = W(:, i)' * V;
    crit = 1;

    if verbose
        fprintf('Component %d/%d: ', i, m);
    end

    while crit && (k < numiter)
        Wold = W(:, i);
        k = k + 1;

        % Nonlinearity
        if useKurtosis
            f  = y(i, :)' .^ 3;              % f(y) = y^3
            fp = 3 * sum(y(i, :) .^ 2);      % E[f'(y)] * N  (sum, not mean, matches update)
        else
            ex = exp(-0.5 * y(i, :)' .^ 2);
            f  = y(i, :)' .* ex;              % f(y) = y*exp(-y^2/2)
            fp = sum((1 - y(i, :) .^ 2) .* exp(-0.5 * y(i, :) .^ 2));
        end

        % Fixed-point update
        W(:, i) = V * f - fp * W(:, i);

        % Orthogonalize against previous components
        W(:, i) = orthW(W(:, 1:i), m, L, 10);

        % Update output
        y(i, :) = W(:, i)' * V;

        % Check convergence
        delta = abs(abs(W(:, i)' * Wold) - 1);
        crit = (delta > TOL);

        if verbose
            fprintf('.');
        end
    end

    if verbose
        if ~crit
            fprintf(' converged at iter %d (delta=%.2e)\n', k, delta);
        else
            fprintf(' NOT converged after %d iters (delta=%.2e)\n', numiter, delta);
        end
    end
end

end
