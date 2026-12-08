% rf_baseline.m  Random-forest RUL baseline on C-MAPSS FD001, in MATLAB.
%
% Same recipe as the Python pipeline: drop constant sensors, z-score, trailing
% 30-cycle movmean / movstd features, RUL capped at 125, random-forest regression.
% Uses TreeBagger when the Statistics and Machine Learning Toolbox is present;
% otherwise a random forest implemented here in base MATLAB (bootstrap rows,
% random feature subsets, variance-reduction splits found with cumulative sums).
%
% Run from the repo root:   matlab -batch "run('matlab/rf_baseline.m')"

rng(42);
here = fileparts(mfilename('fullpath'));
raw  = fullfile(here, '..', 'data', 'raw');
W = 30; CAP = 125; NTREES = 100;

names = [{'unit','cycle','op1','op2','op3'}, compose('s%d', 1:21)];
tr = readmatrix(fullfile(raw, 'train_FD001.txt'), 'FileType', 'text');  tr = tr(:, 1:26);
te = readmatrix(fullfile(raw, 'test_FD001.txt'),  'FileType', 'text');  te = te(:, 1:26);
yTest = readmatrix(fullfile(raw, 'RUL_FD001.txt'), 'FileType', 'text');

% ---- keep sensors that vary (at least 3 distinct values)
S = tr(:, 6:26);
keep = false(1, 21);
for j = 1:21, keep(j) = numel(unique(S(:, j))) >= 3; end
sensorIdx = find(keep) + 5;
fprintf('useful sensors: %s\n', strjoin(names(sensorIdx), ' '));
mu = mean(tr(:, sensorIdx));  sd = std(tr(:, sensorIdx));

% ---- RUL target
units = tr(:, 1);
lastCycle = accumarray(units, tr(:, 2), [], @max);
rul = min(lastCycle(units) - tr(:, 2), CAP);

tic;
Xtr = makeFeatures(tr, sensorIdx, mu, sd, W);
Xte = makeFeatures(te, sensorIdx, mu, sd, W);
fprintf('feature extraction (movmean/movstd): %.3f s for %d rows\n', toc, size(Xtr, 1) + size(Xte, 1));

[~, lastIdx] = unique(te(:, 1), 'last');   % last cycle of each test engine
XteLast = Xte(lastIdx, :);
yTest = min(yTest, CAP);
mtry = ceil(size(Xtr, 2) / 3);

tic;
if license('test', 'Statistics_Toolbox') && exist('TreeBagger', 'file')
    method = 'TreeBagger';
    mdl = TreeBagger(NTREES, Xtr, rul, 'Method', 'regression', 'MinLeafSize', 5, ...
                     'NumPredictorsToSample', mtry);
    pred = predict(mdl, XteLast);
else
    method = 'base-MATLAB random forest';
    forest = fitForest(Xtr, rul, NTREES, 12, 5, mtry);
    pred = predictForest(forest, XteLast);
end
fprintf('%s: %d trees trained in %.1f s\n', method, NTREES, toc);

pred = max(pred, 0);
d = pred - yTest;
rmse  = sqrt(mean(d .^ 2));
score = sum((d < 0) .* (exp(-d / 13) - 1) + (d >= 0) .* (exp(d / 10) - 1));
fprintf('MATLAB %s FD001 test RMSE: %.2f cycles, NASA score: %.0f\n', method, rmse, score);

outDir = fullfile(here, '..', 'results', 'FD001');
if ~exist(outDir, 'dir'), mkdir(outDir); end
fid = fopen(fullfile(outDir, 'matlab_rf.txt'), 'w');
fprintf(fid, 'MATLAB %s (%d trees) FD001 test RMSE %.2f, NASA score %.0f\n', method, NTREES, rmse, score);
fclose(fid);

[~, order] = sort(yTest);
f = figure('Visible', 'off', 'Position', [100 100 900 350]);
plot(yTest(order), 'k-', 'LineWidth', 2); hold on;
plot(pred(order), 'o', 'MarkerSize', 4);
yline(30, 'r--');
xlabel('test engine (sorted by true RUL)'); ylabel('RUL (cycles)');
legend('true RUL (capped 125)', 'MATLAB random forest', 'alert threshold', 'Location', 'northwest');
title(sprintf('MATLAB random forest, FD001 (RMSE %.2f)', rmse));
exportgraphics(f, fullfile(outDir, 'matlab_rf_predictions.png'));


% ============================================================== functions
function X = makeFeatures(M, sensorIdx, mu, sd, W)
    % trailing-window movmean / movstd per engine, plus the current value
    Z = (M(:, sensorIdx) - mu) ./ sd;
    X = zeros(size(Z, 1), 3 * numel(sensorIdx));
    for u = unique(M(:, 1))'
        r = M(:, 1) == u;
        z = Z(r, :);
        X(r, :) = [movmean(z, [W-1 0]), movstd(z, [W-1 0]), z];
    end
end

function forest = fitForest(X, y, nTrees, maxDepth, minLeaf, mtry)
    n = size(X, 1);
    forest = cell(nTrees, 1);
    for t = 1:nTrees
        boot = randi(n, n, 1);
        forest{t} = fitTree(X(boot, :), y(boot), maxDepth, minLeaf, mtry);
    end
end

function T = fitTree(X, y, maxDepth, minLeaf, mtry)
    % Array-based regression tree. Node k: feat(k) = 0 for a leaf.
    maxNodes = 2 ^ (maxDepth + 1);
    feat = zeros(maxNodes, 1); thr = zeros(maxNodes, 1);
    left = zeros(maxNodes, 1); right = zeros(maxNodes, 1); val = zeros(maxNodes, 1);
    p = size(X, 2);
    stack = {1:size(X, 1)}; depthStack = 0; nodeStack = 1; nNodes = 1;
    while ~isempty(stack)
        idx = stack{end}; depth = depthStack(end); node = nodeStack(end);
        stack(end) = []; depthStack(end) = []; nodeStack(end) = [];
        yi = y(idx);
        val(node) = mean(yi);
        m = numel(idx);
        if depth >= maxDepth || m < 2 * minLeaf || all(yi == yi(1)), continue; end
        bestSse = inf; bestF = 0; bestT = 0;
        for f = randperm(p, mtry)
            [xs, ord] = sort(X(idx, f));
            ys = yi(ord);
            cs = cumsum(ys); cs2 = cumsum(ys .^ 2);
            k = (minLeaf:m - minLeaf)';
            ok = xs(k) < xs(k + 1);           % only split between distinct values
            if ~any(ok), continue; end
            k = k(ok);
            sse = (cs2(k) - cs(k) .^ 2 ./ k) + ...
                  ((cs2(m) - cs2(k)) - (cs(m) - cs(k)) .^ 2 ./ (m - k));
            [s, j] = min(sse);
            if s < bestSse
                bestSse = s; bestF = f; bestT = (xs(k(j)) + xs(k(j) + 1)) / 2;
            end
        end
        if bestF == 0, continue; end
        goLeft = X(idx, bestF) <= bestT;
        feat(node) = bestF; thr(node) = bestT;
        left(node) = nNodes + 1; right(node) = nNodes + 2; nNodes = nNodes + 2;
        stack{end + 1} = idx(goLeft);  depthStack(end + 1) = depth + 1; nodeStack(end + 1) = left(node);
        stack{end + 1} = idx(~goLeft); depthStack(end + 1) = depth + 1; nodeStack(end + 1) = right(node);
    end
    T = struct('feat', feat(1:nNodes), 'thr', thr(1:nNodes), 'left', left(1:nNodes), ...
               'right', right(1:nNodes), 'val', val(1:nNodes));
end

function p = predictForest(forest, X)
    p = zeros(size(X, 1), 1);
    rows = (1:size(X, 1))';
    for t = 1:numel(forest)
        T = forest{t};
        node = ones(size(X, 1), 1);
        active = T.feat(node) > 0;
        while any(active)
            a = find(active);
            f = T.feat(node(a));
            goLeft = X(sub2ind(size(X), rows(a), f)) <= T.thr(node(a));
            node(a(goLeft)) = T.left(node(a(goLeft)));
            node(a(~goLeft)) = T.right(node(a(~goLeft)));
            active = T.feat(node) > 0;
        end
        p = p + T.val(node);
    end
    p = p / numel(forest);
end
