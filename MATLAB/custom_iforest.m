function out = custom_iforest(X, iscat, NumTrees, NumObservationsPerTree, ContaminationFraction)
%CUSTOM_IFOREST Modified isolation forest 
%
%   out = custom_iforest(X)
%   out = custom_iforest(X, iscat, NumTrees, NumObservationsPerTree, ContaminationFraction)
%
% Inputs:
%   X                         N-by-D numeric matrix.
%   iscat                     1-by-D logical vector. true means categorical.
%   NumTrees                  Number of isolation trees. Default: 100.
%   NumObservationsPerTree    Observations drawn without replacement per tree.
%                             Default: min(size(X,1),256).
%   ContaminationFraction     Fraction of anomalies. Default: 0.05.
%
% Output struct fields:
%   out.forest
%   out.obj
%   out.isAnomaly
%   out.scores


    if nargin < 2 || isempty(iscat)
        iscat = false(1, size(X, 2));
    end
    if nargin < 3 || isempty(NumTrees)
        NumTrees = 100;
    end
    if nargin < 4 || isempty(NumObservationsPerTree)
        NumObservationsPerTree = min(size(X, 1), 256);
    end
    if nargin < 5 || isempty(ContaminationFraction)
        ContaminationFraction = 0.05;
    end

    N = size(X, 1);
    D = size(X, 2);

    iscat = logical(iscat(:))';
    if numel(iscat) ~= D
        error('iscat must be a logical vector with one entry per predictor.');
    end

    numdraw = min(N, NumObservationsPerTree);

    % Remove constant variables
    badvars = false(1, D);
    for d = 1:D
        col = X(:, d);
        if all(isnan(col))
            badvars(d) = true;
        else
            mn = min(col, [], 'omitnan');
            mx = max(col, [], 'omitnan');
            badvars(d) = (mn == mx);
        end
    end

    if any(badvars)
        X = X(:, ~badvars);
        iscat = iscat(~badvars);
        N = size(X, 1);
        D = size(X, 2);
        numdraw = min(N, NumObservationsPerTree);
    end

    % Levels for categorical variables.
    vrange = cell(1, D);
    for d = 1:D
        if iscat(d)
            unique_vals = unique(X(:, d));
            unique_vals = unique_vals(~isnan(unique_vals));
            vrange{d} = unique_vals(:)';
            if numel(vrange{d}) > 64
                warning('Categorical variable %d has more than 64 levels. This may reduce effectiveness.', d);
                break;
            end
        else
            vrange{d} = [];
        end
    end

    % Generate trees.
    forest = cell(NumTrees, 1);
    hasnan = any(isnan(X), 'all');

    for j = 1:NumTrees
        fprintf('\rBuilding tree: %d out of %d', j, NumTrees);
        forest{j} = fit_isolation_tree_local(X, iscat, 'integer', numdraw, hasnan);
    end
    fprintf('\n');

    % Compute scores.
    scoreObj = struct();
    scoreObj.forest = forest;
    scoreObj.numtrees = NumTrees;
    scoreObj.numdraw = numdraw;
    scoreObj.vrange = vrange;

    scores = score_local(scoreObj, X, false);

    % Identify anomalies. R's quantile default is type 7, so use a local
    % implementation for closer reproducibility than relying on toolbox behavior.
    threshold = quantile_r7_local(scores, 1 - ContaminationFraction);
    isAnomaly = scores > threshold;

    obj = struct();
    obj.CategoricalPredictors = iscat;
    obj.ContaminationFraction = ContaminationFraction;
    obj.NumTrees = NumTrees;
    obj.NumObservationsPerTree = numdraw;
    obj.ScoreThreshold = threshold;

    out = struct();
    out.forest = forest;
    out.obj = obj;
    out.isAnomaly = isAnomaly;
    out.scores = scores;
end


function s = score_local(obj, X, usepar)
%SCORE_LOCAL Calculate isolation forest anomaly scores.

    if nargin < 3
        usepar = false;
    end

    N = size(X, 1);
    trees = obj.forest;
    num_trees = obj.numtrees;
    numdraw = obj.numdraw;
    vrange = obj.vrange;

    ncats = zeros(1, numel(vrange));
    for d = 1:numel(vrange)
        ncats(d) = numel(vrange{d});
    end

    if usepar
        error('Parallel execution is not implemented in this translated version.');
    else
        dep = zeros(N, 1);
        for j = 1:num_trees
            dep = dep + compute_depth_local(trees{j}, X, ncats);
        end
    end

    dep = dep ./ num_trees;
    s = 2 .^ (-dep ./ c_factor_local(numdraw));
end


function c = c_factor_local(n)
%C_FACTOR_LOCAL c-factor 

    c = 2 .* psi(n) - 2 .* psi(1) - 2 .* (1 - 1 ./ n);
    c(n == 0) = 0;
end


function dep = compute_depth_local(tree, X, ncats)
%COMPUTE_DEPTH_LOCAL Average depth of observations in one isolation tree.

    N = size(X, 1);

    if isempty(tree) || isempty(tree.SplitVariable)
        dep = zeros(N, 1);
        return;
    end

    has_nan = any(isnan(X), 'all');
    numnodes = numel(tree.SplitVariable);
    nodeobs = tree.NumObservations;

    intdep = zeros(N, 1);
    dep = zeros(N, 1);

    node = cell(numnodes, 1);
    node{1} = (1:N)';

    for j = 1:numnodes
        d = tree.SplitVariable(j);

        idx = node{j};
        if isempty(idx)
            continue;
        end

        if d == 0
            dep(idx) = nodeobs(j);
            continue;
        end

        split = tree.Split{j};
        x = X(idx, d);
        take_union = has_nan;

        if isnumeric(split) && isscalar(split)
            left = x < split;
            if has_nan
                right = x >= split;
            else
                right = ~left;
            end
        else
            leftCats = split{1};
            rightCats = split{2};

            left = ismember(x, leftCats);
            if has_nan || (numel(leftCats) + numel(rightCats) < ncats(d))
                right = ismember(x, rightCats);
                take_union = true;
            else
                right = ~left;
            end
        end

        if take_union
            good = idx(left | right);
            intdep(good) = intdep(good) + 1;
        else
            intdep(idx) = intdep(idx) + 1;
        end

        children = tree.Children(j, :);
        if children(1) > 0 && children(2) > 0
            node{children(1)} = idx(left);
            node{children(2)} = idx(right);
        end
    end

    dep = double(intdep) + c_factor_local(dep);
end


function tree = fit_isolation_tree_local(X, iscat, deptype, numdraw, hasnan)
%FIT_ISOLATION_TREE_LOCAL Fit one isolation tree.

    if isempty(X)
        tree = empty_tree_local(deptype);
        return;
    end

    N = size(X, 1);
    D = size(X, 2);

    if numdraw > N
        error('numdraw must be less than or equal to N.');
    end

    % Subsample observations without replacement.
    idx = randperm(N, numdraw);
    X = X(idx, :);
    N = numdraw;

    numsplits = N - 1;
    numnodes = 2 * numsplits + 1;

    if numnodes < 1
        tree = empty_tree_local(deptype);
        return;
    end

    % Choice of split variables and split positions.
    splitVar = randi(D, numsplits, 1);
    splitPos = rand(numsplits, 1);

    M = false(N, numnodes);
    M(:, 1) = true;

    nodeToSplit = 0;
    nodeLastFilled = 1;
    k = 0;

    splitvars = zeros(numnodes, 1);
    splits = cell(numnodes, 1);
    children = zeros(numnodes, 2);

    for j = 1:numnodes
        nodeToSplit = nodeToSplit + 1;

        if nodeToSplit > nodeLastFilled
            break;
        end

        idxNode = find(M(:, nodeToSplit));
        if numel(idxNode) < 2
            continue;
        end

        k = k + 1;
        d = splitVar(k);

        res = split_variable_local(d, X, idxNode);
        if ~res.success
            continue;
        end

        d = res.d;
        x = res.x;
        minx = res.minx;
        maxx = res.maxx;

        if iscat(d)
            % Categorical split. Categories are assumed numeric/integer encoded.
            cats = minx:maxx;
            cats = cats(ismember(cats, x));
            numcats = numel(cats);

            assert(numcats > 1, 'Categorical split requires more than one category.');

            div = splitbits_local(numcats, splitPos(k));
            div = div(:)';

            split = {cats(div), cats(~div)};
            left = ismember(x, cats(div));

            if hasnan
                right = ismember(x, cats(~div));
            else
                right = ~left;
            end
        else
            % Numeric split.
            split = (1 - splitPos(k)) * minx + splitPos(k) * maxx;
            left = x < split;

            if hasnan
                right = x >= split;
            else
                right = ~left;
            end
        end

        if any(left) && any(right)
            leftNode = nodeLastFilled + 1;
            rightNode = leftNode + 1;

            M(idxNode(left), leftNode) = true;
            M(idxNode(right), rightNode) = true;
            nodeLastFilled = rightNode;

            splitvars(nodeToSplit) = d;
            splits{nodeToSplit} = split;
            children(nodeToSplit, :) = [leftNode, rightNode];
        end
    end

    keep = 1:nodeLastFilled;

    tree = struct();
    tree.SplitVariable = splitvars(keep);
    tree.Split = splits(keep);
    tree.Children = children(keep, :);
    tree.NumObservations = sum(M(:, keep), 1)';
    tree.DepthType = deptype;
end


function res = split_variable_local(dSuggested, X, idx)
%SPLIT_VARIABLE_LOCAL Get the split variable and its split range.

    dActual = dSuggested;
    x = X(idx, dActual);

    % Deliberately do not omit NaN here, matching the R min(x) / max(x) call.
    minx = min(x);
    maxx = max(x);

    xCanChange = false;

    if (minx == maxx) || isnan(minx)
        xCanChange = true;

        minX = min(X(idx, :), [], 1);
        maxX = max(X(idx, :), [], 1);

        goodVars = find((minX ~= maxX) & ~isnan(minX));

        if isempty(goodVars)
            res = struct('success', false);
            return;
        end

        r = randi(numel(goodVars));
        dActual = goodVars(r);

        minx = minX(dActual);
        maxx = maxX(dActual);
    end

    if xCanChange
        x = X(idx, dActual);
    end

    if isinf(minx) || isinf(maxx)
        xNoInf = x(~isinf(x));

        if isempty(xNoInf)
            minx = 0;
            maxx = 0;
            res = struct('success', true, 'd', dActual, 'x', x, 'minx', minx, 'maxx', maxx);
            return;
        end

        if isinf(minx)
            v = min(xNoInf);
            minx = v - eps * max(abs(minx), 1);
        end

        if isinf(maxx)
            v = max(xNoInf);
            maxx = v + eps * max(abs(minx), 1);
        end
    end

    res = struct();
    res.success = true;
    res.d = dActual;
    res.x = x;
    res.minx = minx;
    res.maxx = maxx;
end


function div = splitbits_local(numbits, splitpos)
%SPLITBITS_LOCAL Split a number of categories into two groups.

    if numbits <= 64
        numdivs = 2^(numbits - 1) - 1;
        idiv = uint64(ceil(numdivs * splitpos));

        div = false(numbits, 1);
        for k = 1:numbits
            div(k) = bitget(idiv, k) ~= 0;
        end
    else
        div = false(numbits, 1);
        numdivs = numbits - 1;
        numdraw = ceil(numdivs * splitpos);
        idx = randperm(numbits, numdraw);
        div(idx) = true;
    end
end


function q = quantile_r7_local(x, p)
%QUANTILE_R7_LOCAL R default quantile type 7 for a vector and scalar p.

    x = sort(x(:));
    x = x(~isnan(x));

    if isempty(x)
        q = NaN;
        return;
    end

    if p <= 0
        q = x(1);
        return;
    end

    if p >= 1
        q = x(end);
        return;
    end

    n = numel(x);
    h = 1 + (n - 1) * p;
    lo = floor(h);
    hi = ceil(h);

    if lo == hi
        q = x(lo);
    else
        q = x(lo) + (h - lo) * (x(hi) - x(lo));
    end
end


function tree = empty_tree_local(deptype)
%EMPTY_TREE_LOCAL Build an empty tree struct with the expected fields.

    tree = struct();
    tree.SplitVariable = [];
    tree.Split = {};
    tree.Children = zeros(0, 2);
    tree.NumObservations = [];
    tree.DepthType = deptype;
end
