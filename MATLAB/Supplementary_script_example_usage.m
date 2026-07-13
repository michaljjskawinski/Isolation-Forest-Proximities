%% Supplementary use-cases tutorial script
% Isolation Forest proximity examples and case study
%
% MATLAB translation of the supplied R tutorial script.
%
% Requires:
%   custom_iforest.m
%   proximity_iforest.m
%
% Notes:
%   custom_iforest.m intentionally mirrors the supplied modified R isolation
%   forest implementation.
%   proximity_iforest.m intentionally mirrors the supplied R proximity code.

% Authors: Michal Skawinski, Robert van Vorstenbosch, Agnieszka Smolinska
% Created in MATLAB (R2022a)

clear;
clc;
close all;

rng(42);

%% ------------------------------------------------------------------------
% 0. Setup
% -------------------------------------------------------------------------

% Make sure custom_iforest.m and proximity_iforest.m are on the MATLAB path.
% Example:
% addpath(pwd);

%% ------------------------------------------------------------------------
% 1. Example data 1: categorical variables
% -------------------------------------------------------------------------
% Data structure:
%   - 100 observations
%   - 5 categorical variables

X_cat = [
    randi(3, 100, 1), ...
    randi(5, 100, 1), ...
    randi(2, 100, 1), ...
    randi(6, 100, 1), ...
    randi(3, 100, 1)
];

iscat_cat = true(1, 5);

% Fit Isolation Forest
iforest_cat = custom_iforest( ...
    X_cat, ...
    iscat_cat, ...
    1000, ...    % NumTrees
    50, ...      % NumObservationsPerTree
    0.05 ...     % ContaminationFraction
);

% Extract anomaly scores and anomaly labels
scores_cat = iforest_cat.scores;
isAnomaly_cat = iforest_cat.isAnomaly;

% Calculate Isolation Forest proximity
proximity_matrix_cat = proximity_iforest( ...
    X_cat, ...
    iforest_cat.forest, ...
    size(X_cat, 1) ...
);

% View ranked results
cat_results = table( ...
    (1:size(X_cat, 1))', ...
    isAnomaly_cat, ...
    scores_cat, ...
    'VariableNames', {'Sample', 'Is_Anomaly', 'Anomaly_Score'} ...
);

cat_results = sortrows(cat_results, 'Anomaly_Score', 'descend');
disp('Categorical example results');
disp(cat_results(1:min(10, height(cat_results)), :));

% Optional PCoA-like visualization for categorical data
K_cat = proximity_matrix_cat.proximity_dst;
[coeff_cat, score_cat, latent_cat, ~, explained_cat] = pca( ...
    K_cat, ...
    'Centered', false ...
);

figure;
scatter(score_cat(:,1), score_cat(:,2), 70, scores_cat, 'filled', ...
    'MarkerFaceAlpha', 0.80);
hold on;
idx_anom_cat = find(isAnomaly_cat);
scatter(score_cat(idx_anom_cat,1), score_cat(idx_anom_cat,2), ...
    130, 'o', 'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
hold off;
grid on;
colormap(parula(256));
cb = colorbar;
cb.Label.String = 'Anomaly Score';
xlabel(sprintf('PCo1 %.1f%%', explained_cat(1)));
ylabel(sprintf('PCo2 %.1f%%', explained_cat(2)));
title('Categorical data: Isolation Forest proximity PCoA');


%% ------------------------------------------------------------------------
% 2. Example data 2: mixed variables
% -------------------------------------------------------------------------
% Data structure:
%   - 100 observations
%   - 3 continuous variables
%   - 2 categorical variables

X_mix = [
    reshape(rand(300, 1), 100, 3), ...
    randi(4, 100, 1), ...
    randi(3, 100, 1)
];

% Replace 2 existing samples with anomalous values
X_mix([7, 42], :) = [
     5,  6,  7, 10, 9;
    -4, -3, -5, 10, 9
];

iscat_mix = [false, false, false, true, true];

% Fit Isolation Forest
iforest_mix = custom_iforest( ...
    X_mix, ...
    iscat_mix, ...
    1000, ...    % NumTrees
    50, ...      % NumObservationsPerTree
    0.05 ...     % ContaminationFraction
);

% Calculate Isolation Forest proximity
proximity_matrix_mix = proximity_iforest( ...
    X_mix, ...
    iforest_mix.forest, ...
    size(X_mix, 1) ...
);

% View ranked results
mix_results = table( ...
    (1:size(X_mix, 1))', ...
    iforest_mix.isAnomaly, ...
    iforest_mix.scores, ...
    'VariableNames', {'Sample', 'Is_Anomaly', 'Anomaly_Score'} ...
);

mix_results = sortrows(mix_results, 'Anomaly_Score', 'descend');
disp('Mixed example results');
disp(mix_results);

% Optional PCoA-like visualization for mixed data
K_mix = proximity_matrix_mix.proximity_dst;
[coeff_mix, score_mix, latent_mix, ~, explained_mix] = pca( ...
    K_mix, ...
    'Centered', false ...
);

figure;
scatter(score_mix(:,1), score_mix(:,2), 70, iforest_mix.scores, 'filled', ...
    'MarkerFaceAlpha', 0.80);
hold on;
idx_anom_mix = find(iforest_mix.isAnomaly);
scatter(score_mix(idx_anom_mix,1), score_mix(idx_anom_mix,2), ...
    140, 'o', 'MarkerEdgeColor', 'k', 'LineWidth', 1.8);
hold off;
grid on;
colormap(parula(256));
cb = colorbar;
cb.Label.String = 'Anomaly Score';
xlabel(sprintf('PCo1 %.1f%%', explained_mix(1)));
ylabel(sprintf('PCo2 %.1f%%', explained_mix(2)));
title('Mixed data: Isolation Forest proximity PCoA');


%% ------------------------------------------------------------------------
% 3. Example data 3: training and validation samples
% -------------------------------------------------------------------------
% Data structure:
%   - 50 training observations
%   - 50 validation observations
%   - 3 continuous variables
%   - 2 categorical variables

X_train_test = [
    reshape(rand(300, 1), 100, 3), ...
    randi(4, 100, 1), ...
    randi(3, 100, 1)
];

iscat_train_test = [false, false, false, true, true];
size_training_set = 50;

% Fit Isolation Forest on training data only
iforest_train = custom_iforest( ...
    X_train_test(1:size_training_set, :), ...
    iscat_train_test, ...
    1000, ...                         % NumTrees
    min(size_training_set, 256), ...   % NumObservationsPerTree
    0.05 ...                          % ContaminationFraction
);


% Calculate Isolation Forest proximity for training-training and
% validation-training distances
proximity_matrix_train_test = proximity_iforest( ...
    X_train_test, ...
    iforest_train.forest, ...
    size_training_set ...
);


%% ------------------------------------------------------------------------
% 3.1 Visualize training PCoA with projected validation samples
% -------------------------------------------------------------------------

K_train = proximity_matrix_train_test.proximity_dst_training;
K_val   = proximity_matrix_train_test.proximity_dst_validation;

% PCA / PCoA model fitted on training proximity matrix
[coeff_train, score_train, latent_train, ~, explained_train] = pca( ...
    K_train, ...
    'Centered', false ...
);

% Project validation samples into the training PCoA space
score_val = K_val * coeff_train;

figure;

% Training samples colored by anomaly score gradient
scatter(score_train(:,1), score_train(:,2), ...
    70, iforest_train.scores, 'filled', ...
    'MarkerFaceAlpha', 0.80);

hold on;

% Validation samples in grey and different shape
scatter(score_val(:,1), score_val(:,2), ...
    80, 'x', ...
    'MarkerEdgeColor', [0.45 0.45 0.45], ...
    'MarkerFaceColor', [0.70 0.70 0.70], ...
    'LineWidth', 1.2, ...
    'MarkerFaceAlpha', 0.80);

% Mark training anomalies with circles
idx_anom_train = find(iforest_train.isAnomaly);

scatter(score_train(idx_anom_train,1), score_train(idx_anom_train,2), ...
    140, 'o', ...
    'MarkerEdgeColor', 'k', ...
    'LineWidth', 1.8);

hold off;

grid on;
colormap(parula(256));

cb = colorbar;
cb.Label.String = 'Training anomaly score';

xlabel(sprintf('PCo1 %.1f%%', explained_train(1)));
ylabel(sprintf('PCo2 %.1f%%', explained_train(2)));
title('Training-validation data: Isolation Forest proximity PCoA');

legend({'Training', 'Validation', 'Training anomalies'}, ...
    'Location', 'best');

