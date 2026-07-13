function out = proximity_iforest(X, forest, size_training_set)
%PROXIMITY_IFOREST Isolation-forest based proximity calculation.
%
%   out = proximity_iforest(X, forest, size_training_set)
%
% Inputs:
%   X                  Numeric data matrix. Training samples must come first.
%                      Optional validation/test samples can be appended below.
%
%   forest             Cell array of isolation trees, for example:
%                          forest_mix.forest
%                      from custom_iforest.m.
%
%   size_training_set  Number of training samples. Rows 1:size_training_set
%                      are treated as training samples. Rows after that are
%                      treated as validation/test samples.
%
% Output:
%   If X contains only training data:
%       out.proximity_dst
%
%   If X contains training + validation/test data:
%       out.proximity_dst_training
%       out.proximity_dst_validation
%

    if nargin < 3 || isempty(size_training_set)
        size_training_set = size(X, 1);
    end

    num_samples = size(X, 1);
    num_trees = numel(forest);

    if size_training_set < 1 || size_training_set > num_samples
        error('size_training_set must be between 1 and size(X,1).');
    end

    % Running sum of final proximity.
    sum_prox3 = zeros(num_samples, num_samples);

    for m = 1:num_trees
        fprintf('\rProcessing tree: %d out of %d', m, num_trees);

        tree = forest{m};

        % A. Pre-calculate node depths.
        num_nodes = numel(tree.NumObservations);
        node_depths = zeros(num_nodes, 1);
        node_depths(1) = 0;

        % Children have larger IDs than parents in this tree construction.
        for i = 1:num_nodes
            if sum(tree.Children(i, :)) > 0
                child_left = tree.Children(i, 1);
                child_right = tree.Children(i, 2);

                if child_left > 0
                    node_depths(child_left) = node_depths(i) + 1;
                end

                if child_right > 0
                    node_depths(child_right) = node_depths(i) + 1;
                end
            end
        end

        % B. Map samples to nodes.
        node_membership = cell(num_nodes, 1);
        node_membership{1} = (1:num_samples)';

        for i = 1:num_nodes

            % Skip if leaf.
            if tree.Children(i, 1) == 0
                continue;
            end

            samples_in_node = node_membership{i};
            if isempty(samples_in_node)
                continue;
            end

            split_var = tree.SplitVariable(i);

            % Faithful equivalent of:
            % split_val <- unlist(tree$Split[[i]])[1]
            split_val = first_split_value_local(tree.Split{i});

            values = X(samples_in_node, split_var);

            left_indices = samples_in_node(values < split_val);
            right_indices = samples_in_node(values > split_val);

            node_membership{tree.Children(i, 1)} = left_indices;
            node_membership{tree.Children(i, 2)} = right_indices;
        end

        % C. Determine sample path history.
        sample_paths = cell(num_samples, 1);

        for n = 1:num_nodes
            samps = node_membership{n};
            for q = 1:numel(samps)
                s = samps(q);
                sample_paths{s} = [sample_paths{s}, n]; %#ok<AGROW>
            end
        end

        % D. Calculate proximities.
        path_lengths = zeros(num_samples, 1);
        for k = 1:num_samples
            path_lengths(k) = numel(sample_paths{k});
        end

        max_d = max(path_lengths);

        path_mat = NaN(num_samples, max_d);
        for k = 1:num_samples
            p = sample_paths{k};
            if ~isempty(p)
                path_mat(k, 1:numel(p)) = p;
            end
        end

        current_tree_prox = zeros(num_samples, num_samples);

        for col_idx = 1:size(path_mat, 2)
            nodes_at_depth = path_mat(:, col_idx);
            present_nodes = unique(nodes_at_depth(~isnan(nodes_at_depth)));

            for a = 1:numel(present_nodes)
                node_id = present_nodes(a);

                indices = find(nodes_at_depth == node_id);
                d_val = node_depths(node_id);

                % Update all pairs in this group.
                current_tree_prox(indices, indices) = d_val;
            end
        end

        % Running sum for this tree.
        current_tree_prox = current_tree_prox - 1;

        d = diag(current_tree_prox);

        term_sum = d + d.';
        term_interaction = 2 .* current_tree_prox(:, 1:num_samples);

        sum_prox3 = sum_prox3 + (term_sum - term_interaction);
    end

    fprintf('\n');

    % Post-processing.
    final_proximity3 = sum_prox3 ./ num_trees;

    out = struct();

    if size(final_proximity3, 2) > size_training_set
        final_proximity3_training = final_proximity3(1:size_training_set, 1:size_training_set);
        final_proximity3_validation = final_proximity3((size_training_set + 1):end, 1:size_training_set);

        tmp = doublecentering_with_test_local(final_proximity3_training, final_proximity3_validation);

        out.proximity_dst_training = -tmp.data_center ./ 2;
        out.proximity_dst_validation = -tmp.test_center ./ 2;
    else
        out.proximity_dst = -doublecentering_normal_local(final_proximity3) ./ 2;
    end
end


function data_center = doublecentering_normal_local(data)
%DOUBLECENTERING_NORMAL_LOCAL Double center a square distance-like matrix.

    nr_objects = size(data, 1);
    ones_mat = ones(nr_objects, nr_objects);

    column_mean = ones(nr_objects, 1) * mean(data, 1);
    row_mean = mean(data, 2) * ones(1, nr_objects);
    overall_mean = mean(data, 'all') * ones_mat;

    data_center = data - column_mean - row_mean + overall_mean;
end


function out = doublecentering_with_test_local(data, test)
%DOUBLECENTERING_WITH_TEST_LOCAL Double center training and validation blocks.
%
% This mirrors the supplied R helper:
%   doublecentering_with_test(data, test)

    nr_objects = size(data, 1);

    if nargin >= 2 && ~isempty(test)
        nr_test = size(test, 1);

        ones_mat = ones(nr_objects, nr_objects);

        column_mean = ones(nr_objects, 1) * mean(data, 1);
        row_mean = mean(data, 2) * ones(1, nr_objects);
        overall_mean = mean(data, 'all') * ones_mat;

        bla1 = ones(nr_test, 1) * column_mean(1, :);
        bla2 = ones(nr_objects, 1) * mean(test, 1);

        data_center = data - column_mean - row_mean + overall_mean;
        test_center = test - bla1 - bla2.' + overall_mean(1, 1) * ones(nr_test, nr_objects);
    else
        test_center = [];

        ones_mat = ones(nr_objects, nr_objects);

        column_mean = ones(nr_objects, 1) * mean(data, 1);
        row_mean = mean(data, 2) * ones(1, nr_objects);
        overall_mean = mean(data, 'all') * ones_mat;

        data_center = data - column_mean - row_mean + overall_mean;
    end

    out = struct();
    out.data_center = data_center;
    out.test_center = test_center;
end


function split_val = first_split_value_local(split)
%FIRST_SPLIT_VALUE_LOCAL MATLAB equivalent of unlist(split)[1] in R.

    if isempty(split)
        split_val = NaN;
        return;
    end

    if isnumeric(split)
        split_val = split(1);
        return;
    end

    if iscell(split)
        for k = 1:numel(split)
            if ~isempty(split{k})
                vals = split{k};
                split_val = vals(1);
                return;
            end
        end
        split_val = NaN;
        return;
    end

    error('Unsupported split type.');
end
