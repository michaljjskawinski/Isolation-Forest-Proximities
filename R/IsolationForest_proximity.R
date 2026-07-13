######################################################################
# ISOLATION FOREST BASED PROXIMITY CALCULATION
# Authors: Michal Skawinski,  Robert van Vorstenbosch and Agnieszka Smolinska  (PharTox,  University Maastricht)
# Calculates proximity matrix from IsolationForest object
######################################################################

proximity_iforest <- function(X, forest, size_training_set) {
  # Calculate proximity matrices from an Isolation Forest
  # Inputs:
  #   X: Data matrix (numeric) existing of at least training data.
  #      Test data can be optionally added.
  #   forest: List containing forest object from iforest function
  #   size_training_set: Integer, number of training samples (the range from 1:size_training_set will define training samples, and the rest of the samples will be considered validation samples)
  #      it it required than to organize samples as training first and than test in the X.
  
  # 1. Initialize Output Arrays
  num_samples <- nrow(X)
  num_trees <- length(forest) # Assuming forest is a list of trees
  
  # Running sums of the final proximity
  sum_prox3 <- matrix(0, nrow = num_samples, ncol = num_samples)
  
  # 2. Iterate through each tree in the forest
  for (m in 1:num_trees) {
    cat(sprintf("\rProcessing tree: %d out of %d", m, num_trees))
    tree <- forest[[m]] # Access the current tree
    
    # --- A. Pre-calculate Node Depths ---
    # We calculate how many splits it takes to get to each node ID.
    num_nodes <- length(tree$NumObservations)
    node_depths <- numeric(num_nodes)
    node_depths[1] <- 0 # Root is depth 0 
    
    # We traverse children to assign depths (topological order where child_ID > parent_ID)
    # This is fast
    for (i in 1:num_nodes) {
      # If node has children (non-zero)
      if (sum(tree$Children[i, ]) > 0) {
        child_left <- tree$Children[i, 1]
        child_right <- tree$Children[i, 2]
        
        # Depth of child is Depth of parent + 1
        if (child_left > 0) node_depths[child_left] <- node_depths[i] + 1
        if (child_right > 0) node_depths[child_right] <- node_depths[i] + 1
      }
    }
    
    # --- B. Map Samples to Nodes (Tree Propagation) ---
    # node_membership will be a list where index i contains a vector of sample IDs present in node i
    node_membership <- vector("list", num_nodes)
    node_membership[[1]] <- 1:num_samples # Root contains all samples
    
    for (i in 1:num_nodes) {
      
      # Skip if leaf or no samples
      if (tree$Children[i, 1] == 0) next
      samples_in_node <- node_membership[[i]]
      if (length(samples_in_node) == 0) next
      
      # Get split parameters
      split_var <- tree$SplitVariable[i]

      split_val <- unlist(tree$Split[[i]])[1] 
      
      # Determine which samples go Left (<) vs Right (>)
      values <- X[samples_in_node, split_var]
      
      left_indices <- samples_in_node[values < split_val]
      right_indices <- samples_in_node[values > split_val]
      
      # Assign to children
      node_membership[[tree$Children[i, 1]]] <- left_indices
      node_membership[[tree$Children[i, 2]]] <- right_indices
    }
    
    # --- C. Determine Sample Path History ---
    # To calculate intersection efficiently, we create a list where 
    # sample_paths[[k]] = vector of node IDs visited by sample k
    sample_paths <- vector("list", num_samples)
    
    # Fill this by scanning the node_membership
    for (n in 1:num_nodes) {
      samps <- node_membership[[n]]
      for (s in samps) {
        sample_paths[[s]] <- c(sample_paths[[s]], n)
      }
    }
    
    # --- D. Calculate Proximities (The Double Loop) ---
    # 1. Flatten paths into a matrix
    # We find the max path length to define the matrix size
    max_d <- max(sapply(sample_paths, length))
    
    # 'path_mat' stores the Node IDs sorted by their generation order (1..N)
    path_mat <- matrix(NA, nrow = num_samples, ncol = max_d)
    for(k in 1:num_samples) {
      p <- sample_paths[[k]]
      path_mat[k, 1:length(p)] <- p
    }
    
    # 2. Vectorized calculation
    # We initialize with 0. 
    current_tree_prox <- matrix(0, nrow=num_samples, ncol=num_samples)
    
    # We iterate through the columns of path_mat. 
    # Because sample_paths were constructed by appending node IDs (1..N), 
    # the columns loosely correspond to tree depth levels.
    # By overwriting 'current_tree_prox' as we move to deeper columns, 
    # we ensure the final value corresponds to the deepest shared node.
    
    for(col_idx in 1:ncol(path_mat)) {
      # Get the node IDs at this column
      nodes_at_depth <- path_mat[, col_idx]
      
      # Find which unique nodes are present in this column (ignore NAs)
      present_nodes <- unique(na.omit(nodes_at_depth))
      
      for(node_id in present_nodes) {
        # Find ALL samples that contain this node at this specific position
        indices <- which(nodes_at_depth == node_id)
        
        # Look up the depth for this node ID
        d_val <- node_depths[node_id] 
        
        # Update the proximity for all pairs in this group (including i,i)
        current_tree_prox[indices, indices] <- d_val
      }
    }
    
    # Caclulcate running sum_prox3 for this tree
    current_tree_prox <- current_tree_prox - 1 # (so far split after n splits)
    d <- diag(current_tree_prox)
    term_sum <- outer(d, d[1:num_samples], "+")
    term_interaction <- 2 * current_tree_prox[, 1:num_samples]
    
    sum_prox3 <- sum_prox3 + (term_sum - term_interaction) # Formula: prox3(i,j) = prox2(i,i) + prox2(j,j) - 2*prox2(i,j)
    
  }
  
  # 3. Post-Processing (Outside Tree Loop)
  
  final_proximity3 <- sum_prox3 / num_trees
  
  # Proximity training set (always square matrix)
  # Proximity validation set (validation vs training) (if any, and usually not square matrix):
    if (ncol(final_proximity3) > size_training_set) {
    final_proximity3_training <- final_proximity3[1:size_training_set, 1:size_training_set]
    final_proximity3_validation <- final_proximity3[(size_training_set+1):nrow(final_proximity3), 1:size_training_set]
    
    tmp <- doublecentering_with_test(data = final_proximity3_training, test = final_proximity3_validation)
    return(
      list(
        #  Proximity of training set: double centered
        proximity_dst_training = -tmp$data_center/2, 
        # Proximity validation: 
        proximity_dst_validation = -tmp$test_center/2 # double centering by Agis code - Stil -0.5 * double_Cetnered ??
        )
    )
  } else {
    return(
      proximity_dst = -doublecentering_normal(final_proximity3)/2
    )
  }

  
}


doublecentering_normal <- function(data) {
  nr_objects <- nrow(data)
  ones_mat <- matrix(1, nrow = nr_objects, ncol = nr_objects)
  
  column_mean <- t(ones_mat * colMeans(data))
  row_mean <- ones_mat * rowMeans(data)
  overall_mean <- mean(data) * ones_mat
  
  data_center <- data - column_mean - row_mean + overall_mean
  
  return(data_center)
}


doublecentering_with_test <- function(data, test = NULL) {
  nr_objects <- nrow(data)
  
  if (!is.null(test)) {
    nr_test <- nrow(test)
    ones_mat <- matrix(1, nrow = nr_objects, ncol = nr_objects)
    
    column_mean <- matrix(1, nrow = nr_objects, ncol = 1) %*% matrix(colMeans(data), nrow = 1)
    row_mean <- matrix(rowMeans(data), ncol = 1) %*% matrix(1, nrow = 1, ncol = nr_objects)
    overall_mean <- mean(data) * ones_mat
    
    bla1 <- matrix(1, nrow = nr_test, ncol = 1) %*% matrix(column_mean[1, ], nrow = 1)
    bla2 <- matrix(1, nrow = nr_objects, ncol = 1) %*% matrix(rowMeans(test), nrow = 1)
    
    data_center <- data - column_mean - row_mean + overall_mean
    test_center <- test - bla1 - t(bla2) + (overall_mean[1, 1] * matrix(1, nrow = nr_test, ncol = nr_objects))
    
  } else {
    test_center <- NULL
    
    ones_mat <- matrix(1, nrow = nr_objects, ncol = nr_objects)
    
    column_mean <- matrix(1, nrow = nr_objects, ncol = 1) %*% matrix(colMeans(data), nrow = 1)
    row_mean <- matrix(rowMeans(data), ncol = 1) %*% matrix(1, nrow = 1, ncol = nr_objects)
    overall_mean <- mean(data) * ones_mat
    
    data_center <- data - column_mean - row_mean + overall_mean
  }
  
  # Return all objects in a list
  return(
    list(
      data_center = data_center,
      test_center = test_center
      )
  )
}
