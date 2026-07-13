######################################################################
# ISOLATION FOREST
# Code is a modified version of IsolationForest code in MATLAB (v. 2022a), 
# IsolationForest is a model for anomaly detection
# Calculates scores, threshold and isAnomaly

# Created by: Michal Skawinski
# ######################################################################

# Currently calculating scores doesn't support parallel computing

#  Isolation Forest 
iforest <- function(X, iscat = rep(FALSE, ncol(X)), NumTrees = 100, NumObservationsPerTree = min(nrow(X), 256), ContaminationFraction = 0.05) {
  # Fit isolation forest
  # Inputs:
  #     X                         - N-by-D matrix of predictors with one row per observation N and
  #                                 one column per predictor D.
  #
  #     iscat                     - Vector of categorical predictors. Pass as:
  #                                 * A logical vector of length D, where a true
  #                                  entry means that the corresponding predictor
  #                                  is a categorical variable.
  #                                 Default: for a matrix input X, no categorical
  #                                 predictors.
  #
  #     NumTrees               - Number of isolation trees, positive integer
  #                                 scalar. Default: 100.
  #
  #     NumObservationsPerTree - Number of observations to draw from
  #                                 the data without replacement for each tree,
  #                                 positive integer scalar. Default: min(N,256) for
  #                                 N observations in the data
  #
  #     ContaminationFraction     - Fraction of anomalies in the data, single
  #                                 or double scalar between 0 and 1. Default: 0.


  # Outputs:
  #       forest     - an isolation forest object for the data in the matrix X.
  #   
  #       obj        - an object with CategoricalPredictors, ContaminationFraction
  #                    NumTrees, NumObservationsPerTree, ScoreThreshold
  #
  #       isAnomaly  - logical array with N elements using any of the 
  #                    input arguments in the previous syntaxes. The Jth element 
  #                    of this array is true if the Jth observation (row) in X
  #                    is an anomaly.
  #
  #       scores     - numeric array of anomaly scores with N elements.
  #                    The values in this array are between 0 and 1.
  #                    Value close to 0 indicates a normal observation, 
  #                    and value close to 1 indicates an anomaly.
  # 
  #    Copyright 2021 The MathWorks, Inc.
  
  N <- nrow(X)
  D <- ncol(X)
  
  # Generate samples for trees
  numdraw <- min(nrow(X), NumObservationsPerTree)
  
  # Remove constant vars
  badvars <- apply(X, 2, function(col) {
    all(is.na(col)) || min(col, na.rm = TRUE) == max(col, na.rm = TRUE)
  })
  if (any(badvars)) {
    X <- X[, !badvars, drop = FALSE]
    iscat <- iscat[!badvars]
    N <- nrow(X)
    D <- ncol(X)
    numdraw <- min(nrow(X), NumObservationsPerTree)
  }
  
  # Warn about categorical variables with more than 64 levels
  vrange <- vector("list", D)# list of length D; categorical vars have non-empty levels
  for (d in seq_len(D)) {
    if (iscat[d]) {
      unique_vals <- unique(X[, d])
      vrange[[d]] <- unique_vals[!is.na(unique_vals)]
      if (length(vrange[[d]]) > 64) {
        warning("Categorical variable ", d, " has more than 64 levels. This may reduce effectiveness.")
        break
      }
    } 
  }

  # Generate trees
  forest <- vector("list", NumTrees)
  hasnan <- any(is.na(X))
  
  for (j in 1:NumTrees) {
    cat(sprintf("\rBuilding tree: %d out of %d", j, NumTrees))
    forest[[j]] <- fit_isolation_tree(X, 
                                     iscat = iscat, 
                                     deptype = "integer", 
                                     numdraw = numdraw, 
                                     hasnan = hasnan)
  }
  
  # Compute scores 
  scores <- score(obj = list(forest = forest,
                       numtrees = NumTrees,
                       numdraw = numdraw,
                       vrange = vrange
                       ),
                  X, 
                  usepar = FALSE)

  # Identify anomalies
  threshold <- quantile(scores, 1 - ContaminationFraction)
  isAnomaly <- scores > threshold
  
  # Create forest object with parameters
  obj <- list(
    CategoricalPredictors = iscat,
    ContaminationFraction = ContaminationFraction,
    NumTrees = NumTrees,
    NumObservationsPerTree = numdraw,
    ScoreThreshold = threshold
  )
  
  # Return
  return(list(
    forest = forest,
    obj = obj,
    isAnomaly = isAnomaly,
    scores = scores
  ))
}

# Calculate scores
score <- function(obj, X, usepar = FALSE) {
  N <- nrow(X)
  trees <- obj$forest
  num_trees <- obj$numtrees
  numdraw <- obj$numdraw
  vrange <- obj$vrange
  
  # Estimate depth
  ncats <- sapply(vrange, function(vr) if (length(vr) > 0) length(vr) else 0) # Compute number of categories per predictor (0 for numeric, >0 for categorical)
  if (usepar) {
    # Optional: parallel version (requires future.apply or parallel package)
    stop("Parallel execution is not implemented yet in this version.")
  } else {
    # Sequential depth accumulation
    dep <- rep(0, N)
    for (j in 1:num_trees) {
      dep <- dep + compute_depth(trees[[j]], X, ncats)
    }
  }
  dep <- dep / num_trees
  
  # Isolation score
  s <- 2^(-dep / c_factor(numdraw))
  return(s)
}

# Calculate c-factor 
c_factor <- function(n) {
  # Based on Matlab implementation
  #     c-factor as described in Liu, F. T., Ting, K. M., & Zhou, Z. H. (2012).
  #     Isolation-based anomaly detection. ACM Transactions on Knowledge
  #     Discovery from Data (TKDD), 6(1), 1-39.
  
  c <- 2 * digamma(n) - 2 * digamma(1) - 2 * (1 - 1 / n)
  c[n == 0] <- 0
  return(c)
}


# Compute depth of point X in a tree 
compute_depth <- function(tree, X, ncats) {
  # Average depth of the leaf on which an observation lands in isolation tree
  #     For each observation J, the depth is calculated as the average path length
  #     from the root of the tree to the leaf on which observation J lands. 
  #     Averaging is performed by using the c-factor
  #
  #   Based on Matlab code. 
  
  N <- nrow(X)
  
  if (length(tree$SplitVariable) == 0) {
    return(rep(0, N))
  }
  
  has_nan <- any(is.na(X))
  numnodes <- length(tree$SplitVariable)
  nodeobs <- tree$NumObservations
  
  intdep <- rep(0L, N)
  dep <- rep(0.0, N)
  
  node <- vector("list", numnodes)
  node[[1]] <- seq_len(N)
  
  for (j in seq_len(numnodes)) {
    d <- tree$SplitVariable[j]
    
    idx <- node[[j]]
    if (length(idx) == 0) next
    
    if (d == 0) {  # Leaf
      dep[idx] <- nodeobs[j]
      next
    }
    
    split <- tree$Split[[j]]
    x <- X[idx, d]
    take_union <- has_nan
    
    if (is.numeric(split)) {
      left <- x < split
      right <- if (has_nan) x >= split else !left
    } else {
      left <- x %in% split[[1]]
      if (has_nan || (length(split[[1]]) + length(split[[2]]) < ncats[d])) {
        right <- x %in% split[[2]]
        take_union <- TRUE
      } else {
        right <- !left
      }
    }
    
    if (take_union) {
      good <- idx[left | right]
      intdep[good] <- intdep[good] + 1L
    } else {
      intdep[idx] <- intdep[idx] + 1L
    }
    
    children <- tree$Children[j, ]
    if (children[1] > 0 && children[2] > 0) {
      node[[children[1]]] <- idx[left]
      node[[children[2]]] <- idx[right]
    }
  }
  
  dep <- as.numeric(intdep) + c_factor(dep)
  return(dep)
}




######################################################################
# SINGLE ISOLATION TREE
# Code based on anomaly.iforest.IsolationTree in MATLAB (v. 2022a)
# Fits an IsolationTree in isolation forest
######################################################################

fit_isolation_tree <- function(X, iscat, deptype = "integer", numdraw, hasnan = FALSE) {
  # Fit an isolation tree
  # Inputs:
  #       X       - N-by-D matrix with N observations in rows and D variables
  #                 in columns, double or single.
  #       iscat   - 1-by-D logical vector of indices for categorical
  #                 variables.
  #       deptype - Character vector specifying one of uint types, 'uint64', 'uint32', 'uint16', or 'uint8' (matlab).
  #       numdraw - Number of observations to draw for this tree, double
  #                 integer. Observations are drawn without replacement.
  #                 numdraw must be less than or equal to N.
  #       hasnan  - Logical flag, true if there are NaN's in X.
  
  # Outputs:
  #       obj     - IsolationTree object (list) - a decision tree in isolation forest.
  #
  # SplitVariable - Indices of split variable
  #    SplitVariable is an N-by-1 vector of split variable indices for N
  #    nodes. If the node is a leaf, the respective element of SplitVariable
  #    is zero.
  # 
  # Split - Tree splits.
  #    Split is an N-by-1 cell array of tree splits for N nodes. A split on a
  #    continuous variable is a scalar floating-point number. A split on a
  #    categorical variable is a cell with two vectors, first showing
  #    categorical values sent left and second showing categorical values sent
  #    right. If the node is a leaf, the cell is empty.
  # 
  # Children - Child node indices
  #    Children is an N-by-2 array of two child node indices for N nodes.
  #    Zeros indicate that the node is a leaf. Non-zeros give the indices of
  #    the child nodes.
  # 
  # NumObservations - Number of observations
  #    NumObservations is an N-by-1 array for N nodes. An element of this
  #    array shows the number of observations in the training data that landed
  #    on this node.
  #
  # DepthType 
  #   Character vector, one of uint types specifying the type used for
  #   computing depth of the node on which observations land in this
  #   isolation tree.
  #
  # Matlab function: anomaly.iforest.IsolationTree (v. 2022a)
  
  if (length(X) == 0) {
    return()
  }
  
  N <- nrow(X)
  D <- ncol(X)
  
  if(numdraw > N) {
    stop("numdraw must be less than or equal to N")
  }
  
  # Subsample observations without replacement
  idx <- sample(1:N, numdraw, replace = FALSE)
  X <- X[idx, , drop = FALSE]
  N <- numdraw
  
  numsplits <- N - 1
  numnodes <- 2 * numsplits + 1
  
  # Choice of split variable
  splitVar <- sample(1:D, numsplits, replace = TRUE)
  
  # Choice of split 
  splitPos <- runif(numsplits)
  
  M <- matrix(FALSE, nrow = N, ncol = numnodes) # Observations per node
  M[, 1] <- TRUE # all in the root node
  nodeToSplit <- 0 # node to split
  nodeLastFilled <- 1
  k <- 0 # current split index
  
  # Tree structure
  splitvars <- rep(0, numnodes)
  splits <- vector("list", numnodes)
  children <- matrix(0, numnodes, 2)
  
  # Split
  for (j in 1:numnodes) {
    nodeToSplit <- nodeToSplit + 1
    
    if (nodeToSplit > nodeLastFilled) break
    
    idx <- which(M[, nodeToSplit])
    if (length(idx) < 2) next
    
    k <- k + 1
    d <- splitVar[k]
    res <- splitVariable(d, X, idx) # Helper function
    
    success <- res$success
    
    if (!success) next
    
    d <- res$d
    x <- res$x
    minx <- res$minx
    maxx <- res$maxx
    
    # Split data using the given dimension d and split position splitPos[k]
    # and return left and right vectors which represent the observations that go to left child or right child, respectively 
    if (iscat[d]) { 
      # Categorical split
      cats <- minx:maxx
      tf <- cats %in% x
      cats <- cats[tf]
      numcats <- length(cats)
      stopifnot(numcats > 1)
      div <- splitbits(numcats, splitPos[k])
      split <- list(cats[div], cats[!div])
      left <- x %in% cats[div]
      if (hasnan) {
        right <- x %in% cats[!div]
      } else {
        right <- !left
      }
    } else { 
      # Numeric split
      split <- (1 - splitPos[k]) * minx + splitPos[k] * maxx
      left <- x < split
      if (hasnan) {
        right <- x >= split
      } else {
        right <- !left
      }
    }
    

    if (any(left) && any(right)) {
      leftNode <- nodeLastFilled + 1
      rightNode <- leftNode + 1
      M[idx[left], leftNode] <- TRUE
      M[idx[right], rightNode] <- TRUE
      nodeLastFilled <- rightNode
      
      splitvars[nodeToSplit] <- d
      splits[[nodeToSplit]] <- split
      children[nodeToSplit, ] <- c(leftNode, rightNode)
    }
  }
  
  bad <- (nodeLastFilled + 1):numnodes
  splitvars <- splitvars[-bad]
  splits <- splits[-bad]
  children <- children[-bad, , drop = FALSE]
  nodeobs <- colSums(M)
  nodeobs <- nodeobs[-bad]
  
  
  return(list(
    SplitVariable = splitvars,
    Split = splits,
    Children = children,
    NumObservations = nodeobs,
    DepthType = deptype
  ))
}


# --> Helper function
splitVariable <- function(dSuggested, X, idx) {
  # splitVariable Get the split variable and record its parameters
  
  #    Inputs:
  #        dSuggested      - Suggested variable index to split on.
  #        X               - Variable matrix with all variables.
  #        idx             - Observation indices to use.
  
  #    Outputs:
  #        success         - True or false. True if an acceptable split
  #                          variable has been found.
  #        dActual         - Index of the found variable.
  #        x               - Column of X representing the split variable.
  #        minx            - min(x)
  #        maxx            - max(x)
  
  dActual <- dSuggested
  x <- X[idx, dActual]
  
  minx <- min(x)
  maxx <- max(x)
  
  xCanChange <- FALSE
  
  if ((minx == maxx) || is.na(minx)) {
    xCanChange <- TRUE
    
    minX <- apply(X[idx, , drop = FALSE], 2, min)
    maxX <- apply(X[idx, , drop = FALSE], 2, max)
    
    goodVars <- which(minX != maxX & !is.na(minX))
    
    if (length(goodVars) == 0) {
      return(list(success = FALSE))
    }
    
    r <- sample(length(goodVars), 1)  
    dActual <- goodVars[r]
    
    minx <- minX[dActual]
    maxx <- maxX[dActual]
  }
  
  success <- TRUE
  
  if (xCanChange) {
    x <- X[idx, dActual]
  }
  
  if (is.infinite(minx) || is.infinite(maxx)) {
    
    xNoInf <- x[!is.infinite(x)]
    
    if (length(xNoInf) == 0) {
      # Split at zero.
      minx <- 0
      maxx <- 0
      return(list(success = TRUE, d = dActual, x = x, minx = minx, maxx = maxx))
    }
    
    if (is.infinite(minx)) {
      v <- min(xNoInf)
      minx <- v - .Machine$double.eps * max(abs(minx), 1)
    }
    
    if (is.infinite(maxx)) {
      v <- max(xNoInf)
      maxx <- v + .Machine$double.eps * max(abs(minx), 1)
    }
  }
  
  return(list(
    success = TRUE,
    d = dActual,
    x = x,
    minx = minx,
    maxx = maxx
  ))
}


# --> Helper function 
splitbits <- function(numbits, splitpos) {
  # splitbits splits given number of bits (numbits) in two groups
  #    using split position splitpos and returns a logical array of bits in
  #    the first group.
  # 
  #    Inputs:
  #        numbits    - Positive integer.
  #        splitpos   - Floating-point scalar between 0 and 1: (0,1].
  # 
  #    Outputs:
  #        DIV - Logical column-vector with NUMBITS elements.
  # 
  #    For NUMBITS<=64, SPLITBITS uses BITGET and returns a deterministic
  #    partition. For NUMBITS>64, SPLITBITS generates a random partition.
  # 
  #    For NUMBITS<=64, SPLITBITS ensures uniformity, that is, every split out
  #    of 2.^(NUMBITS-1)-1 possible splits is generated with equal
  #    probability. For NUMBITS>64, SPLITBITS under-represents splits in which
  #    bits are divided roughly equally and over-represents splits in which
  #    one side gets few bits and the other side gets many. In real-world
  #    analysis, categorical variables with more than 64 levels are rare.
  # 
  #    Matlab function: anomaly.iforest.splitbits (v. 2022a)
  
  if (numbits <= 64) {
    numdivs <- 2^(numbits - 1) - 1
    idiv <- ceiling(numdivs * splitpos)
    
    # Convert idiv to binary vector
    bits <- as.logical(intToBits(idiv)[1:numbits])
    div <- bits
  } else {
    # Random selection for >64 categories
    div <- rep(FALSE, numbits)
    numdivs <- numbits - 1
    numdraw <- ceiling(numdivs * splitpos)
    idx <- sample(1:numbits, numdraw, replace = FALSE)
    div[idx] <- TRUE
  }
  
  return(matrix(div, ncol = 1))  # Ensure column vector like MATLAB
}


