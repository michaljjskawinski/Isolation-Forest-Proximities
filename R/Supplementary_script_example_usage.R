################################################################################
# SUPPLEMENTARY USE-CASES TUTORIAL SCRIPT
# Isolation Forest proximity examples and case study
#
# This script demonstrates:
#   1. Isolation Forest and Proximity calculation on simulated categorical  data
#   2. Isolation Forest and Proximity calculation on simulated mixed data
#   3. Training/validation proximity projection using PCoA on simulated data
#   4. Wine data case study

# Authors: Michal Skawinski, Robert van Vorstenbosch, Agnieszka Smolinska
# Created in R version 4.5.0
################################################################################

# -----------------------------------------------------------------------------
# 0. Setup
# -----------------------------------------------------------------------------

source("IsolationForest.R")
source("IsolationForest_proximity.R")

library(tidyverse)
library(ggplot2)
library(ggforce)
library(patchwork)
library(HDclassif)

set.seed(42)


# -----------------------------------------------------------------------------
# 1. Example data 1: categorical variables
# -----------------------------------------------------------------------------
# Data structure:
#   - 100 observations
#   - 5 categorical variables
# -----------------------------------------------------------------------------

X_cat <- as.data.frame(
  cbind(
    sample(1:3, 100, replace = TRUE),
    sample(1:5, 100, replace = TRUE),
    sample(1:2, 100, replace = TRUE),
    sample(1:6, 100, replace = TRUE),
    sample(1:3, 100, replace = TRUE)
  )
)

iscat_cat <- rep(TRUE, 5)

# Fit one isolation tree
itree_cat <- fit_isolation_tree(
  X = X_cat,
  iscat = iscat_cat,
  numdraw = 50
)

# Fit Isolation Forest
iforest_cat <- iforest(
  X = X_cat,
  iscat = iscat_cat,
  NumTrees = 1000, # to adjust
  NumObservationsPerTree = 50, # to adjust
  ContaminationFraction = 0.05 # to adjust
)

# Extract anomaly scores and anomaly labels
iforest_cat$scores
iforest_cat$isAnomaly

# Calculate Isolation Forest proximity.
proximity_matrix_cat <- proximity_iforest(
  X = X_cat,
  forest = iforest_cat$forest,
  size_training_set = nrow(X_cat)
)

# View results
cat_results <- data.frame(
  Sample = rownames(X_cat),
  Is_Anomaly = iforest_cat$isAnomaly,
  Anomaly_Score = iforest_cat$scores
) %>%
  arrange(desc(Anomaly_Score))

View(cat_results)

# proceed with analysis, e.g. via PCoA (example below)

# -----------------------------------------------------------------------------
# 2. Example data 2: mixed variables
# -----------------------------------------------------------------------------
# Data structure:
#   - 100 observations
#   - 3 continuous variables
#   - 2 categorical variables
# -----------------------------------------------------------------------------

X_mix <- as.data.frame(
  cbind(
    matrix(runif(300), ncol = 3),
    sample(1:4, 100, replace = TRUE),
    sample(1:3, 100, replace = TRUE)
  )
)

# Replace 2 existing samples with anomalous values
X_mix[c(7, 42), ] <- data.frame(
  V1 = c(5, -4),
  V2 = c(6, -3),
  V3 = c(7, -5),
  V4 = c(10, 10),
  V5 = c(9, 9)
)

iscat_mix <- c(FALSE, FALSE, FALSE, TRUE, TRUE)

# Fit Isolation Forest
iforest_mix <- iforest(
  X = X_mix,
  iscat = iscat_mix,
  NumTrees = 1000, # to adjust
  NumObservationsPerTree = 50, # to adjust
  ContaminationFraction = 0.05 # to adjust
)

# Calculate Isolation Forest proximity
proximity_matrix_mix <- proximity_iforest(
  X = X_mix,
  forest = iforest_mix$forest,
  size_training_set = nrow(X_mix)
)

# View results
mix_results <- data.frame(
  Sample = rownames(X_mix),
  Is_Anomaly = iforest_mix$isAnomaly,
  Anomaly_Score = iforest_mix$scores
) %>%
  arrange(desc(Anomaly_Score))

View(mix_results)

# proceed with analysis, e.g. via PCoA (example below)


# -----------------------------------------------------------------------------
# 3. Example data 3: training and validation samples
# -----------------------------------------------------------------------------
# Data structure:
#   - 50 training observations
#   - 50 validation observations
#   - 3 continuous variables
#   - 2 categorical variables
# -----------------------------------------------------------------------------

X_train_test <- as.data.frame(
  cbind(
    matrix(runif(300), ncol = 3),
    sample(1:4, 100, replace = TRUE),
    sample(1:3, 100, replace = TRUE)
  )
)

iscat_train_test <- c(FALSE, FALSE, FALSE, TRUE, TRUE)

# Fit Isolation Forest on the training data only
iforest_train <- iforest(
  X = X_train_test[1:50, ],
  iscat = iscat_train_test,
  NumTrees = 1000, # to adjust
  ContaminationFraction = 0.05 # to adjust
)

# Anomaly scores are computed for training samples.
iforest_train$scores

# Calculate Isolation Forest proximity for training-training and
# validation-training distances.
proximity_matrix_train_test <- proximity_iforest(
  X = X_train_test,
  forest = iforest_train$forest,
  size_training_set = 50 # provide the size of training data only, the rest is validation
)


# -----------------------------------------------------------------------------
# 3.1. Visualize training PCoA with projected validation samples
# -----------------------------------------------------------------------------

proximity_matrix_train_test$proximity_dst_training %>%
  prcomp(center = FALSE, scale. = FALSE) %>%
  {
    # Extract PCoA model and explained variance
    pcoa_mod <- .

    explained_var_percent <- round(summary(pcoa_mod)$importance[2, 1:2] * 100, 1)

    # Gower interpolation: project validation samples into the training PCoA
    # coordinate system.
    validation_coordinates <- proximity_matrix_train_test$proximity_dst_validation %*% pcoa_mod$rotation

    # Plotting data
    plot_data <- bind_rows(
      as.data.frame(pcoa_mod$x) %>%
        dplyr::select(PC1, PC2) %>%
        mutate(
          Is_Anomaly = iforest_train$isAnomaly,
          Anomaly_Score = iforest_train$scores,
          Cohort = "Training"
        ),
      as.data.frame(validation_coordinates) %>%
        dplyr::select(PC1, PC2) %>%
        mutate(
          Is_Anomaly = FALSE,
          Anomaly_Score = NA_real_,
          Cohort = "Validation"
        )
    ) %>%
      mutate(Cohort = factor(Cohort, levels = c("Training", "Validation")))

    # Circle radius for highlighting anomalies
    x_range <- diff(range(plot_data$PC1, na.rm = TRUE))
    y_range <- diff(range(plot_data$PC2, na.rm = TRUE))
    circle_radius <- 0.015 * min(x_range, y_range)

    anomaly_data <- plot_data %>%
      filter(Is_Anomaly) %>%
      mutate(radius = circle_radius)

    ggplot(plot_data, aes(x = PC1, y = PC2)) +
      # Plot Training
      geom_point(
        data = filter(plot_data, Cohort == "Training"),
        aes(color = Anomaly_Score),
        size = 2,
        alpha = 0.75
      ) +
      # Plot Validation
      geom_point(
        data = filter(plot_data, Cohort == "Validation"),
        color = "grey60",
        shape = 10,
        size = 2,
        alpha = 0.75,
        show.legend = FALSE
      ) +
      # Circle anomalies
      geom_circle(
        data = anomaly_data,
        aes(x0 = PC1, y0 = PC2, r = radius),
        inherit.aes = FALSE,
        color = "black",
        linewidth = 0.6,
        linetype = "dashed",
        show.legend = FALSE
      ) +
      scale_color_viridis_c(name = "Anomaly Score") +
      labs(
        title = "PCoA of training data with projected validation samples",
        subtitle = "Circled points represent anomalies",
        caption = "Distance: Isolation Forest proximity",
        x = paste0("PCo1 (", explained_var_percent[1], "%)"),
        y = paste0("PCo2 (", explained_var_percent[2], "%)")
      ) +
      theme_minimal() +
      theme(
        legend.position = "right",
        plot.tag = element_text(face = "bold", size = 16),
        plot.tag.position = c(0.01, 0.99)
      )
  }


# -----------------------------------------------------------------------------
# 4. Case study: wine data
# -----------------------------------------------------------------------------

data(wine)

wine <- wine %>%
  dplyr::select(-class)

iscat_wine <- rep(FALSE, ncol(wine))

# Fit Isolation Forest.
iforest_wine <- iforest(
  X = wine,
  iscat = iscat_wine,
  NumTrees = 1000,
  ContaminationFraction = 0.05
)

# Calculate Isolation Forest proximity.
proximity_wine <- proximity_iforest(
  X = wine,
  forest = iforest_wine$forest,
  size_training_set = nrow(wine)
)


# -----------------------------------------------------------------------------
# 4.1. PCA score plot based on the original wine variables
# -----------------------------------------------------------------------------

p_pca <- wine %>%
  prcomp(center = TRUE, scale. = TRUE) %>%
  {
    explained_var_percent <- round(
      (.$sdev^2 / sum(.$sdev^2)) * 100,
      1
    )

    as.data.frame(.$x) %>%
      mutate(
        Sample = rownames(.),
        Anomaly_Score = iforest_wine$scores
      ) %>%
      ggplot(aes(x = PC1, y = PC2, color = Anomaly_Score)) +
      geom_point(size = 3) +
      scale_color_viridis_c(name = "Anomaly Score") +
      labs(
        title = "PCA score plot",
        x = paste0("PC1 (", explained_var_percent[1], "%)"),
        y = paste0("PC2 (", explained_var_percent[2], "%)")
      ) +
      theme_minimal()
  }

p_pca


# -----------------------------------------------------------------------------
# 4.2. PCoA score plot based on Isolation Forest proximity
# -----------------------------------------------------------------------------

p_pcoa <- proximity_wine %>%
  prcomp(center = FALSE, scale. = FALSE) %>%
  {
    explained_var_percent <- round(
      (.$sdev^2 / sum(.$sdev^2)) * 100,
      1
    )

    as.data.frame(.$x) %>%
      mutate(
        Sample = rownames(.),
        Anomaly_Score = iforest_wine$scores
      ) %>%
      ggplot(aes(x = PC1, y = PC2, color = Anomaly_Score)) +
      geom_point(size = 3) +
      scale_color_viridis_c(name = "Anomaly Score") +
      labs(
        title = "PCoA score plot",
        caption = "Distance: Isolation Forest proximity",
        x = paste0("PCo1 (", explained_var_percent[1], "%)"),
        y = paste0("PCo2 (", explained_var_percent[2], "%)")
      ) +
      theme_minimal()
  }

p_pcoa


# -----------------------------------------------------------------------------
# 4.3. Compare PCA and proximity-based PCoA
# -----------------------------------------------------------------------------

p_pca / p_pcoa +
  plot_layout(guides = "collect")


# -----------------------------------------------------------------------------
# 4.4. Display anomaly results
# -----------------------------------------------------------------------------

wine_results <- data.frame(
  Sample = rownames(wine),
  Is_Anomaly = iforest_wine$isAnomaly,
  Anomaly_Score = iforest_wine$scores
) %>%
  arrange(desc(Anomaly_Score))

View(wine_results)

cat("\nScore threshold based on contamination:\n")
print(iforest_wine$obj$ScoreThreshold)
