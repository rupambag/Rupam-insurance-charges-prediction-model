# 1. Install and load the necessary packages if they are not already installed.
if (!require("readr")) install.packages("readr")
if (!require("rsample")) install.packages("rsample")
if (!require("summarytools")) install.packages("summarytools")
if (!require("car")) install.packages("car")
if (!require("rpart")) install.packages("rpart")
if (!require("rpart.plot")) install.packages("rpart.plot")
if (!require("mgcv")) install.packages("mgcv")
if (!require("randomForest")) install.packages("randomForest")
if (!require("ggplot2")) install.packages("ggplot2")
if (!require("gbm")) install.packages("gbm") # New: Gradient Boosting
if (!require("dplyr")) install.packages("dplyr")
if (!require("scales")) install.packages("scales")

library(readr)
library(rsample)
library(summarytools)
library(car)
library(rpart)
library(rpart.plot)
library(mgcv)
library(randomForest)
library(ggplot2)
library(gbm)
library(dplyr)
library(scales)

# 2. Load and preprocess the 'insurance.csv' dataset.
insurance <- read_csv("D:/M.Sc. Biostatistics/SEM 3/comprehensive practical/insurance data/insurance.csv")

# Convert categorical variables to factors for proper model handling.
insurance$sex <- as.factor(insurance$sex)
insurance$smoker <- as.factor(insurance$smoker)
insurance$region <- as.factor(insurance$region)
insurance$children <- as.factor(insurance$children)

# Looking for missing values
print("Checking for missing values:")
print(any(is.na(insurance))) # FALSE means no missing values

# Descriptive Statistics
dfSummary(insurance)

# 3. Data Visualization
theme_set(theme_minimal())

# Plot 1: Age Distribution Histogram
ggplot(insurance, aes(x = age)) +
  geom_histogram(binwidth = 1, fill = "dodgerblue", color = "white") +
  labs(
    title = "Distribution of Age",
    x = "Age",
    y = "Count"
  )

# Plot 2: Charges Distribution per Sex (Histogram with density curves)
ggplot(insurance, aes(x = charges, fill = sex)) +
  geom_histogram(bins = 30, alpha = 0.6, position = "identity") +
  geom_density(alpha = 0.2) +
  labs(
    title = "Charges Distribution by Sex",
    x = "Charges (USD)",
    y = "Count"
  ) +
  scale_x_continuous(labels = dollar_format()) +
  scale_fill_manual(values = c("female" = "salmon", "male" = "steelblue"))

# Plot 3: Charges Distribution per Smoker (Histogram with density curves)
ggplot(insurance, aes(x = charges, fill = smoker)) +
  geom_histogram(bins = 30, alpha = 0.6, position = "identity") +
  geom_density(alpha = 0.2) +
  labs(
    title = "Charges Distribution by Smoker Status",
    x = "Charges (USD)",
    y = "Count"
  ) +
  scale_x_continuous(labels = dollar_format()) +
  scale_fill_manual(values = c("yes" = "darkred", "no" = "darkgreen"))

# Plot 4: Average Charges per Region (Bar Plot)
avg_charges_region <- insurance %>%
  group_by(region) %>%
  summarise(avg_charges = mean(charges))

ggplot(avg_charges_region, aes(x = reorder(region, -avg_charges), y = avg_charges, fill = region)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = dollar(avg_charges)), vjust = -0.5, size = 4) +
  labs(
    title = "Average Charges per Region",
    x = "Region",
    y = "Average Charges (USD)"
  ) +
  scale_y_continuous(labels = dollar_format()) +
  theme(legend.position = "none")

# Plot 5: Average Charges per Number of Children (Bar Plot)
avg_charges_children <- insurance %>%
  group_by(children) %>%
  summarise(avg_charges = mean(charges))

ggplot(avg_charges_children, aes(x = as.factor(children), y = avg_charges, fill = as.factor(children))) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = dollar(avg_charges)), vjust = -0.5, size = 4) +
  labs(
    title = "Average Charges by Number of Children",
    x = "Number of Children",
    y = "Average Charges (USD)"
  ) +
  scale_y_continuous(labels = dollar_format()) +
  theme(legend.position = "none")

# Plot 6: Total Charges per Sex (Pie Chart)
# Calculate total charges for each sex
total_charges_sex <- insurance %>%
  group_by(sex) %>%
  summarise(total = sum(charges)) %>%
  mutate(
    percentage = total / sum(total),
    label = paste0(round(percentage * 100, 1), "%")
  )

ggplot(total_charges_sex, aes(x = "", y = total, fill = sex)) +
  geom_bar(stat = "identity", width = 1, color = "white") +
  coord_polar("y", start = 0) +
  geom_text(aes(label = label), position = position_stack(vjust = 0.5), size = 5) +
  labs(
    title = "Total Charges Distribution by Sex"
  ) +
  theme_void() +
  theme(
    legend.title = element_blank(),
    plot.title = element_text(hjust = 0.5, size = 16)
  )

# Plot 7: Age vs. Charges (Scatter Plot with a smooth line)
ggplot(insurance, aes(x = age, y = charges)) +
  geom_point(alpha = 0.6, color = "cornflowerblue") +
  geom_smooth(method = "lm", se = TRUE, color = "red") + # Add a linear regression line
  labs(
    title = "Age vs. Health Insurance Charges",
    x = "Age",
    y = "Charges (USD)"
  ) +
  scale_y_continuous(labels = dollar_format())

# Plot 8: BMI vs. Charges (Scatter Plot with a smooth line)
ggplot(insurance, aes(x = bmi, y = charges)) +
  geom_point(alpha = 0.6, color = "seagreen") +
  geom_smooth(method = "lm", se = TRUE, color = "red") + # Add a linear regression line
  labs(
    title = "BMI vs. Health Insurance Charges",
    x = "BMI",
    y = "Charges (USD)"
  ) +
  scale_y_continuous(labels = dollar_format())

# 4. Split the data into training and testing sets.
set.seed(1623)
split <- initial_split(insurance, prop = 0.7, strata = charges)
train_data <- training(split)
test_data <- testing(split)

# 5. Fit each model on the training data.
print("\n--- Fitting Models on Training Data ---")

# A. Linear Model (lm)
lm_model <- lm(charges ~ age + bmi + children + smoker + region, data = train_data)
print("\nLinear Model Summary:")
print(summary(lm_model))
residual = residuals(lm_model)
shapiro.test(residual)

# B. Generalized Additive Model (gam)
gam_model <- gam(charges ~ s(age) + s(bmi) + sex + children + smoker + region,
                 data = train_data, family = Gamma(link = "log"))
print("\nGAM Model Summary:")
print(summary(gam_model))

# C. Regression Tree (rpart)
rpart_model <- rpart(charges ~ ., data = train_data, method = "anova")
print("\nRegression Tree Summary:")
print(rpart_model)

# D. Random Forest (randomForest)
rf_model <- randomForest(charges ~ ., data = train_data, ntree = 500, importance = TRUE)
print("\nRandom Forest Summary:")
print(rf_model)

# E. Gradient Boosting Method (gbm) - NEW
gbm_model <- gbm(
  charges ~ .,
  data = train_data,
  distribution = "gaussian",
  n.trees = 5000,
  interaction.depth = 4,
  shrinkage = 0.01,
  verbose = FALSE
)
print("\nGradient Boosting Model (GBM) Summary:")
print(summary(gbm_model))
print(paste("Number of trees: ", gbm_model$n.trees))

# 6. Make predictions on the unseen test data.
lm_pred <- predict(lm_model, newdata = test_data)
gam_pred <- predict(gam_model, newdata = test_data, type = "response")
rpart_pred <- predict(rpart_model, newdata = test_data)
rf_pred <- predict(rf_model, newdata = test_data)
gbm_pred <- predict(gbm_model, newdata = test_data, n.trees = gbm_model$n.trees)

# 7. Evaluate each model using RMSE, R-squared, and Bias.
print("\n--- Evaluating Models on Test Data ---")

# Function to calculate R-squared and Bias
calculate_metrics <- function(actual, predicted) {
  # Root Mean Squared Error
  rmse <- sqrt(mean((actual - predicted)^2))
  
  # R-squared
  ss_total <- sum((actual - mean(actual))^2)
  ss_residual <- sum((actual - predicted)^2)
  r_squared <- 1 - (ss_residual / ss_total)
  
  # Bias
  bias <- mean(predicted - actual)
  
  return(list(rmse = rmse, r_squared = r_squared, bias = bias))
}

# Calculate metrics for each model
lm_metrics <- calculate_metrics(test_data$charges, lm_pred)
gam_metrics <- calculate_metrics(test_data$charges, gam_pred)
rpart_metrics <- calculate_metrics(test_data$charges, rpart_pred)
rf_metrics <- calculate_metrics(test_data$charges, rf_pred)
gbm_metrics <- calculate_metrics(test_data$charges, gbm_pred)

# 8. Create a data frame for easy comparison of results.
comparison_table <- data.frame(
  Model = c("Linear Model (lm)", "GAM", "Regression Tree", "Random Forest", "Gradient Boosting"),
  RMSE = c(lm_metrics$rmse, gam_metrics$rmse, rpart_metrics$rmse, rf_metrics$rmse, gbm_metrics$rmse),
  R_squared = c(lm_metrics$r_squared, gam_metrics$r_squared, rpart_metrics$r_squared, rf_metrics$r_squared, gbm_metrics$r_squared),
  Bias = c(lm_metrics$bias, gam_metrics$bias, rpart_metrics$bias, rf_metrics$bias, gbm_metrics$bias)
)

print("Comparison of Model Performance on Test Data:")
print(comparison_table)
cat("\n")

# 9. Visualize the results of the best-performing model (Random Forest).
best_model_predictions <- rf_pred # Now using Random Forest predictions
actual_vs_predicted <- data.frame(
  Actual = test_data$charges,
  Predicted = best_model_predictions
)

print("Visualizing Actual vs Predicted for the Random Forest model:")
ggplot(actual_vs_predicted, aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.6) +
  geom_abline(color = "red", linetype = "dashed", size = 1) +
  labs(title = "Random Forest: Actual vs Predicted Charges on Test Data",
       x = "Actual Charges",
       y = "Predicted Charges") +
  theme_minimal() +
  coord_fixed()