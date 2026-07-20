# %% [markdown]
# # Setup And Load Data

# %%
import os
import gc
import time
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import( roc_auc_score,average_precision_score, roc_curve, precision_recall_curve, classification_report, confusion_matrix)
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import joblib

pd.set_option("display.max_columns", 100)
sns.set_style("whitegrid")

df = pd.read_parquet("../data/processed/feature2.parquet")
print(f"loaded : {df.shape}")

# %% [markdown]
# # chronological Train/val/Test Split

# %%
df = df.sort_values("TransactionDT").reset_index(drop=True)

# Compute split boundaries
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Split
train = df.iloc[:train_end].copy()
val = df.iloc[train_end:val_end].copy()
test = df.iloc[val_end:].copy()

# Verify size
print(f"Train: {len(train):>7,} rows ({len(train)/n*100:.1f}%)")
print(f"Val:   {len(val):>7,} rows ({len(val)/n*100:.1f}%)")
print(f"Test:  {len(test):>7,} rows ({len(test)/n*100:.1f}%)")

print(f"\nFraud rates by split:")
print(f"Train : {train['isFraud'].mean()*100:.4f}%")
print(f"Val : {val['isFraud'].mean()*100:.4f}%")
print(f"Test : {test['isFraud'].mean()*100:.4f}%")

# %%
del df
gc.collect()

total_mb = (
    train.memory_usage(deep=True).sum() +
    val.memory_usage(deep=True).sum() +
    test.memory_usage(deep=True).sum()
) / 1024 ** 2

print(f"memory : {total_mb:.1f}")

# %% [markdown]
# # Refactor Frequency Encoding 

# %%
print("Re-fitting frequency encoding on train only...")
freq_encoding_cols = ["P_emaildomain", "R_emaildomain", "DeviceInfo"]

for col in freq_encoding_cols:
    if col not in train.columns:
        print(f"Skipping {col} - not in DataFrame")
        continue

    # Fit on train only
    freq_map = train[col].value_counts().to_dict()

    # Overwrite the existing feature
    feat_name = f"{col}_freq"

    train[feat_name] = train[col].map(freq_map).fillna(0).astype("int32")
    val[feat_name] = val[col].map(freq_map).fillna(0).astype("int32")
    test[feat_name] = test[col].map(freq_map).fillna(0).astype("int32")

    print(f"{feat_name} : ")
    print(f"Train unique values : {train[feat_name].nunique():>6}")
    print(f"Val unseen (mapped to 0): {(val[feat_name] == 0).sum():>6}")
    print(f"Test unseen (mapped to 0): {(test[feat_name] == 0).sum():>6}")

# %% [markdown]
# # Dropping columns

# %%
# Columns to drop
drop_cols = [
    "TransactionID",
    "TransactionDT",
    "isFraud",

    # Original categorical columns (encoded versions already exist)
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
]

# Add any remaining object columns
drop_cols.extend(train.select_dtypes(include=["object"]).columns.tolist())

# Remove duplicates
drop_cols = list(set(drop_cols))

# Keep only columns that actually exist
drop_cols = [col for col in drop_cols if col in train.columns]

print(f"Dropping {len(drop_cols)} columns :")
print(sorted(drop_cols)[:15])

# Target arrays
y_train = train["isFraud"].values
y_val = val["isFraud"].values
y_test = test["isFraud"].values

# Feature columns
feature_cols = [col for col in train.columns if col not in drop_cols]

X_train = train[feature_cols]
X_val = val[feature_cols]
X_test = test[feature_cols]

# Verification
print(f"Number of features: {len(feature_cols)}")
print(f"X_train shape: {X_train.shape}")
print(f"X_val shape: {X_val.shape}")
print(f"X_test shape: {X_test.shape}")

print(f"y_train shape: {y_train.shape}")
print(f"y_val shape: {y_val.shape}")
print(f"y_test shape: {y_test.shape}")

# %% [markdown]
# # save splits to disk

# %%
output = "../data/processed"

train.to_parquet(f"{output}/train.parquet", index=False, compression="snappy")
val.to_parquet(f"{output}/val.parquet", index=False, compression="snappy")
test.to_parquet(f"{output}/test.parquet", index=False, compression="snappy")

print("successfuly")

#free memory
del train
del val
del test

gc.collect()

print("memory cleaned.")

# %% [markdown]
# 

# %% [markdown]
# # ML flow Experiment tracking

# %%
mlflow.set_tracking_uri("sqlite:///../models/mlflow.db")

#create experiment
experiment_name = "fraud_detection_baseline"
mlflow.set_experiment(experiment_name)

print(f"setted up {experiment_name}")

# %% [markdown]
# # task 1 -3  -> prepare data for log reg

# %% [markdown]
# # Task 1 Compute Training Medians

# %%
# Compute the median of each feature using ONLY the training data
train_medians = X_train.median(numeric_only=True)

# View the first few medians
print(train_medians.head())

# %% [markdown]
# # TASK 2   Impute NaN in All Splits (Transform Step)

# %%
# Fill missing values using the TRAIN medians

X_train_lr = X_train.fillna(train_medians)

X_val_lr = X_val.fillna(train_medians)

X_test_lr = X_test.fillna(train_medians)

print("NaN Verification")
print("----------------")
print("Train:", X_train_lr.isnull().sum().sum())
print("Validation:", X_val_lr.isnull().sum().sum())
print("Test:", X_test_lr.isnull().sum().sum())

# %% [markdown]
# # TASK 3   Handle Infinity Values

# %%
import numpy as np

# Replace positive and negative infinity with 0

X_train_lr = X_train_lr.replace([np.inf, -np.inf], 0)

X_val_lr = X_val_lr.replace([np.inf, -np.inf], 0)

X_test_lr = X_test_lr.replace([np.inf, -np.inf], 0)



# Verify 
assert X_train_lr.isnull().sum().sum() == 0
assert X_val_lr.isnull().sum().sum() == 0
assert X_test_lr.isnull().sum().sum() == 0

assert not np.isinf(X_train_lr.values).any()


print("\nInfinity Verification")
print("----------------------")
print("Train:", np.isinf(X_train_lr.values).sum())
print("Validation:", np.isinf(X_val_lr.values).sum())
print("Test:", np.isinf(X_test_lr.values).sum())

# %% [markdown]
# # TASK 4   Standardize Features Using StandardScaler

# %%
# Create scaler
scaler = StandardScaler()

# Fit and transform training data
X_train_lr_scaled = scaler.fit_transform(X_train_lr)

# Transform validation and test
X_val_lr_scaled = scaler.transform(X_val_lr)
X_test_lr_scaled = scaler.transform(X_test_lr)

# Print shapes
print("Train:", X_train_lr_scaled.shape)
print("Validation:", X_val_lr_scaled.shape)
print("Test:", X_test_lr_scaled.shape)

# Overall mean and standard deviation
print("\nOverall Mean (Train):", X_train_lr_scaled.mean())
print("Overall Std Dev (Train):", X_train_lr_scaled.std())

# %% [markdown]
# # TASK 5   Train Logistic Regression Baseline

# %%
# Start timer
start_time = time.time()

# Start MLflow run
with mlflow.start_run(run_name="logistic_regression_baseline"):

    # Create model
    lr_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        n_jobs=-1
    )

    # Train model
    lr_model.fit(X_train_lr_scaled, y_train)

    # Predict probabilities
    val_probs = lr_model.predict_proba(X_val_lr_scaled)[:, 1]   #1 is for is fraud(1)

    # Calculate metrics
    val_auc = roc_auc_score(y_val, val_probs)  # for comparison Y_val- stores values?
    val_pr_auc = average_precision_score(y_val, val_probs)

    # Calculate training time
    train_time = time.time() - start_time

    # Log parameters
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("max_iter", 1000)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("n_features", X_train.shape[1])

    # Log metrics
    mlflow.log_metric("val_auc", val_auc)
    mlflow.log_metric("val_pr_auc", val_pr_auc)
    mlflow.log_metric("train_time_seconds", train_time)

    # Save model
    mlflow.sklearn.log_model(lr_model, "model")

# Print results
print(f"Validation ROC-AUC : {val_auc:.4f}")
print(f"Validation PR-AUC  : {val_pr_auc:.4f}")
print(f"Training Time      : {train_time:.2f} seconds")

# %% [markdown]
# # TASK 6   Train XGBoost - The Main Model

# %%
# Calculate scale_pos_weight
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()

scale_pos_weight = neg_count / pos_count


# Define XGBoost parameters
params = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": scale_pos_weight,
    "eval_metric": "auc",
    "early_stopping_rounds": 30,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist"
}


# Start timer
start_time = time.time()


# Start MLflow run
with mlflow.start_run(run_name="xgboost_baseline"):

    # Create model
    xgb_model = XGBClassifier(**params)

    # Train model
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
        
    )

    # Predict probabilities
    val_probs = xgb_model.predict_proba(X_val)[:, 1]

    # Calculate metrics
    val_auc_xgb = roc_auc_score(y_val, val_probs)
    val_pr_auc_xgb = average_precision_score(y_val, val_probs)

    # Calculate training time
    train_time = time.time() - start_time

    # Log parameters
    mlflow.log_params(params)

    # Log metrics
    mlflow.log_metric("val_auc", val_auc_xgb)
    mlflow.log_metric("val_pr_auc", val_pr_auc_xgb)
    mlflow.log_metric("best_iteration", xgb_model.best_iteration)
    mlflow.log_metric("train_time_seconds", train_time)

    # Save model
    mlflow.xgboost.log_model(xgb_model, "model")


# Print results
print(f"Validation ROC-AUC : {val_auc_xgb:.4f}")
print(f"Validation PR-AUC  : {val_pr_auc_xgb:.4f}")
print(f"Best Iteration     : {xgb_model.best_iteration}")
print(f"Training Time      : {train_time:.2f} seconds")

# %% [markdown]
# # TASK 1   Evaluate XGBoost On Test Set

# %%
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# Predict probabilities
test_probs = xgb_model.predict_proba(X_test)[:, 1]

# Convert probabilities to predictions
test_preds = (test_probs > 0.5).astype(int)

# ROC-AUC
test_auc = roc_auc_score(y_test, test_probs)

# PR-AUC
test_pr_auc = average_precision_score(y_test, test_probs)

print(f"Test ROC-AUC : {test_auc:.4f}")
print(f"Test PR-AUC  : {test_pr_auc:.4f}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, test_preds, digits=4))

# Confusion Matrix
cm = confusion_matrix(y_test, test_preds)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix")
print(cm)

print(f"\nTrue Negatives (TN): {tn}")
print(f"False Positives (FP): {fp}")
print(f"False Negatives (FN): {fn}")
print(f"True Positives (TP): {tp}")

# Validation vs Test AUC
auc_gap = abs(val_auc_xgb - test_auc)

print(f"\nValidation AUC : {val_auc_xgb:.4f}")
print(f"Test AUC       : {test_auc:.4f}")
print(f"AUC Gap        : {auc_gap:.4f}")

# %% [markdown]
# # Task 2: Plot ROC Curve

# %%
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(y_test, test_probs)

# Create figure
plt.figure(figsize=(8,6))

# Plot ROC curve
plt.plot(
    fpr,
    tpr,
    label=f"XGBoost (AUC = {test_auc:.4f})",
    linewidth=2
)

# Plot random baseline
plt.plot(
    [0,1],
    [0,1],
    'k--',
    label="Random Baseline"
)

# Labels
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

# Title
plt.title("ROC Curve - Test Set")

# Legend
plt.legend()

# Grid
plt.grid(True, alpha=0.3)

# Save figure
plt.savefig(
    "models/artifacts/roc_curve.png",
    dpi=100,
    bbox_inches="tight"
)

# Display
plt.show()

# %%



