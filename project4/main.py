"""
Interpretable Credit Risk Modeling using LightGBM + SHAP
Single-file end-to-end pipeline:
 - Load CSV dataset
 - Preprocess (missing values, categorical encoding for tree models)
 - Train LightGBM classifier with early stopping
 - Evaluate: ROC-AUC, Precision-Recall AUC, confusion matrix + classification report
 - SHAP analysis: global summary, dependence plots for top-5 features
 - Local explanations: save SHAP force plots for one high-risk and one low-risk profile
 - Save artifacts (plots and HTML for force plots) in ./artifacts/

Usage:
    - Set DATA_PATH to your CSV file path and TARGET_COL to your target column name (0/1)
    - Run: python credit_shap_pipeline.py
"""

import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, classification_report, confusion_matrix
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import joblib

# -------------------------
# User config
# -------------------------
DATA_PATH = "data/credit_data.csv"   # <<-- set to your file path
TARGET_COL = "default"               # <<-- set to the binary target column name (0 = non-default, 1 = default)
RANDOM_SEED = 42
TEST_SIZE = 0.2
VALID_SIZE = 0.2   # fraction of training set held out for validation (used by lgb early stopping)
ARTIFACT_DIR = "artifacts"

# -------------------------
# Helpers
# -------------------------
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def savefig(fig, fname, dpi=150):
    path = os.path.join(ARTIFACT_DIR, fname)
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    print(f"Saved: {path}")

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv(DATA_PATH)
print("Loaded data:", df.shape)
if TARGET_COL not in df.columns:
    raise ValueError(f"Target column '{TARGET_COL}' not found in CSV. Columns: {df.columns.tolist()}")

# Basic inspect
print(df.head())
print(df[TARGET_COL].value_counts(dropna=False))

# -------------------------
# Feature typing
# -------------------------
# Heuristic: object and category types -> categorical. Low-cardinality numeric -> treat as categorical optionally.
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COL in num_cols:
    num_cols.remove(TARGET_COL)
if TARGET_COL in cat_cols:
    cat_cols.remove(TARGET_COL)

# Optionally treat integer columns with small unique counts as categorical
for col in num_cols.copy():
    if df[col].nunique() <= 10:
        # treat as categorical (but keep numeric list for scaling still possible)
        cat_cols.append(col)
        num_cols.remove(col)

print("Numeric cols:", len(num_cols))
print("Categorical cols:", len(cat_cols))

# -------------------------
# Missing value handling
# -------------------------
# For tree models, simple imputation is ok: numeric -> median; categorical -> 'MISSING'
df_imputed = df.copy()
for c in num_cols:
    if df_imputed[c].isnull().any():
        med = df_imputed[c].median()
        df_imputed[c].fillna(med, inplace=True)
        print(f"Imputed numeric {c} with median {med}")

for c in cat_cols:
    if df_imputed[c].isnull().any():
        df_imputed[c].fillna("MISSING", inplace=True)
        print(f"Imputed categorical {c} with 'MISSING'")

# -------------------------
# Encoding categorical features for LightGBM
# -------------------------
# LightGBM handles integer-coded categories natively. We'll ordinal-encode categories.
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
if cat_cols:
    df_imputed[cat_cols] = enc.fit_transform(df_imputed[cat_cols].astype(str))
    # save encoder for reproducibility
    joblib.dump(enc, os.path.join(ARTIFACT_DIR, "ordinal_encoder.joblib"))
    print("Saved ordinal encoder")

# -------------------------
# Train/test split
# -------------------------
X = df_imputed.drop(columns=[TARGET_COL])
y = df_imputed[TARGET_COL].astype(int)
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=VALID_SIZE, stratify=y_trainval, random_state=RANDOM_SEED)

print("Shapes:", X_train.shape, X_val.shape, X_test.shape)

# -------------------------
# (Optional) scaling: not required for tree models; but if you later use linear/NN, apply StandardScaler
scaler = None
# scaler = StandardScaler()
# num_to_scale = [c for c in num_cols if c in X_train.columns]
# if num_to_scale:
#     scaler = StandardScaler()
#     scaler.fit(X_train[num_to_scale])
#     X_train[num_to_scale] = scaler.transform(X_train[num_to_scale])
#     X_val[num_to_scale] = scaler.transform(X_val[num_to_scale])
#     X_test[num_to_scale] = scaler.transform(X_test[num_to_scale])
#     joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "scaler.joblib"))

# -------------------------
# LightGBM dataset
# -------------------------
# identify categorical feature indices for LightGBM
cat_feat_indices = [X_train.columns.get_loc(c) for c in cat_cols if c in X_train.columns]

lgb_train = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_feat_indices, free_raw_data=False)
lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train, categorical_feature=cat_feat_indices, free_raw_data=False)

params = {
    "objective": "binary",
    "metric": ["auc", "binary_logloss"],
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "seed": RANDOM_SEED,
    "verbose": -1,
    "n_jobs": -1
}

print("Training LightGBM...")
evals_result = {}
gbm = lgb.train(params,
                lgb_train,
                num_boost_round=5000,
                valid_sets=[lgb_train, lgb_val],
                valid_names=["train", "valid"],
                early_stopping_rounds=100,
                evals_result=evals_result,
                verbose_eval=100)

# Save model
model_path = os.path.join(ARTIFACT_DIR, "lightgbm_model.txt")
gbm.save_model(model_path)
print("Saved model:", model_path)

# -------------------------
# Evaluation on test set
# -------------------------
y_prob = gbm.predict(X_test, num_iteration=gbm.best_iteration)
y_pred = (y_prob >= 0.5).astype(int)  # default threshold 0.5, but you may tune with precision-recall tradeoff

roc_auc = roc_auc_score(y_test, y_prob)
precision, recall, _ = precision_recall_curve(y_test, y_prob)
pr_auc = auc(recall, precision)
print(f"Test ROC-AUC: {roc_auc:.4f}")
print(f"Test PR-AUC: {pr_auc:.4f}")

print("Classification report (threshold=0.5):")
print(classification_report(y_test, y_pred))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Save metrics to file
with open(os.path.join(ARTIFACT_DIR, "metrics.txt"), "w") as f:
    f.write(f"ROC-AUC: {roc_auc:.6f}\n")
    f.write(f"PR-AUC: {pr_auc:.6f}\n")
    f.write("Classification report (threshold=0.5):\n")
    f.write(classification_report(y_test, y_pred))

# -------------------------
# SHAP analysis
# -------------------------
print("Running SHAP analysis (TreeExplainer)...")
explainer = shap.TreeExplainer(gbm, feature_perturbation="interventional")
# use a background sample from train for faster computation if dataset is large
background = X_train.sample(n=min(1000, X_train.shape[0]), random_state=RANDOM_SEED)
shap_values = explainer.shap_values(X_test, check_additivity=False)  # returns list for binary; shap_values[1] for positive class

# For LightGBM binary, shap_values is array-like: shap_values for class 1
if isinstance(shap_values, list) and len(shap_values) == 2:
    shap_vals_pos = shap_values[1]
else:
    # sometimes TreeExplainer returns single matrix where values represent impact on model output
    shap_vals_pos = shap_values

# Global summary plot
plt.figure(figsize=(8, 6))
shap.summary_plot(shap_vals_pos, X_test, show=False)
savefig(plt.gcf(), "shap_summary.png")
plt.close()

# Feature importance by mean(|SHAP|)
shap_mean_abs = np.abs(shap_vals_pos).mean(axis=0)
feat_imp = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": shap_mean_abs
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
feat_imp.to_csv(os.path.join(ARTIFACT_DIR, "shap_feature_importance.csv"), index=False)
print("Top features by mean(|SHAP|):")
print(feat_imp.head(10))

# Analyze top-5 features: dependence plots and descriptions
top5 = feat_imp["feature"].iloc[:5].tolist()
for f in top5:
    plt.figure(figsize=(7,5))
    shap.dependence_plot(f, shap_vals_pos, X_test, show=False)
    savefig(plt.gcf(), f"shap_dependence_{f}.png")
    plt.close()

# -------------------------
# Local explanations: choose two representative profiles
#  - one predicted high probability (top 1% by prob)
#  - one predicted low probability (bottom 1%)
# Save SHAP force plots as HTML
# -------------------------
# find indices in test set
n = X_test.shape[0]
high_idx = np.argsort(-y_prob)[:max(1, int(max(1, 0.01 * n)))]  # top 1%
low_idx = np.argsort(y_prob)[:max(1, int(max(1, 0.01 * n)))]    # bottom 1%

# pick single example each (the highest prob and lowest prob)
high_example = X_test.iloc[high_idx[0]]
low_example = X_test.iloc[low_idx[0]]
high_idx_global = X_test.index[high_idx[0]]
low_idx_global = X_test.index[low_idx[0]]
print("High-risk example index:", high_idx_global, "prob:", float(y_prob[high_idx[0]]))
print("Low-risk example index:", low_idx_global, "prob:", float(y_prob[low_idx[0]]))

# prepare JS visualization for force plots
shap.initjs()
# for the single-instance, shap.force_plot returns an HTML object
force_high = shap.force_plot(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
                             shap_vals_pos[high_idx[0], :],
                             high_example,
                             matplotlib=False,
                             show=False)
html_path_high = os.path.join(ARTIFACT_DIR, "shap_force_high.html")
shap.save_html(html_path_high, force_high)
print("Saved local SHAP force plot (high risk):", html_path_high)

force_low = shap.force_plot(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
                            shap_vals_pos[low_idx[0], :],
                            low_example,
                            matplotlib=False,
                            show=False)
html_path_low = os.path.join(ARTIFACT_DIR, "shap_force_low.html")
shap.save_html(html_path_low, force_low)
print("Saved local SHAP force plot (low risk):", html_path_low)

# Also save the two example rows (post-encoding) and their SHAP values for later textual description
high_df = high_example.to_frame().T.copy()
high_df["pred_prob"] = float(y_prob[high_idx[0]])
high_df.to_csv(os.path.join(ARTIFACT_DIR, "high_risk_example.csv"), index=False)
pd.DataFrame(shap_vals_pos[high_idx[0], :], index=X_test.columns, columns=["shap_value"]).to_csv(os.path.join(ARTIFACT_DIR, "high_risk_shap.csv"))

low_df = low_example.to_frame().T.copy()
low_df["pred_prob"] = float(y_prob[low_idx[0]])
low_df.to_csv(os.path.join(ARTIFACT_DIR, "low_risk_example.csv"), index=False)
pd.DataFrame(shap_vals_pos[low_idx[0], :], index=X_test.columns, columns=["shap_value"]).to_csv(os.path.join(ARTIFACT_DIR, "low_risk_shap.csv"))

# -------------------------
# Save model feature importance (LightGBM built-in) for reference
# -------------------------
lgb_imp = pd.DataFrame({
    "feature": X_train.columns,
    "gain": gbm.feature_importance(importance_type="gain"),
    "split": gbm.feature_importance(importance_type="split")
}).sort_values("gain", ascending=False)
lgb_imp.to_csv(os.path.join(ARTIFACT_DIR, "lgb_feature_importance.csv"), index=False)

# -------------------------
# End: Print summary instructions for the user
# -------------------------
print("\nPipeline complete. Artifacts saved in:", ARTIFACT_DIR)
print(" - shap_summary.png (global SHAP summary)")
print(" - shap_dependence_<feature>.png (dependence plots for top-5 features)")
print(" - shap_force_high.html and shap_force_low.html (interactive local force plots)")
print(" - metrics.txt (ROC-AUC and PR-AUC and classification report)")
print(" - shap_feature_importance.csv and lgb_feature_importance.csv")
print("\nNext: open artifacts/shap_force_high.html and shap_force_low.html in a browser to interactively inspect local explanations.")
