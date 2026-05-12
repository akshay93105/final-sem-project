

import os
import time
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, f1_score
)

import xgboost as xgb

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

CSV_PATH        = "creditcard.csv"
MODEL_OUT       = "fraud_model.pkl"
SCALER_OUT      = "scaler.pkl"
RANDOM_STATE    = 42
TEST_SIZE       = 0.20
TARGET_RECALL   = 0.99

# ── 1. Load & Inspect Data ────────────────────────────────────────────────────

def load_data(path):
    print(f"\n{'='*60}")
    print("  PHASE 1 — DATA ACQUISITION")
    print(f"{'='*60}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at '{path}'.\n"
            "Download creditcard.csv from:\n"
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place it in the same directory as this script."
        )

    print(f"\n  Loading dataset: {path}")
    df = pd.read_csv(path)

    total       = len(df)
    fraud_count = int(df["Class"].sum())
    legit_count = total - fraud_count
    ratio       = legit_count / fraud_count

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  Total Transactions : {total:>10,}         │")
    print(f"  │  Legitimate         : {legit_count:>10,}         │")
    print(f"  │  Fraudulent         : {fraud_count:>10,}         │")
    print(f"  │  Imbalance Ratio    : {ratio:>10.1f}x        │")
    print(f"  └─────────────────────────────────────────┘")

    return df, ratio


# ── 2. Feature Engineering ────────────────────────────────────────────────────

def engineer_features(df):
   
    print(f"\n{'='*60}")
    print("  PHASE 2 — FEATURE ENGINEERING")
    print(f"{'='*60}")

    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].values

    # Step 1: log1p-transform Amount BEFORE fitting the scaler
    X["Amount"] = np.log1p(X["Amount"])

    # Step 2: fit scaler on BOTH Time and Amount together (shape: n x 2)
    scaler = StandardScaler()
    X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

    # Step 3: reorder to guaranteed 30-feature vector
    feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = X[feature_cols]

    print(f"\n  Feature vector shape : {X.shape}")
    print(f"  Feature columns      : {feature_cols[:3]} … {feature_cols[-2:]}")
    print(f"  Scaler fit on        : ['Time', 'Amount']  (2 columns)")
    print(f"  Amount transform     : log1p → StandardScaler")
    print(f"  Target distribution  : {dict(zip(*np.unique(y, return_counts=True)))}")

    return X.values, y, scaler


# ── 3. Train ──────────────────────────────────────────────────────────────────

def train_model(X, y, imbalance_ratio):
    print(f"\n{'='*60}")
    print("  PHASE 3 — MODEL TRAINING  (XGBoost)")
    print(f"{'='*60}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y
    )

    print(f"\n  Train size       : {len(X_train):,}  |  Test size : {len(X_test):,}")
    print(f"  scale_pos_weight : {imbalance_ratio:.2f}  (handles class imbalance)")

    model = xgb.XGBClassifier(
        n_estimators          = 500,
        max_depth             = 6,
        learning_rate         = 0.05,
        subsample             = 0.8,
        colsample_bytree      = 0.8,
        min_child_weight      = 5,
        gamma                 = 1,
        reg_alpha             = 0.1,
        reg_lambda            = 1.5,
        scale_pos_weight      = imbalance_ratio,
        eval_metric           = "aucpr",
        early_stopping_rounds = 30,
        random_state          = RANDOM_STATE,
        n_jobs                = -1,
        tree_method           = "hist",
    )

    start = time.time()
    model.fit(
        X_train, y_train,
        eval_set = [(X_test, y_test)],
        verbose  = 50,
    )
    elapsed = time.time() - start
    print(f"\n  Training complete in {elapsed:.1f}s")
    print(f"  Best iteration    : {model.best_iteration}")

    return model, X_test, y_test


# ── 4. Evaluate ───────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test):
    print(f"\n{'='*60}")
    print("  PHASE 4 — EVALUATION")
    print(f"{'='*60}")

    y_prob = model.predict_proba(X_test)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    valid_mask = recalls[:-1] >= TARGET_RECALL
    if valid_mask.any():
        best_threshold = float(thresholds[valid_mask][-1])
    else:
        best_threshold = 0.5
        print(f"  [WARN] Could not achieve {TARGET_RECALL*100:.0f}% recall; using 0.5")

    y_pred = (y_prob >= best_threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc  = average_precision_score(y_test, y_prob)
    f1      = f1_score(y_test, y_pred)

    print(f"\n  Decision Threshold : {best_threshold:.4f}")
    print(f"  ROC-AUC            : {roc_auc:.6f}")
    print(f"  PR-AUC             : {pr_auc:.6f}")
    print(f"  F1 Score           : {f1:.6f}")

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  Confusion Matrix:")
    print(f"  ┌──────────────────────────────────┐")
    print(f"  │              Predicted            │")
    print(f"  │         Legit     Fraud           │")
    print(f"  │  Legit   {tn:>6,}    {fp:>5,}          │")
    print(f"  │  Fraud   {fn:>6,}    {tp:>5,}          │")
    print(f"  └──────────────────────────────────┘")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"\n  Fraud Precision : {precision:.4f}")
    print(f"  Fraud Recall    : {recall:.4f}  (target ≥ {TARGET_RECALL})")

    if recall < TARGET_RECALL:
        print(f"\n  ⚠  WARNING: Recall {recall:.4f} < target {TARGET_RECALL}.")
    else:
        print(f"\n  ✓  Recall target ({TARGET_RECALL*100:.0f}%) achieved!")

    print(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")

    return best_threshold


# ── 5. Feature Importance ─────────────────────────────────────────────────────

def print_feature_importance(model):
    feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    importance   = model.feature_importances_
    ranked       = sorted(zip(feature_cols, importance), key=lambda x: -x[1])

    print(f"\n{'='*60}")
    print("  TOP 10 FEATURE IMPORTANCES")
    print(f"{'='*60}")
    for i, (feat, score) in enumerate(ranked[:10], 1):
        bar = "█" * int(score * 400)
        print(f"  {i:>2}. {feat:<8}  {score:.5f}  {bar}")


# ── 6. Save Artifacts ─────────────────────────────────────────────────────────

def save_artifacts(model, scaler, best_threshold):
    print(f"\n{'='*60}")
    print("  PHASE 5 — SAVING ARTIFACTS")
    print(f"{'='*60}")

    bundle = {
        "model"          : model,
        "threshold"      : best_threshold,
        "version"        : "2.0.0",
        "features"       : ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"],
        "scaler_columns" : ["Time", "Amount"],   # documents what the scaler was fit on
        "amount_transform": "log1p_then_scaler", # documents Amount preprocessing
    }

    with open(MODEL_OUT, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n  ✓  Model bundle saved  →  {MODEL_OUT}")

    with open(SCALER_OUT, "wb") as f:
        pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  ✓  Scaler saved        →  {SCALER_OUT}")
    print(f"     Scaler fit on       : [Time, Amount]  (2 columns, shape n×2)")

    model_size = os.path.getsize(MODEL_OUT) / 1024
    print(f"\n  Model file size : {model_size:.1f} KB")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  HYBRID DECISION INTELLIGENCE SYSTEM")
    print("  Fraud Detection Model — Training Pipeline v2")
    print("="*60)

    df, ratio       = load_data(CSV_PATH)
    X, y, scaler    = engineer_features(df)
    model, X_t, y_t = train_model(X, y, ratio)
    best_threshold  = evaluate_model(model, X_t, y_t)
    print_feature_importance(model)
    save_artifacts(model, scaler, best_threshold)

    print(f"\n{'='*60}")
    print("  TRAINING COMPLETE")
    print(f"{'='*60}")
    print("\n  Next step: start the Flask microservice")
    print("  → python app.py\n")


if __name__ == "__main__":
    main()