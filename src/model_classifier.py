"""Supervised classification: predict the 1h-precursor label from engineered
features. Compares Logistic Regression / Random Forest baselines against
XGBoost, with and without SMOTE, under a chronological train/test split
(train = failures #1-#3 before 2020-07-01, test = failure #4 + trailing data).

Evaluated with Precision / Recall / F1 / PR-AUC — never accuracy, since
positives are ~0.1% of rows (企劃書 section 六).
"""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from config import PROCESSED_DIR, FIGURES_DIR, NON_FEATURE_COLS, TRAIN_TEST_CUTOFF


def load_split():
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    df = df[df["label"] != -1]  # drop in-failure rows
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    cutoff = pd.Timestamp(TRAIN_TEST_CUTOFF)
    train = df[df.index < cutoff]
    test = df[df.index >= cutoff]

    X_train, y_train = train[feature_cols], train["label"].astype(int)
    X_test, y_test = test[feature_cols], test["label"].astype(int)
    print(f"train: {len(X_train)} rows, {y_train.sum()} positive")
    print(f"test:  {len(X_test)} rows, {y_test.sum()} positive")
    return X_train, y_train, X_test, y_test, feature_cols


def evaluate(name, y_true, y_score, y_pred):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, y_score)
    print(f"[{name}] precision={precision:.3f} recall={recall:.3f} f1={f1:.3f} pr_auc={pr_auc:.3f}")
    return {"model": name, "precision": precision, "recall": recall, "f1": f1, "pr_auc": pr_auc}


def main():
    X_train, y_train, X_test, y_test, feature_cols = load_split()
    results = []
    pr_curves = {}
    feature_importance = None

    # --- Logistic Regression baseline, class_weight balanced ---
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train, y_train)
    score = lr.predict_proba(X_test)[:, 1]
    pred = lr.predict(X_test)
    results.append(evaluate("LogisticRegression (class_weight)", y_test, score, pred))
    pr_curves["LogisticRegression"] = precision_recall_curve(y_test, score)

    # --- Random Forest baseline, class_weight balanced ---
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    score = rf.predict_proba(X_test)[:, 1]
    pred = rf.predict(X_test)
    results.append(evaluate("RandomForest (class_weight)", y_test, score, pred))
    pr_curves["RandomForest"] = precision_recall_curve(y_test, score)

    # --- Random Forest + SMOTE oversampling ---
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)
    rf_smote = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf_smote.fit(X_res, y_res)
    score = rf_smote.predict_proba(X_test)[:, 1]
    pred = rf_smote.predict(X_test)
    results.append(evaluate("RandomForest + SMOTE", y_test, score, pred))
    pr_curves["RandomForest+SMOTE"] = precision_recall_curve(y_test, score)

    # --- XGBoost, scale_pos_weight for imbalance ---
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1, random_state=42,
    )
    xgb.fit(X_train, y_train)
    score = xgb.predict_proba(X_test)[:, 1]
    pred = xgb.predict(X_test)
    results.append(evaluate("XGBoost (scale_pos_weight)", y_test, score, pred))
    pr_curves["XGBoost"] = precision_recall_curve(y_test, score)
    feature_importance = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)

    # --- persist results ---
    results_df = pd.DataFrame(results)
    print("\n=== summary ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(PROCESSED_DIR / "model_comparison.csv", index=False)

    feature_importance.to_csv(PROCESSED_DIR / "feature_importance.csv", header=["importance"])
    print("\ntop 15 features (XGBoost):")
    print(feature_importance.head(15))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (prec, rec, _) in pr_curves.items():
        ax.plot(rec, prec, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test = failure #4, held out)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = FIGURES_DIR / "pr_curves.png"
    fig.savefig(fig_path, dpi=120)
    print(f"saved figure -> {fig_path}")

    with open(PROCESSED_DIR / "pr_curves.json", "w") as f:
        json.dump({k: [v[0].tolist(), v[1].tolist()] for k, v in pr_curves.items()}, f)


if __name__ == "__main__":
    main()
