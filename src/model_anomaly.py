"""Baseline (no labels): Isolation Forest anomaly detection.

Verifies whether the raw + engineered feature space contains a recognisable
anomalous pattern at all, before touching the failure labels. Evaluated only
qualitatively — recall of the known precursor windows among the most
anomalous points — since Isolation Forest never sees labels.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import PROCESSED_DIR, FIGURES_DIR, NON_FEATURE_COLS, TRAIN_TEST_CUTOFF

CONTAMINATION = 0.01  # forest's internal decision boundary; recall is reported at several top-k% thresholds instead
TOP_K_LEVELS = [0.01, 0.05, 0.10, 0.15, 0.20]


def main():
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    df = df[df["label"] != -1]  # drop in-failure rows; not "normal" nor "precursor"

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    train = df[df.index < pd.Timestamp(TRAIN_TEST_CUTOFF)]

    model = IsolationForest(n_estimators=200, contamination=CONTAMINATION, random_state=42, n_jobs=-1)
    model.fit(train[feature_cols])

    df["anomaly_score"] = -model.decision_function(df[feature_cols])  # higher = more anomalous
    df["score_percentile"] = df["anomaly_score"].rank(pct=True)

    precursor_scores = df.loc[df["label"] == 1, "score_percentile"]
    print("precursor-row anomaly score percentile (vs. whole dataset):")
    print(precursor_scores.describe())

    print("\nrecall of precursor rows at various 'flag the riskiest k%' thresholds:")
    print("(this is the operational trade-off: how much of the fleet you'd need to")
    print(" inspect to catch a given fraction of true precursor windows)")
    n_precursor = len(precursor_scores)
    results = []
    for k in TOP_K_LEVELS:
        recall = (precursor_scores >= (1 - k)).mean()
        results.append((k, recall))
        print(f"  top {k:.0%} flagged -> recall {recall:.2%}")

    import matplotlib.pyplot as plt
    ks = [r[0] for r in results]
    recalls = [r[1] for r in results]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([k * 100 for k in ks], recalls, marker="o")
    ax.plot([0, 100], [0, 1], linestyle="--", color="gray", label="random baseline")
    ax.set_xlabel("% of fleet flagged as highest-risk")
    ax.set_ylabel("recall of true precursor rows")
    ax.set_title("Isolation Forest baseline: recall vs. inspection budget")
    ax.legend()
    fig.tight_layout()
    fig_path = FIGURES_DIR / "anomaly_recall_vs_budget.png"
    fig.savefig(fig_path, dpi=120)
    print(f"\nsaved figure -> {fig_path}")

    out = PROCESSED_DIR / "anomaly_scores.parquet"
    df[["anomaly_score", "score_percentile", "label"]].to_parquet(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
