"""Leave-one-failure-out (LOEO) cross-validation.

With only 4 known failure events, a single chronological train/test split is
fragile — see notes below. LOEO trains on 3 events (+ all normal data) and
tests on the 1 held-out event's 1h-precursor window, repeated 4 times. This
gives a per-event read on whether the pipeline generalizes, rather than one
number that depends entirely on which event happened to land in the test set.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from config import PROCESSED_DIR, NON_FEATURE_COLS, FAILURE_WINDOWS, PRECURSOR_WINDOW


def main():
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    precursor = pd.Timedelta(PRECURSOR_WINDOW)

    # tag every row with which failure event (if any) its precursor window belongs to
    event_id = pd.Series(-1, index=df.index, dtype="int8")
    for i, (start, end) in enumerate(FAILURE_WINDOWS):
        start = pd.Timestamp(start)
        mask = (df.index >= start - precursor) & (df.index < start)
        event_id.loc[mask] = i

    normal = df[df["label"] == 0]

    results = []
    for held_out in range(len(FAILURE_WINDOWS)):
        test_mask = event_id == held_out
        train_precursor_mask = (event_id != held_out) & (event_id != -1)

        test = df[test_mask]
        train = pd.concat([normal, df[train_precursor_mask]])

        X_train, y_train = train[feature_cols], train["label"].astype(int)
        X_test = test[feature_cols]
        n_pos_test = len(test)

        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)
        rf.fit(X_train, y_train)

        # score ALL non-training-precursor rows so we can rank the held-out
        # event's precursor rows against a realistic (mostly-normal) population
        eval_pool = pd.concat([normal.sample(min(len(normal), 200_000), random_state=42), test])
        eval_pool = eval_pool[~eval_pool.index.duplicated()]
        scores = rf.predict_proba(eval_pool[feature_cols])[:, 1]
        y_eval = (eval_pool.index.isin(test.index)).astype(int)

        pr_auc = average_precision_score(y_eval, scores)
        pct_rank = pd.Series(scores, index=eval_pool.index).rank(pct=True)
        median_pct = pct_rank[eval_pool.index.isin(test.index)].median()
        recall_top10 = (pct_rank[eval_pool.index.isin(test.index)] >= 0.90).mean()

        start, end = FAILURE_WINDOWS[held_out]
        print(f"held-out failure #{held_out+1} ({start} - {end}): "
              f"n_precursor_rows={n_pos_test}, PR-AUC={pr_auc:.4f}, "
              f"median percentile={median_pct:.3f}, recall@top10%={recall_top10:.2%}")
        results.append({
            "event": held_out + 1, "start": start, "end": end,
            "n_precursor_rows": n_pos_test, "pr_auc": pr_auc,
            "median_percentile": median_pct, "recall_at_top10pct": recall_top10,
        })

    results_df = pd.DataFrame(results)
    print("\n=== LOEO summary ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(PROCESSED_DIR / "loeo_results.csv", index=False)


if __name__ == "__main__":
    main()
