"""呈現層 (Presentation Layer): risk dashboard, precursor time-series case
study, and feature importance report — 企劃書 section 二.5.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config import PROCESSED_DIR, FIGURES_DIR, FAILURE_WINDOWS

FAILURE_LABELS = ["#1 (2020-04-18, sudden)", "#2 (2020-05-29, sudden)",
                   "#3 (2020-06-05, sudden)", "#4 (2020-07-15, gradual)"]


def plot_precursor_case_study():
    """Failure #4 is the one event in this dataset with a genuine gradual
    ramp-up (see model training notes) — use it as the flagship case study."""
    df = pd.read_parquet(PROCESSED_DIR / "cleaned.parquet")
    start, end = pd.Timestamp(FAILURE_WINDOWS[3][0]), pd.Timestamp(FAILURE_WINDOWS[3][1])
    window = df.loc[start - pd.Timedelta("18h"): end + pd.Timedelta("2h")]

    cols = ["TP2", "Motor_current", "Oil_temperature"]
    fig, axes = plt.subplots(len(cols), 1, figsize=(11, 7), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(window.index, window[col], color="steelblue", linewidth=1)
        ax.axvspan(start, end, color="red", alpha=0.2, label="failure window")
        ax.axvline(start - pd.Timedelta("1h"), color="orange", linestyle="--",
                   linewidth=1, label="1h precursor cutoff used in labeling")
        ax.set_ylabel(col, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_title("故障前兆時序案例：Failure #4 (2020-07-15) — 壓力/電流/油溫在故障前約 10+ 小時已緩步上升")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    path = FIGURES_DIR / "precursor_case_study.png"
    fig.savefig(path, dpi=130)
    print(f"saved -> {path}")


def plot_feature_importance():
    fi = pd.read_csv(PROCESSED_DIR / "feature_importance.csv", index_col=0).iloc[:, 0]
    top = fi.sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="steelblue")
    ax.set_xlabel("XGBoost feature importance")
    ax.set_title("特徵重要性報告（Top 15）")
    fig.tight_layout()
    path = FIGURES_DIR / "feature_importance.png"
    fig.savefig(path, dpi=130)
    print(f"saved -> {path}")


def plot_risk_dashboard():
    """Mock risk dashboard: rolling anomaly-score-derived health index across
    the full monitored span, with failure events marked — stands in for a
    per-vehicle dashboard once multiple trains' data are available."""
    scores = pd.read_parquet(PROCESSED_DIR / "anomaly_scores.parquet")
    daily = scores["score_percentile"].resample("1D").mean()
    health = 1 - daily  # invert: higher = healthier

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(health.index, health.values, color="seagreen", linewidth=1.2)
    ax.fill_between(health.index, health.values, color="seagreen", alpha=0.15)
    for (start, end), label in zip(FAILURE_WINDOWS, FAILURE_LABELS):
        ax.axvline(pd.Timestamp(start), color="red", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("健康度評分 (1 = 健康, 0 = 高風險)")
    ax.set_title("風險儀表板（示意）：每日健康度評分，紅線 = 已知故障事件")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = FIGURES_DIR / "risk_dashboard.png"
    fig.savefig(path, dpi=130)
    print(f"saved -> {path}")


def main():
    plot_precursor_case_study()
    plot_feature_importance()
    plot_risk_dashboard()


if __name__ == "__main__":
    main()
