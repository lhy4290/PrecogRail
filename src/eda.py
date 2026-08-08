"""Load the raw MetroPT-3 CSV, run basic EDA, and cache a parquet copy."""
import pandas as pd
import matplotlib.pyplot as plt

from config import RAW_CSV, PROCESSED_DIR, FIGURES_DIR, ANALOG_COLS, DIGITAL_COLS, FAILURE_WINDOWS


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, index_col=0, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    df = load_raw()
    print("rows:", len(df), "cols:", list(df.columns))
    print("time span:", df["timestamp"].min(), "->", df["timestamp"].max())

    # sampling interval consistency check
    deltas = df["timestamp"].diff().dt.total_seconds().dropna()
    print("\nsampling interval (s) describe:\n", deltas.describe())
    gap_threshold = 60
    n_gaps = (deltas > gap_threshold).sum()
    print(f"\ngaps > {gap_threshold}s: {n_gaps} ({n_gaps / len(deltas):.4%} of intervals)")

    print("\nmissing values per column:\n", df.isna().sum())

    print("\nanalog sensor summary:\n", df[ANALOG_COLS].describe())
    print("\ndigital sensor value counts (fraction of 1s):")
    for c in DIGITAL_COLS:
        print(f"  {c}: {df[c].mean():.4f}")

    # save a parquet cache so later stages don't re-parse the 200MB CSV
    out = PROCESSED_DIR / "raw_cache.parquet"
    df.to_parquet(out)
    print(f"\nsaved cache -> {out}")

    # quick visual: analog sensors across the whole span, failure windows shaded
    fig, axes = plt.subplots(len(ANALOG_COLS), 1, figsize=(14, 2.2 * len(ANALOG_COLS)), sharex=True)
    for ax, col in zip(axes, ANALOG_COLS):
        ax.plot(df["timestamp"], df[col], linewidth=0.4, color="steelblue")
        for start, end in FAILURE_WINDOWS:
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="red", alpha=0.25)
        ax.set_ylabel(col, fontsize=8)
    axes[0].set_title("Analog sensors, Feb-Aug 2020 (red = known failure windows)")
    fig.tight_layout()
    fig_path = FIGURES_DIR / "eda_analog_overview.png"
    fig.savefig(fig_path, dpi=120)
    print(f"saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
