"""Feature engineering layer + label construction.

Implements 企劃書 section 五：
  1. 基礎特徵 — raw columns (already present after cleaning)
  2. 滑動窗口特徵 — rolling mean/std/max/min/slope on analog channels,
     cumulative digital-state-transition counts (磨損型故障 proxy)
  3. 交叉特徵 — TP3 vs Reservoirs gap (air-leak signature), commanded-vs-actual
     motor load mismatch
  4. 標籤建立 — precursor window before each known failure start = positive
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, ANALOG_COLS, FAILURE_WINDOWS, PRECURSOR_WINDOW

SHORT_WINDOW = "5min"
LONG_WINDOW = "30min"
SHORT_WINDOW_ROWS = 30  # ~5min at the nominal 10s rate, used for the slope calc
TRANSITION_COLS = ["COMP", "DV_eletric", "MPG"]


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in ANALOG_COLS:
        x = df[col]
        df[f"{col}_mean_{SHORT_WINDOW}"] = x.rolling(SHORT_WINDOW).mean()
        df[f"{col}_std_{SHORT_WINDOW}"] = x.rolling(SHORT_WINDOW).std()
        df[f"{col}_mean_{LONG_WINDOW}"] = x.rolling(LONG_WINDOW).mean()
        df[f"{col}_std_{LONG_WINDOW}"] = x.rolling(LONG_WINDOW).std()
        df[f"{col}_max_{LONG_WINDOW}"] = x.rolling(LONG_WINDOW).max()
        df[f"{col}_min_{LONG_WINDOW}"] = x.rolling(LONG_WINDOW).min()

        # slope (rate of change) over ~5min, using actual elapsed seconds so
        # timestamp jitter doesn't bias the estimate
        t_sec = df.index.astype("int64") / 1e9
        dt = t_sec - pd.Series(t_sec, index=df.index).shift(SHORT_WINDOW_ROWS)
        dx = x - x.shift(SHORT_WINDOW_ROWS)
        df[f"{col}_slope_{SHORT_WINDOW}"] = dx / dt.replace(0, np.nan)
    return df


def add_cumulative_usage_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in TRANSITION_COLS:
        transitions = (df[col].diff() != 0).astype(int)
        df[f"{col}_switch_count_{LONG_WINDOW}"] = transitions.rolling(LONG_WINDOW).sum()
    return df


def add_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    # TP3 (pneumatic panel pressure) should track Reservoirs closely; a growing
    # gap is the physical signature of an air leak (the exact failure type
    # recorded for this compressor).
    df["pressure_gap_TP3_Reservoirs"] = df["TP3"] - df["Reservoirs"]
    df["pressure_gap_mean_5min"] = df["pressure_gap_TP3_Reservoirs"].rolling(SHORT_WINDOW).mean()

    # Commanded-vs-actual load mismatch: DV_eletric=1 means the compressor is
    # commanded to run under load, where Motor_current should sit near ~7A
    # (per data description). A persistent deviation suggests the drive train
    # isn't delivering the commanded output.
    expected_load_current = 7.0
    df["load_current_deviation"] = (df["Motor_current"] - expected_load_current).abs() * df["DV_eletric"]
    df["load_current_deviation_mean_5min"] = df["load_current_deviation"].rolling(SHORT_WINDOW).mean()
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    label = pd.Series(0, index=df.index, dtype="int8")
    precursor = pd.Timedelta(PRECURSOR_WINDOW)
    for start, end in FAILURE_WINDOWS:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        label.loc[(df.index >= start - precursor) & (df.index < start)] = 1
        label.loc[(df.index >= start) & (df.index <= end)] = -1  # during failure: exclude
    df["label"] = label
    return df


def main():
    df = pd.read_parquet(PROCESSED_DIR / "cleaned.parquet")

    df = add_rolling_features(df)
    df = add_cumulative_usage_features(df)
    df = add_cross_features(df)
    df = add_labels(df)

    before = len(df)
    df = df.dropna()
    print(f"dropped {before - len(df)} warm-up rows with NaN rolling features -> {len(df)} rows")

    print("\nlabel distribution:")
    print(df["label"].value_counts())

    out = PROCESSED_DIR / "features.parquet"
    df.to_parquet(out)
    print(f"\nsaved -> {out} ({len(df)} rows, {df.shape[1]} cols)")


if __name__ == "__main__":
    main()
