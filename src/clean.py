"""Data cleaning layer: flag timestamp gaps, drop duplicate timestamps, and
despike isolated glitches on analog channels.

Mirrors 企劃書 section 二.2 (時間戳對齊 / 缺值處理 / 雜訊過濾).

Note: the logger's nominal rate is ~10s but individual timestamps drift by a
second or two (00:00:19, 00:02:18, ...) rather than landing on an exact grid.
Forcing a synthetic fixed-frequency grid (e.g. pd.date_range + reindex) turned
out to destroy ~86% of rows because real timestamps rarely land exactly on
grid ticks. Instead we keep the original irregular index and rely on
time-based rolling windows (pandas `.rolling("5min")` etc.), which handle
irregular spacing natively — this is the correct way to do 時間戳對齊 here.
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, ANALOG_COLS, DIGITAL_COLS

GAP_THRESHOLD_S = 60  # timestamp gaps longer than this are flagged as real outages
DESPIKE_Z = 6.0
# TP2, DV_pressure and Motor_current are fast duty-cycle signals that legitimately
# step between discrete levels as the compressor switches state (see PDF: Motor_current
# ~0A off / 4A offload / 7A load / 9A starting). A global-MAD despike collapses on this
# multi-modal data (MAD is tiny because the majority sits near one state), so genuine
# transitions get misidentified as spikes. Restrict despiking to channels that are
# actually continuous/slow-varying.
DESPIKE_COLS = ["TP3", "H1", "Reservoirs", "Oil_temperature"]


def align_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.set_index("timestamp")
    before = len(df)
    df = df[~df.index.duplicated(keep="first")]
    print(f"align_timestamps: dropped {before - len(df)} duplicate timestamps")

    gap_s = df.index.to_series().diff().dt.total_seconds()
    df["gap_before_s"] = gap_s.values
    n_gaps = int((gap_s > GAP_THRESHOLD_S).sum())
    print(f"align_timestamps: flagged {n_gaps} rows following a gap > {GAP_THRESHOLD_S}s "
          f"({n_gaps / len(df):.4%}) — left in place, excluded later where a rolling "
          f"window would otherwise silently span the outage")
    return df


def despike(df: pd.DataFrame) -> pd.DataFrame:
    """Replace genuine single-point glitches on analog columns with the mean
    of their two neighbours.

    Several channels here (TP2, DV_pressure, Motor_current) are fast duty-cycle
    signals that legitimately step between two levels many times an hour as the
    compressor switches on/off. A naive rolling-median filter flags every such
    transition edge as an "outlier". Instead a point is only treated as a spike
    if it jumps away from BOTH neighbours AND those two neighbours agree with
    each other (i.e. the signal jumps out and immediately back) — a real step
    transition has the next point stay near the new level, not snap back.
    """
    df = df.copy()
    for col in DESPIKE_COLS:
        x = df[col]
        prev, nxt = x.shift(1), x.shift(-1)
        scale = 1.4826 * (x - x.median()).abs().median()  # robust global MAD-based scale
        threshold = DESPIKE_Z * scale
        jumps_out = (x - prev).abs() > threshold
        jumps_back = (x - nxt).abs() > threshold
        neighbours_agree = (prev - nxt).abs() < threshold
        spike_mask = jumps_out & jumps_back & neighbours_agree
        spike_mask = spike_mask.fillna(False)
        n = int(spike_mask.sum())
        if n:
            df.loc[spike_mask, col] = ((prev + nxt) / 2)[spike_mask]
        print(f"despike[{col}]: replaced {n} isolated spikes ({n / len(df):.4%})")
    return df


def main():
    raw = pd.read_parquet(PROCESSED_DIR / "raw_cache.parquet")
    df = align_timestamps(raw)
    df = despike(df)
    out = PROCESSED_DIR / "cleaned.parquet"
    df.to_parquet(out)
    print(f"saved -> {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
