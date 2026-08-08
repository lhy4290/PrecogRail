from pathlib import Path

import matplotlib
import matplotlib.font_manager as fm

_FONT_PATH = Path(r"C:\Windows\Fonts\msjh.ttc")
if _FONT_PATH.exists():
    fm.fontManager.addfont(str(_FONT_PATH))
    _font_name = fm.FontProperties(fname=str(_FONT_PATH)).get_name()
    matplotlib.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "metropt3" / "MetroPT3(AirCompressor).csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "outputs" / "figures"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ANALOG_COLS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Motor_current", "Oil_temperature"]
DIGITAL_COLS = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
ALL_SENSOR_COLS = ANALOG_COLS + DIGITAL_COLS

# Official failure reports (Start, End) — used as label source, analogous to
# 桃捷「營運通阻資料」Status=2 events in the proposal.
FAILURE_WINDOWS = [
    ("2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]

# How far before a failure's start time the "precursor" window begins.
PRECURSOR_WINDOW = "1h"

# Chronological train/test cutoff: failures #1-#3 (Apr/May/Jun) fall before this
# date and are used for training; failure #4 (Jul 15) and the trailing Aug data
# fall after it and are held out as an unseen future event for testing. This
# avoids the leakage a random row-level split would cause (adjacent precursor
# rows from the same event ending up on both sides).
TRAIN_TEST_CUTOFF = "2020-07-01"

NON_FEATURE_COLS = ["label", "gap_before_s"]
