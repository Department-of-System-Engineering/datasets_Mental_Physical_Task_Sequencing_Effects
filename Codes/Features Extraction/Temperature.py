import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# =========================================================
# 0) USER INPUTS (EDIT THESE)
# =========================================================

temp_file = r"C:\Users\LEGION\Desktop\Data\temperature1.xlsx"
participant_id = "P01"
FS_TEMP = 1  # Hz

# Segment boundaries (LOCAL time Europe/Budapest)
segment_times_str = {
     "baseline": ("2025-03-21  11:22:24 AM", "2025-03-21  11:24:24 AM"),
     "S1"      : ("2025-03-21  11:27:03 AM", "2025-03-21  11:31:03 AM"),
     "S2"      : ("2025-03-21  11:31:27 AM", "2025-03-21  11:35:27 AM"),
     "S3"      : ("2025-03-21  11:35:36 AM", "2025-03-21  11:39:36 AM"),
     "S4"      : ("2025-03-21  11:39:59 AM", "2025-03-21  11:43:59 AM"),
     "S5"      : ("2025-03-21  11:53:57 AM", "2025-03-21  11:57:57 AM"),
     "S6"      : ("2025-03-21  11:57:57 AM", "2025-03-21  12:01:58 PM"),
     "S7"      : ("2025-03-21  12:02:12 PM", "2025-03-21  12:06:12 PM"),
     "S8"      : ("2025-03-21  12:06:16 PM", "2025-03-21  12:10:16 PM"),
}

# Smoothing (optional)
USE_SMOOTHING = True
SAVGOL_WINDOW = 11   # seconds (must be odd). At 1 Hz => 11 samples
SAVGOL_POLY = 2


# =========================================================
# 1) Load TEMP file and build LocalTime (UTC -> Europe/Budapest)
# =========================================================

if not os.path.exists(temp_file):
    raise FileNotFoundError(f"TEMP file not found: {temp_file}")

ext = os.path.splitext(temp_file)[1].lower()
if ext in [".xlsx", ".xls"]:
    df = pd.read_excel(temp_file)
elif ext in [".csv", ".txt"]:
    df = pd.read_csv(temp_file)
else:
    raise ValueError(f"Unsupported file extension: {ext}")

required_cols = {"unix_timestamp", "temperature"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"TEMP file must contain {required_cols}. Found: {set(df.columns)}")

df["TimeUTC"] = pd.to_datetime(df["unix_timestamp"], unit="us", utc=True)
df["LocalTime"] = df["TimeUTC"].dt.tz_convert("Europe/Budapest").dt.tz_localize(None)

print("TEMP recording starts (local):", df["LocalTime"].min())
print("TEMP recording ends   (local):", df["LocalTime"].max())


# =========================================================
# 2) Convert segment times
# =========================================================

if len(segment_times_str) == 0:
    raise ValueError("segment_times_str is empty. Fill it with baseline and S1–S8.")

segment_times = {}
for seg_name, (start_str, end_str) in segment_times_str.items():
    start_dt = pd.to_datetime(start_str)
    end_dt = pd.to_datetime(end_str)
    if end_dt <= start_dt:
        raise ValueError(f"End time must be after start time for segment '{seg_name}'.")
    segment_times[seg_name] = (start_dt, end_dt)

print("\nSegments defined (local):")
for seg, (s, e) in segment_times.items():
    print(f"  {seg}: {s}  -->  {e}")


# =========================================================
# 3) Helper: process temperature segment
# =========================================================

def process_temp_segment(temp_values, fs):
    x = np.asarray(temp_values, dtype=float)

    # Optional smoothing (helps reduce sensor noise)
    x_use = x.copy()
    if USE_SMOOTHING and len(x_use) >= SAVGOL_WINDOW and (SAVGOL_WINDOW % 2 == 1):
        x_use = savgol_filter(x_use, window_length=SAVGOL_WINDOW, polyorder=SAVGOL_POLY)

    # Time axis (seconds)
    t = np.arange(len(x_use)) / fs

    feats = {}
    feats["TEMP_Mean"] = float(np.nanmean(x_use))
    feats["TEMP_SD"]   = float(np.nanstd(x_use))
    feats["TEMP_Min"]  = float(np.nanmin(x_use))
    feats["TEMP_Max"]  = float(np.nanmax(x_use))
    feats["TEMP_Range"] = float(feats["TEMP_Max"] - feats["TEMP_Min"])

    # Linear slope (degC per second)
    if len(x_use) >= 2:
        slope = np.polyfit(t, x_use, 1)[0]
        feats["TEMP_Slope_per_s"] = float(slope)
        feats["TEMP_Slope_per_min"] = float(slope * 60.0)
    else:
        feats["TEMP_Slope_per_s"] = np.nan
        feats["TEMP_Slope_per_min"] = np.nan

    # Derivative dynamics
    if len(x_use) >= 2:
        dx = np.diff(x_use) * fs  # degC per second
        feats["TEMP_DerivAbs_Mean"] = float(np.nanmean(np.abs(dx)))
        feats["TEMP_DerivAbs_Max"]  = float(np.nanmax(np.abs(dx)))
        feats["TEMP_Deriv_SD"]      = float(np.nanstd(dx))
    else:
        feats["TEMP_DerivAbs_Mean"] = np.nan
        feats["TEMP_DerivAbs_Max"]  = np.nan
        feats["TEMP_Deriv_SD"]      = np.nan

    return feats


# =========================================================
# 4) Loop over segments, extract features
# =========================================================

results = []

for seg_name, (start_dt, end_dt) in segment_times.items():
    print(f"\nProcessing TEMP segment: {seg_name}")

    mask = (df["LocalTime"] >= start_dt) & (df["LocalTime"] < end_dt)
    seg_df = df.loc[mask].copy()

    if seg_df.empty:
        print(f"  [Warning] No TEMP data for '{seg_name}' between {start_dt} and {end_dt}. Skipping.")
        continue

    print(f"  Samples: {len(seg_df)} (~{len(seg_df)/FS_TEMP:.2f} s at {FS_TEMP} Hz)")

    temp_values = seg_df["temperature"].values
    feats = process_temp_segment(temp_values, fs=FS_TEMP)
    feats["Participant"] = participant_id
    feats["Segment"] = seg_name
    results.append(feats)

if len(results) == 0:
    raise RuntimeError("No TEMP segments processed. Check timestamps/timezone alignment.")

features_df = pd.DataFrame(results)

# Put metadata first
meta_cols = ["Participant", "Segment"]
other_cols = [c for c in features_df.columns if c not in meta_cols]
features_df = features_df[meta_cols + other_cols]
features_df = features_df.sort_values(["Participant", "Segment"]).reset_index(drop=True)

output_dir = os.path.dirname(temp_file)
output_file = os.path.join(output_dir, f"TEMP_features_{participant_id}.xlsx")
features_df.to_excel(output_file, index=False)

print(f"\nSaved TEMP features to: {output_file}")
