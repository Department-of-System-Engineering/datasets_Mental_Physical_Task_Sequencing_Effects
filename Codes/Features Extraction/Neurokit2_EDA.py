# =========================================================
# EDA feature extraction per segment with NeuroKit2
# ---------------------------------------------------------
# - Any Empatica-style EDA file with columns: 'unix_timestamp', 'eda'
# - unix_timestamp is UTC (microseconds); converted to Europe/Budapest
# - Segments: baseline, S1..S8 via local timestamps
# - Features:
#     * NeuroKit2 interval-related EDA features
#     * Descriptive stats for EDA_Raw, EDA_Clean, EDA_Tonic, EDA_Phasic
#     * Per-SCR aggregates (Amplitude, RiseTime, Recovery) at SCR peaks
# - Output: Excel file with one row per segment
# =========================================================

import os
import numpy as np
import pandas as pd
import neurokit2 as nk


# =========================================================
# 0) USER INPUTS (EDIT THESE)
# =========================================================

# Path to the EDA file for ONE participant
# Can be .csv or .xlsx; must contain columns: 'unix_timestamp', 'eda'
eda_file = r"C:\Users\LEGION\Desktop\Data\eda1.xlsx"   # TODO: adjust filename / extension

# Participant identifier (will appear in the output file)
participant_id = "P01"                                # TODO: change per participant

# Sampling frequency of Empatica EDA (Hz)
FS_EDA = 4

# ---- Segment boundaries (same as for ECG) ----
# Format: "YYYY-MM-DD  hh:mm:ss AM/PM"
# These are LOCAL times in Europe/Budapest (i.e., what you wrote down during the experiment).
# Fill in baseline + S1..S8 for each participant.

segment_times_str = {
    
     "baseline": ("2025-03-17  10:16:57 AM", "2025-03-17  10:20:58 AM"),
     "S1"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S2"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S3"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S4"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S5"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S6"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S7"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
     "S8"      : ("2025-03-17  10:21:55 AM", "2025-03-17  10:25:56 AM"),
}


# =========================================================
# 1) Load EDA file
# =========================================================

if not os.path.exists(eda_file):
    raise FileNotFoundError(f"EDA file not found: {eda_file}")

ext = os.path.splitext(eda_file)[1].lower()

if ext in [".csv", ".txt"]:
    df = pd.read_csv(eda_file)
elif ext in [".xlsx", ".xls"]:
    df = pd.read_excel(eda_file)
else:
    raise ValueError(f"Unsupported file extension: {ext}. Use .csv or .xlsx/.xls")

if "unix_timestamp" not in df.columns or "eda" not in df.columns:
    raise ValueError("EDA file must contain 'unix_timestamp' and 'eda' columns.")

n_samples = len(df)
print(f"Loaded EDA: {n_samples} samples")


# =========================================================
# 2) Build local datetime axis from UTC unix_timestamp
# =========================================================

# unix_timestamp is UTC in microseconds -> convert first sample to UTC datetime
start_utc_us = int(float(df["unix_timestamp"].iloc[0]))
start_utc = pd.to_datetime(start_utc_us, unit="us", utc=True)

# Convert to Europe/Budapest (handles UTC+1 at that date)
start_local = start_utc.tz_convert("Europe/Budapest")

print("EDA recording start (UTC) :", start_utc)
print("EDA recording start (local):", start_local)

# Build local time vector at FS_EDA
time_offsets = pd.to_timedelta(np.arange(n_samples) / FS_EDA, unit="s")
time_local = start_local + time_offsets

# Store as naive local datetimes (no timezone) to match your input strings
df["LocalTime"] = time_local.tz_localize(None)

print("EDA recording ends (local):", df["LocalTime"].iloc[-1])


# =========================================================
# 3) Convert segment times strings to datetimes
# =========================================================

if len(segment_times_str) == 0:
    raise ValueError("segment_times_str is empty. Fill it with your baseline and S1–S8 times.")

segment_times = {}
for seg_name, (start_str, end_str) in segment_times_str.items():
    start_dt = pd.to_datetime(start_str)  # local naive datetime
    end_dt = pd.to_datetime(end_str)

    if end_dt <= start_dt:
        raise ValueError(f"End time must be after start time for segment '{seg_name}'.")

    segment_times[seg_name] = (start_dt, end_dt)

print("\nSegments defined (local):")
for seg, (s, e) in segment_times.items():
    print(f"  {seg}: {s}  -->  {e}")


# =========================================================
# 4) Helper: process a single EDA segment with NeuroKit2
# =========================================================

def process_eda_segment(eda_segment, sampling_rate):
    """
    eda_segment : 1D numpy array or list of EDA samples (µS)
    sampling_rate : int, Hz

    Returns: pandas Series with EDA features for this segment.
    """
    if len(eda_segment) < sampling_rate * 5:
        print(
            f"  [Warning] Segment contains only {len(eda_segment)} samples "
            f"(~{len(eda_segment)/sampling_rate:.1f}s). Results may be unreliable."
        )

    # 1) EDA processing: cleaning, tonic/phasic decomposition, SCR detection
    signals, info = nk.eda_process(eda_segment, sampling_rate=sampling_rate)

    # 2) Interval-related EDA analysis: official NeuroKit2 segment-level features
    features_df = nk.eda_analyze(
        signals,
        sampling_rate=sampling_rate,
        method="interval-related"
    )

    # Single-row result -> Series
    features = features_df.iloc[0].copy()

    # -----------------------------------------------------
    # 3) EXTRA: descriptive stats for EDA channels
    # -----------------------------------------------------
    for col in ["EDA_Raw", "EDA_Clean", "EDA_Tonic", "EDA_Phasic"]:
        if col in signals.columns:
            x = signals[col].values.astype(float)
            features[f"{col}_Mean"] = float(np.nanmean(x))
            features[f"{col}_SD"]   = float(np.nanstd(x))
            features[f"{col}_Min"]  = float(np.nanmin(x))
            features[f"{col}_Max"]  = float(np.nanmax(x))

    # -----------------------------------------------------
    # 4) EXTRA: per-SCR features at peaks (Amplitude, RiseTime, Recovery)
    # -----------------------------------------------------
    if "SCR_Peaks" in signals.columns:
        # Define which SCR-related vectors to aggregate
        scr_feature_cols = ["SCR_Amplitude", "SCR_RiseTime", "SCR_Recovery"]

        # loop over each SCR variable
        for scr_col in scr_feature_cols:
            if scr_col not in signals.columns:
                continue

            # values at SCR peaks only
            scr_series = signals.loc[signals["SCR_Peaks"] == 1, scr_col].dropna()
            n_valid = scr_series.shape[0]

            # store count of valid peak-level values (separate from SCR_Peaks_N)
            features[f"{scr_col}_N_ValidPeaks"] = int(n_valid)

            if n_valid > 0:
                features[f"{scr_col}_Mean"]   = float(scr_series.mean())
                features[f"{scr_col}_Median"] = float(scr_series.median())
                features[f"{scr_col}_SD"]     = float(scr_series.std())
                features[f"{scr_col}_Min"]    = float(scr_series.min())
                features[f"{scr_col}_Max"]    = float(scr_series.max())
            else:
                # No valid peaks for this SCR variable in this segment
                features[f"{scr_col}_Mean"]   = np.nan
                features[f"{scr_col}_Median"] = np.nan
                features[f"{scr_col}_SD"]     = np.nan
                features[f"{scr_col}_Min"]    = np.nan
                features[f"{scr_col}_Max"]    = np.nan

    # -----------------------------------------------------
    # 5) Flatten any 1-element arrays/lists ([[x]] -> x)
    # -----------------------------------------------------
    for key, val in features.items():
        if isinstance(val, (np.ndarray, list)):
            arr = np.array(val)
            if arr.size == 1:
                features[key] = float(arr.reshape(-1)[0])

    return features


# =========================================================
# 5) Loop over segments: subset, process, collect features
# =========================================================

all_results = []  # list of Series

for seg_name, (start_dt, end_dt) in segment_times.items():
    print(f"\nProcessing EDA segment: {seg_name}")

    mask = (df["LocalTime"] >= start_dt) & (df["LocalTime"] < end_dt)
    seg_df = df.loc[mask].copy()

    if seg_df.empty:
        print(
            f"  [Warning] No EDA data found for segment '{seg_name}' "
            f"between {start_dt} and {end_dt}. Skipping."
        )
        continue

    eda_signal = seg_df["eda"].values

    print(
        f"  Samples in segment: {len(eda_signal)} "
        f"(~{len(eda_signal)/FS_EDA:.2f} seconds at {FS_EDA} Hz)"
    )

    # NeuroKit2 EDA processing for this segment
    features = process_eda_segment(eda_signal, sampling_rate=FS_EDA)

    duration_minutes = (end_dt - start_dt).total_seconds() / 60.0
    features["SCR_Peaks_Mean"] = features["SCR_Peaks_N"] / duration_minutes

    # Add metadata
    features["Participant"] = participant_id
    features["Segment"] = seg_name

    all_results.append(features)


# =========================================================
# 6) Build final features table and export to Excel
# =========================================================

if len(all_results) == 0:
    raise RuntimeError("No EDA segments were processed successfully. Check your timestamps.")

features_df = pd.DataFrame(all_results)

# Put metadata first
meta_cols = ["Participant", "Segment"]
other_cols = [c for c in features_df.columns if c not in meta_cols]
features_df = features_df[meta_cols + other_cols]

# Sort by participant and segment
features_df = features_df.sort_values(["Participant", "Segment"]).reset_index(drop=True)

# Export to Excel in the same folder as the input file
output_dir = os.path.dirname(eda_file)
output_file = os.path.join(output_dir, f"EDA_features_{participant_id}.xlsx")

features_df.to_excel(output_file, index=False)
print(f"\nSaved EDA features to: {output_file}")
