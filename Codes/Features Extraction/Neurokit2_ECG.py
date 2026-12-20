import os
import pandas as pd
import neurokit2 as nk
import numpy as np


# =========================================================
# 0) USER INPUTS (EDIT THESE)
# =========================================================

# Path to the ECG text file for ONE participant
ecg_file = r"C:\Users\LEGION\Desktop\Data\ECG.txt"   # TODO: change name per participant if needed

# Participant identifier (for the Excel output)
participant_id = "P01"                               # TODO: change for each participant

# Sampling frequency (Hz)
FS = 130  # as defined in your experiment

# ---- Segment boundaries (copy-paste your timestamps here) ----
# Format: "YYYY-MM-DD  hh:mm:ss AM/PM"
# These MUST match the wall-clock time corresponding to the 'Phone timestamp' column.

segment_times_str = {
    # Example dummy times – REPLACE with your real ones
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

# =========================================================
# 1) Load ECG file and parse timestamps
# =========================================================

if not os.path.exists(ecg_file):
    raise FileNotFoundError(f"ECG file not found: {ecg_file}")

# The file is semicolon-separated with columns:
# 'Phone timestamp'; 'sensor timestamp [ns]'; 'timestamp [ms]'; 'ecg [uV]'
df = pd.read_csv(ecg_file, sep=";")

# Parse the phone timestamp to pandas datetime
df["Phone timestamp"] = pd.to_datetime(df["Phone timestamp"])

# (Optional) sanity check: print first and last timestamps
print("ECG recording starts at:", df["Phone timestamp"].min())
print("ECG recording ends at  :", df["Phone timestamp"].max())

# =========================================================
# 2) Convert your segment times to datetime
# =========================================================

if len(segment_times_str) == 0:
    raise ValueError("segment_times_str is empty. Fill it with your baseline and S1–S8 times.")

segment_times = {}
for seg_name, (start_str, end_str) in segment_times_str.items():
    # pandas can handle "YYYY-MM-DD  hh:mm:ss AM/PM" (even with double space) directly
    start_dt = pd.to_datetime(start_str)
    end_dt = pd.to_datetime(end_str)

    if end_dt <= start_dt:
        raise ValueError(f"End time must be after start time for segment '{seg_name}'.")

    segment_times[seg_name] = (start_dt, end_dt)

print("\nSegments defined:")
for seg, (s, e) in segment_times.items():
    print(f"  {seg}: {s}  -->  {e}")


# =========================================================
# 3) Helper: process a single segment with NeuroKit2
# =========================================================

def process_ecg_segment(ecg_segment, sampling_rate):
    if len(ecg_segment) < sampling_rate * 5:
        print(f"  [Warning] Segment contains only {len(ecg_segment)} samples "
              f"(~{len(ecg_segment)/sampling_rate:.1f}s). Results may be unreliable.")

    # NeuroKit2 processing
    signals, info = nk.ecg_process(ecg_segment, sampling_rate=sampling_rate)

    # Interval-related ECG analysis
    features_df = nk.ecg_analyze(signals, sampling_rate=sampling_rate,
                                 method="interval-related")

    # Take the single-row result as a Series
    features = features_df.iloc[0].copy()

    # 🔧 Flatten any 1-element arrays/lists like [[653.28]] -> 653.28
    for key, val in features.items():
        if isinstance(val, (np.ndarray, list)):
            arr = np.array(val)
            if arr.size == 1:
                features[key] = float(arr.reshape(-1)[0])

    return features



# =========================================================
# 4) Loop over segments: subset data, process, and collect features
# =========================================================

results = []  # list of Series

for seg_name, (start_dt, end_dt) in segment_times.items():
    print(f"\nProcessing segment: {seg_name}")

    # Create mask for this segment based on Phone timestamp
    mask = (df["Phone timestamp"] >= start_dt) & (df["Phone timestamp"] < end_dt)
    seg_df = df.loc[mask].copy()

    if seg_df.empty:
        print(f"  [Warning] No data found for segment '{seg_name}' "
              f"between {start_dt} and {end_dt}. Skipping.")
        continue

    # Extract ECG samples (in microvolts)
    ecg_signal = seg_df["ecg [uV]"].values

    print(f"  Samples in segment: {len(ecg_signal)} "
          f"(~{len(ecg_signal)/FS:.2f} seconds at {FS} Hz)")

    # NeuroKit2 processing for this segment
    features = process_ecg_segment(ecg_signal, sampling_rate=FS)

    # Add metadata (participant & segment)
    features["Participant"] = participant_id
    features["Segment"] = seg_name

    results.append(features)

# =========================================================
# 5) Build final features table and export to Excel
# =========================================================

if len(results) == 0:
    raise RuntimeError("No segments were processed successfully. Check your timestamps.")

features_df = pd.DataFrame(results)

# Put metadata columns first
meta_cols = ["Participant", "Segment"]
other_cols = [c for c in features_df.columns if c not in meta_cols]
features_df = features_df[meta_cols + other_cols]

# Sort by participant and segment label
features_df = features_df.sort_values(["Participant", "Segment"]).reset_index(drop=True)

# Output path
output_dir = os.path.dirname(ecg_file)
output_file = os.path.join(output_dir, f"ECG_features_{participant_id}.xlsx")

features_df.to_excel(output_file, index=False)
print(f"\nSaved features to: {output_file}")
