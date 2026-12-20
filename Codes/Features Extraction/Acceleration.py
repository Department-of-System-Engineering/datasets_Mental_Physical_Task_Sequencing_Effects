import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch


# =========================================================
# 0) USER INPUTS (EDIT THESE)
# =========================================================

acc_file = r"C:\Users\LEGION\Desktop\Data\accelerometer1.xlsx"   # input
participant_id = "P01"
FS_ACC = 64  # Hz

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

# Feature parameters
HP_CUTOFF_HZ = 0.25      # high-pass cutoff to remove gravity/slow drift
STILL_THRESH_G = 0.02    # stillness threshold on dynamic magnitude (g)
BAND_LOW_HZ = 0.5
BAND_HIGH_HZ = 5.0


# =========================================================
# 1) Load ACC file and build LocalTime (UTC -> Europe/Budapest)
# =========================================================

if not os.path.exists(acc_file):
    raise FileNotFoundError(f"ACC file not found: {acc_file}")

ext = os.path.splitext(acc_file)[1].lower()
if ext in [".xlsx", ".xls"]:
    df = pd.read_excel(acc_file)
elif ext in [".csv", ".txt"]:
    df = pd.read_csv(acc_file)
else:
    raise ValueError(f"Unsupported file extension: {ext}")

required_cols = {"unix_timestamp", "x", "y", "z"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"ACC file must contain {required_cols}. Found: {set(df.columns)}")

df["TimeUTC"] = pd.to_datetime(df["unix_timestamp"], unit="us", utc=True)
df["LocalTime"] = df["TimeUTC"].dt.tz_convert("Europe/Budapest").dt.tz_localize(None)

print("ACC recording starts (local):", df["LocalTime"].min())
print("ACC recording ends   (local):", df["LocalTime"].max())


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
# 3) Helpers for ACC features
# =========================================================

def highpass_filter(x, fs, cutoff_hz, order=4):
    if len(x) < (fs * 2):  # too short
        return x.astype(float)
    nyq = 0.5 * fs
    w = cutoff_hz / nyq
    b, a = butter(order, w, btype="highpass")
    return filtfilt(b, a, x.astype(float))

def bandpower_from_psd(f, pxx, fmin, fmax):
    mask = (f >= fmin) & (f <= fmax)
    if not np.any(mask):
        return np.nan
    return float(np.trapz(pxx[mask], f[mask]))

def spectral_entropy(pxx):
    p = np.asarray(pxx, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return np.nan
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)))


def process_acc_segment(seg_df, fs):
    """
    seg_df has columns x,y,z for one segment
    returns dict of segment-level features
    """
    x = seg_df["x"].to_numpy(dtype=float)
    y = seg_df["y"].to_numpy(dtype=float)
    z = seg_df["z"].to_numpy(dtype=float)

    # Raw magnitude (in g units for Empatica ACC)
    mag = np.sqrt(x*x + y*y + z*z)

    # ENMO (classic): max(mag - 1g, 0)
    enmo = np.maximum(mag - 1.0, 0.0)

    # High-pass each axis to remove gravity/slow drift (dynamic movement)
    x_hp = highpass_filter(x, fs, HP_CUTOFF_HZ)
    y_hp = highpass_filter(y, fs, HP_CUTOFF_HZ)
    z_hp = highpass_filter(z, fs, HP_CUTOFF_HZ)
    mag_dyn = np.sqrt(x_hp*x_hp + y_hp*y_hp + z_hp*z_hp)

    # Jerk from dynamic magnitude (approx derivative)
    if len(mag_dyn) > 1:
        jerk = np.diff(mag_dyn) * fs
        jerk_abs = np.abs(jerk)
    else:
        jerk_abs = np.array([np.nan])

    # Stillness percentage
    still_pct = float(np.mean(mag_dyn < STILL_THRESH_G) * 100.0)

    feats = {}

    # --- Raw magnitude summaries
    feats["ACC_VM_Mean"] = float(np.nanmean(mag))
    feats["ACC_VM_SD"]   = float(np.nanstd(mag))
    feats["ACC_VM_Min"]  = float(np.nanmin(mag))
    feats["ACC_VM_Max"]  = float(np.nanmax(mag))
    feats["ACC_VM_P95"]  = float(np.nanpercentile(mag, 95))

    # --- ENMO summaries
    feats["ACC_ENMO_Mean"] = float(np.nanmean(enmo))
    feats["ACC_ENMO_SD"]   = float(np.nanstd(enmo))
    feats["ACC_ENMO_P95"]  = float(np.nanpercentile(enmo, 95))
    feats["ACC_ENMO_P99"]  = float(np.nanpercentile(enmo, 99))

    # --- Dynamic magnitude summaries
    feats["ACC_DynMag_Mean"] = float(np.nanmean(mag_dyn))
    feats["ACC_DynMag_SD"]   = float(np.nanstd(mag_dyn))
    feats["ACC_DynMag_P95"]  = float(np.nanpercentile(mag_dyn, 95))
    feats["ACC_StillnessPct"] = still_pct

    # --- Jerk summaries
    feats["ACC_JerkAbs_Mean"] = float(np.nanmean(jerk_abs))
    feats["ACC_JerkAbs_SD"]   = float(np.nanstd(jerk_abs))
    feats["ACC_JerkAbs_P95"]  = float(np.nanpercentile(jerk_abs, 95))

    # --- Simple axis coupling (optional but useful)
    feats["ACC_Corr_XY"] = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan
    feats["ACC_Corr_XZ"] = float(np.corrcoef(x, z)[0, 1]) if len(x) > 2 else np.nan
    feats["ACC_Corr_YZ"] = float(np.corrcoef(y, z)[0, 1]) if len(x) > 2 else np.nan

    # --- Frequency-domain features on dynamic magnitude
    # Welch PSD
    if len(mag_dyn) >= fs * 10:
        f, pxx = welch(mag_dyn, fs=fs, nperseg=min(len(mag_dyn), fs * 8))
        # Dominant frequency in a reasonable motion band
        band = (f >= BAND_LOW_HZ) & (f <= BAND_HIGH_HZ)  # 0.5–5 Hz
        if np.any(band):
           f_band = f[band]
           p_band = pxx[band]
           feats["ACC_DominantFreq_Hz"] = float(f_band[np.argmax(p_band)])
        else:
            feats["ACC_DominantFreq_Hz"] = np.nan

        feats["ACC_BandPower_0p5_5Hz"] = bandpower_from_psd(f, pxx, BAND_LOW_HZ, BAND_HIGH_HZ)
        feats["ACC_SpectralEntropy"] = spectral_entropy(pxx)
    else:
        feats["ACC_DominantFreq_Hz"] = np.nan
        feats["ACC_BandPower_0p5_5Hz"] = np.nan
        feats["ACC_SpectralEntropy"] = np.nan

    return feats


# =========================================================
# 4) Loop over segments, extract features
# =========================================================

results = []

for seg_name, (start_dt, end_dt) in segment_times.items():
    print(f"\nProcessing ACC segment: {seg_name}")

    mask = (df["LocalTime"] >= start_dt) & (df["LocalTime"] < end_dt)
    seg_df = df.loc[mask].copy()

    if seg_df.empty:
        print(f"  [Warning] No ACC data for '{seg_name}' between {start_dt} and {end_dt}. Skipping.")
        continue

    print(f"  Samples: {len(seg_df)} (~{len(seg_df)/FS_ACC:.2f} s at {FS_ACC} Hz)")

    feats = process_acc_segment(seg_df, fs=FS_ACC)
    feats["Participant"] = participant_id
    feats["Segment"] = seg_name
    results.append(feats)

if len(results) == 0:
    raise RuntimeError("No ACC segments processed. Check timestamps/timezone alignment.")

features_df = pd.DataFrame(results)

# Put metadata first
meta_cols = ["Participant", "Segment"]
other_cols = [c for c in features_df.columns if c not in meta_cols]
features_df = features_df[meta_cols + other_cols]
features_df = features_df.sort_values(["Participant", "Segment"]).reset_index(drop=True)

output_dir = os.path.dirname(acc_file)
output_file = os.path.join(output_dir, f"ACC_features_{participant_id}.xlsx")
features_df.to_excel(output_file, index=False)

print(f"\nSaved ACC features to: {output_file}")



