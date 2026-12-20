# =========================================================
# Non-physiological LMM analysis (segment-aware) + NASA-TLX session-level fix
# ---------------------------------------------------------
# Your correction:
#   - NASA-TLX (and its subscales) are NOT segment-based.
#     They are recorded ONCE per session: one set for Continuous, one for Alternating.
#   - ISA and arithmetic performance (M_Correct*, M_Errors*) are mental-block based:
#       Continuous: CM1, CM2   (ISA 1, ISA 2, M_Correct1/2, M_Errors1/2)
#       Alternating: AM1, AM2
#   - Physical counts (P_Num1/2) are physical-block based:
#       Continuous: CP1, CP2
#       Alternating: AP1, AP2
#
# What this script does:
#   A) Loads the two non-phys Excel files.
#   B) Builds LONG (participant x segment) tables ONLY for truly segment-based variables:
#        ISA, M_Correct, M_Errors, P_Num
#   C) For each variable, fits Segment-LMM where possible, then tests all feasible contrasts
#      among the segments present (pairwise). Uses Wald tests + BH-FDR.
#   D) Separately, analyzes NASA-TLX as SESSION-level data only (C vs A) using LMM:
#        NASA_value ~ Session + (1|Participant)
#      and reports the C vs A difference.
#   E) Exports everything to one Excel workbook.
#
# Random vs fixed effects:
#   - Segment-LMM: fixed = Segment; random = (1|Participant)
#   - NASA session-LMM: fixed = Session (C vs A); random = (1|Participant)
# =========================================================

import os
import warnings
import numpy as np
import pandas as pd

import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats

warnings.filterwarnings("ignore")

# =========================================================
# 0) USER INPUTS
# =========================================================
# Place both input workbooks next to this script, or set BASE_DIR to their folder.
BASE_DIR = r"F:\A. Research\3rd_paper_workload_distribution\Analyses_final_v\Figures"

FILE_CONT = os.path.join(BASE_DIR, "MMPP_PPMM_Non_Physiological Features.xlsx")
FILE_ALT  = os.path.join(BASE_DIR, "MPMP_Non_Physiological Features.xlsx")

OUT_XLSX  = os.path.join(BASE_DIR, "NonPhys_LMM_Contrasts_SegmentAndNASA.xlsx")

# MixedLM optimizer attempts
OPTIMIZERS = ["lbfgs", "powell", "nm"]

# Which NASA columns to look for (case-insensitive matching)
NASA_COLS_CANON = [
    "Mental", "Physical", "Temporal", "Performance", "Effort", "Frustration", "Work Load"
]

# =========================================================
# 1) HELPERS
# =========================================================

def safe_numeric(x):
    return pd.to_numeric(x, errors="coerce")


def load_excel(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    # normalize participant id to string (stable merge)
    if "Participant" in df.columns:
        df["Participant"] = df["Participant"].astype(str).str.strip()
    return df


def require_cols(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"{name} is missing columns: {miss}. Found: {df.columns.tolist()[:30]}")


def find_nasa_columns(df):
    """Return mapping canonical_name -> actual_column_name if present."""
    low = {str(c).strip().lower(): c for c in df.columns}
    out = {}
    for canon in NASA_COLS_CANON:
        key = canon.strip().lower()
        if key in low:
            out[canon] = low[key]
    return out


def build_segment_long(df_cont, df_alt):
    """Build segment-based long table for ISA, M_Correct, M_Errors, P_Num."""

    # required identifiers
    require_cols(df_cont, ["Participant"], "Continuous file")
    require_cols(df_alt,  ["Participant"], "Alternating file")

    # columns (use .get so missing columns become NaN, and we will drop impossible contrasts later)
    def cont_rows(r):
        return [
            # mental (continuous)
            {"Participant": r["Participant"], "Segment": "CM1", "ISA": r.get("ISA 1", np.nan),
             "M_Correct": r.get("M_Correct1", np.nan), "M_Errors": r.get("M_Errors1", np.nan), "P_Num": np.nan},
            {"Participant": r["Participant"], "Segment": "CM2", "ISA": r.get("ISA 2", np.nan),
             "M_Correct": r.get("M_Correct2", np.nan), "M_Errors": r.get("M_Errors2", np.nan), "P_Num": np.nan},
            # physical (continuous)
            {"Participant": r["Participant"], "Segment": "CP1", "ISA": np.nan,
             "M_Correct": np.nan, "M_Errors": np.nan, "P_Num": r.get("P_Num1", np.nan)},
            {"Participant": r["Participant"], "Segment": "CP2", "ISA": np.nan,
             "M_Correct": np.nan, "M_Errors": np.nan, "P_Num": r.get("P_Num2", np.nan)},
        ]

    def alt_rows(r):
        return [
            # mental (alternating)
            {"Participant": r["Participant"], "Segment": "AM1", "ISA": r.get("ISA 1", np.nan),
             "M_Correct": r.get("M_Correct1", np.nan), "M_Errors": r.get("M_Errors1", np.nan), "P_Num": np.nan},
            {"Participant": r["Participant"], "Segment": "AM2", "ISA": r.get("ISA 2", np.nan),
             "M_Correct": r.get("M_Correct2", np.nan), "M_Errors": r.get("M_Errors2", np.nan), "P_Num": np.nan},
            # physical (alternating)
            {"Participant": r["Participant"], "Segment": "AP1", "ISA": np.nan,
             "M_Correct": np.nan, "M_Errors": np.nan, "P_Num": r.get("P_Num1", np.nan)},
            {"Participant": r["Participant"], "Segment": "AP2", "ISA": np.nan,
             "M_Correct": np.nan, "M_Errors": np.nan, "P_Num": r.get("P_Num2", np.nan)},
        ]

    rows = []
    for _, r in df_cont.iterrows():
        rows.extend(cont_rows(r))
    for _, r in df_alt.iterrows():
        rows.extend(alt_rows(r))

    out = pd.DataFrame(rows)

    # numeric coercion
    for c in ["ISA", "M_Correct", "M_Errors", "P_Num"]:
        out[c] = safe_numeric(out[c])

    # keep only rows where at least one segment-variable is present
    keep_mask = out[["ISA", "M_Correct", "M_Errors", "P_Num"]].notna().any(axis=1)
    out = out.loc[keep_mask].copy()

    return out


def fit_mixedlm_segment(d, reference_segment):
    """Value ~ C(Segment, Treatment(reference=ref)) + (1|Participant)"""
    d = d.dropna(subset=["Participant", "Segment", "Value"]).copy()
    if d["Participant"].nunique() < 8:
        return None

    segs = sorted(d["Segment"].astype(str).unique())
    if reference_segment not in segs:
        reference_segment = segs[0]

    d["Segment"] = pd.Categorical(d["Segment"], categories=segs, ordered=True)

    formula = f"Value ~ C(Segment, Treatment(reference='{reference_segment}'))"

    for method in OPTIMIZERS:
        try:
            res = smf.mixedlm(formula, d, groups=d["Participant"]).fit(
                reml=False, method=method, maxiter=3000, disp=False
            )
            res._optimizer_used = method
            res._segment_reference = reference_segment
            res._segment_levels = segs
            return res
        except Exception:
            continue
    return None


def build_L_for_mean(res, seg, ref):
    """Vector that yields mean(seg) under treatment coding with reference=ref."""
    params = list(res.params.index)
    v = np.zeros(len(params), dtype=float)
    v[params.index("Intercept")] = 1.0
    if seg != ref:
        term = f"C(Segment, Treatment(reference='{ref}'))[T.{seg}]"
        if term in params:
            v[params.index(term)] = 1.0
        else:
            return None
    return v


def wald_test(res, L, name):
    beta = res.params.values
    cov  = res.cov_params().values
    est = float(L @ beta)
    var = float(L @ cov @ L.T)
    se  = float(np.sqrt(var)) if var >= 0 else np.nan
    z   = est / se if (se is not None and np.isfinite(se) and se > 0) else np.nan
    p   = 2 * (1 - stats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    return {
        "Contrast": name, "Estimate": est, "SE": se, "z": z, "p": p,
        "CI_low": est - 1.96 * se, "CI_high": est + 1.96 * se,
    }


def run_all_pairwise_contrasts_segment_lmm(df_long, outcome_col, preferred_ref=None):
    """Fit Segment-LMM on available segments for this outcome, then test all feasible pairwise differences."""
    d = df_long[["Participant", "Segment", outcome_col]].rename(columns={outcome_col: "Value"}).copy()
    d["Value"] = safe_numeric(d["Value"])
    d = d.dropna(subset=["Value"]).copy()

    if d.empty:
        return None, pd.DataFrame()

    segs = sorted(d["Segment"].astype(str).unique())
    if len(segs) < 2:
        return None, pd.DataFrame()

    ref = preferred_ref if (preferred_ref in segs) else segs[0]
    res = fit_mixedlm_segment(d, reference_segment=ref)
    if res is None:
        return None, pd.DataFrame()

    ref = getattr(res, "_segment_reference", segs[0])

    # all pairwise contrasts: mean(B) - mean(A)
    rows = []
    for a in segs:
        for b in segs:
            if a == b:
                continue
            va = build_L_for_mean(res, a, ref)
            vb = build_L_for_mean(res, b, ref)
            if va is None or vb is None:
                continue
            L = vb - va
            rows.append(wald_test(res, L, name=f"{b}_vs_{a}"))

    out = pd.DataFrame(rows)
    if not out.empty:
        out["Outcome"] = outcome_col
        out["RefSegment"] = ref
        out["Optimizer"] = getattr(res, "_optimizer_used", "")
        out["Converged"] = bool(getattr(res, "converged", True))
        out["N_rows"] = int(len(d))
        out["N_participants"] = int(d["Participant"].nunique())
        # Each unordered pair is present in both directions with the same two-sided p.
        # This gives the same BH adjustment as the six distinct pairs for four blocks.
        out["p_FDR"] = multipletests(out["p"].fillna(1.0), method="fdr_bh")[1]
        out = out.sort_values(["p_FDR", "p"]).reset_index(drop=True)

    return res, out


def build_nasa_session_table(df_cont, df_alt):
    """Build participant x session table for NASA (session-level only)."""
    mapC = find_nasa_columns(df_cont)
    mapA = find_nasa_columns(df_alt)

    # If no NASA columns exist, return empty
    if len(mapC) == 0 and len(mapA) == 0:
        return pd.DataFrame(), mapC, mapA

    rows = []

    # Continuous
    for _, r in df_cont.iterrows():
        row = {"Participant": str(r["Participant"]).strip(), "Session": "C"}
        for canon, actual in mapC.items():
            row["NASA_" + canon.replace(" ", "")] = r.get(actual, np.nan)
        rows.append(row)

    # Alternating
    for _, r in df_alt.iterrows():
        row = {"Participant": str(r["Participant"]).strip(), "Session": "A"}
        for canon, actual in mapA.items():
            row["NASA_" + canon.replace(" ", "")] = r.get(actual, np.nan)
        rows.append(row)

    out = pd.DataFrame(rows)

    # Coerce NASA columns to numeric
    for c in out.columns:
        if c.startswith("NASA_"):
            out[c] = safe_numeric(out[c])

    return out, mapC, mapA


def fit_nasa_lmm(nasa_df, nasa_col):
    """NASA_value ~ C(Session, Treatment(reference='A')) + (1|Participant)"""
    d = nasa_df[["Participant", "Session", nasa_col]].rename(columns={nasa_col: "Value"}).copy()
    d["Value"] = safe_numeric(d["Value"])
    d = d.dropna(subset=["Value"]).copy()
    if d["Participant"].nunique() < 8:
        return None

    d["Session"] = pd.Categorical(d["Session"], categories=["A", "C"], ordered=True)  # reference=A

    formula = "Value ~ C(Session, Treatment(reference='A'))"

    for method in OPTIMIZERS:
        try:
            res = smf.mixedlm(formula, d, groups=d["Participant"]).fit(
                reml=False, method=method, maxiter=3000, disp=False
            )
            res._optimizer_used = method
            return res
        except Exception:
            continue
    return None


def extract_nasa_effect(res):
    """Return estimate/pvalue for C vs A."""
    if res is None:
        return None
    params = res.params
    b = float(params.get("C(Session, Treatment(reference='A'))[T.C]", np.nan))
    se = float(res.bse.get("C(Session, Treatment(reference='A'))[T.C]", np.nan))
    p = float(res.pvalues.get("C(Session, Treatment(reference='A'))[T.C]", np.nan))
    return {
        "b_C_vs_A": b, "se": se, "p": p,
        "CI_low": b - 1.96 * se, "CI_high": b + 1.96 * se,
        "Optimizer": getattr(res, "_optimizer_used", ""),
        "Converged": bool(getattr(res, "converged", True)),
    }


# =========================================================
# 2) LOAD FILES
# =========================================================
cont = load_excel(FILE_CONT)
alt  = load_excel(FILE_ALT)

# =========================================================
# 3) SEGMENT-BASED VARIABLES (ISA / performance / physical count)
# =========================================================
seg_long = build_segment_long(cont, alt)

segment_results = []
segment_models_info = []

# Preferred references (if present): mental -> CM1, physical -> CP1
preferred_ref_by_outcome = {
    "ISA": "CM1",
    "M_Correct": "CM1",
    "M_Errors": "CM1",
    "P_Num": "CP1",
}

for outcome in ["ISA", "M_Correct", "M_Errors", "P_Num"]:
    res, out_df = run_all_pairwise_contrasts_segment_lmm(seg_long, outcome, preferred_ref=preferred_ref_by_outcome.get(outcome))
    if out_df is not None and not out_df.empty:
        segment_results.append(out_df)
        segment_models_info.append({
            "Outcome": outcome,
            "RefSegment": out_df["RefSegment"].iloc[0],
            "SegmentsUsed": ", ".join(sorted(seg_long.loc[seg_long[outcome].notna(), "Segment"].astype(str).unique())),
            "Optimizer": out_df["Optimizer"].iloc[0],
            "Converged": bool(out_df["Converged"].iloc[0]),
            "N_participants": int(out_df["N_participants"].iloc[0]),
            "N_rows": int(out_df["N_rows"].iloc[0]),
        })

segment_results_df = pd.concat(segment_results, ignore_index=True) if len(segment_results) else pd.DataFrame()
segment_models_info_df = pd.DataFrame(segment_models_info)

# =========================================================
# 4) NASA SESSION-LEVEL VARIABLES (C vs A only)
# =========================================================
nasa_df, mapC, mapA = build_nasa_session_table(cont, alt)

nasa_results = []
if not nasa_df.empty:
    nasa_cols = [c for c in nasa_df.columns if c.startswith("NASA_")]

    for col in nasa_cols:
        res = fit_nasa_lmm(nasa_df, col)
        eff = extract_nasa_effect(res)
        if eff is None:
            continue
        row = {"NASA_Scale": col, **eff}
        nasa_results.append(row)

nasa_results_df = pd.DataFrame(nasa_results)
if not nasa_results_df.empty:
    nasa_results_df["p_FDR"] = multipletests(nasa_results_df["p"].fillna(1.0), method="fdr_bh")[1]
    nasa_results_df = nasa_results_df.sort_values(["p_FDR", "p"]).reset_index(drop=True)

# =========================================================
# 5) EXPORT
# =========================================================
os.makedirs(BASE_DIR, exist_ok=True)

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
    # Raw tables
    cont.to_excel(xw, sheet_name="Raw_Continuous", index=False)
    alt.to_excel(xw, sheet_name="Raw_Alternating", index=False)

    # Segment-long
    seg_long.to_excel(xw, sheet_name="SegmentLong", index=False)

    # Segment LMM contrasts
    if not segment_models_info_df.empty:
        segment_models_info_df.to_excel(xw, sheet_name="SegmentLMM_Info", index=False)
    if not segment_results_df.empty:
        segment_results_df.to_excel(xw, sheet_name="SegmentLMM_Contrasts", index=False)
        # Select the manuscript contrasts after adjustment, preserving their p_FDR.
        order = ["CM2_vs_CM1", "AM2_vs_AM1", "CM1_vs_AM1", "CM2_vs_AM2",
                 "CP2_vs_CP1", "AP2_vs_AP1", "CP1_vs_AP1", "CP2_vs_AP2"]
        planned = segment_results_df.loc[segment_results_df["Contrast"].isin(order)].copy()
        planned["order"] = planned["Contrast"].map({name: i for i, name in enumerate(order)})
        planned = planned.sort_values(["Outcome", "order"])
        planned["Contrast"] = planned["Contrast"].str.replace("_vs_", " vs ", regex=False)
        columns = ["Outcome", "Contrast", "Estimate", "SE", "CI_low", "CI_high", "p", "p_FDR"]
        planned[columns].to_excel(xw, sheet_name="PlannedContrasts_95CI", index=False)

    # NASA session-level
    if not nasa_df.empty:
        nasa_df.to_excel(xw, sheet_name="NASA_SessionTable", index=False)
        pd.DataFrame({
            "NASA_cols_in_cont": [", ".join(mapC.keys())],
            "NASA_cols_in_alt":  [", ".join(mapA.keys())],
        }).to_excel(xw, sheet_name="NASA_ColumnMap", index=False)

    if not nasa_results_df.empty:
        nasa_results_df.to_excel(xw, sheet_name="NASA_LMM_C_vs_A", index=False)

print("Saved:", OUT_XLSX)
print("Segment-based outcomes analyzed:", ["ISA", "M_Correct", "M_Errors", "P_Num"])
if not segment_models_info_df.empty:
    print("Segment-LMM fitted for:")
    print(segment_models_info_df[["Outcome", "SegmentsUsed", "RefSegment", "N_participants"]])
else:
    print("No Segment-LMM results were produced (likely missing data).")

if not nasa_results_df.empty:
    print("NASA session-level LMM done for:", len(nasa_results_df), "scales")
else:
    print("No NASA columns detected (or insufficient data) — skipping NASA LMM.")
