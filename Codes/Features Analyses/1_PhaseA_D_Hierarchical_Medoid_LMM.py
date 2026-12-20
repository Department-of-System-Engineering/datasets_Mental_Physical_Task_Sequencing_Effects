#!/usr/bin/env python3
"""
PHASE A — Reproducible D-vector feature reduction and exploratory LMM analysis

Changes from original script:
  1. Coverage is computed against ALL participants, before dropping missing values.
  2. Constant-vector exclusion replaces fixed, unit-dependent MIN_VAR_D.
  3. Spearman correlations use pairwise-complete D observations (no median imputation).
  4. Complete-linkage hierarchical clustering on d = 1 - abs(Spearman rho).
  5. A deterministic cluster medoid represents each cluster (not max |median D|).
  6. Retain one representative per cluster: no top-15 effect-based cutoff.
  7. Preserve the original 4 mental, 4 physical, and 6 cross-task contrasts.
  8. Add direct schedule-by-repetition difference-in-differences (DID) tests
     in separate sheets, answering an additional reviewer concern.
  9. Explicit quality control, model-fit audit, unadjusted 95% Wald CIs,
     correction families, and reproducibility metadata in the output.

PHASE B (bootstrap and correlation-threshold sensitivity) is intentionally
NOT implemented in this script; run Phase A and inspect the output first.

Usage:
  Put this file next to ALL_FEATURES.xlsx and run:
      python PhaseA_D_Hierarchical_Medoid_LMM.py
  Or provide explicit paths:
      python PhaseA_D_Hierarchical_Medoid_LMM.py --input "C:/data/ALL_FEATURES.xlsx" \
        --output "C:/data/ALLFEATURES_PhaseA.xlsx"

Dependencies: numpy, pandas, scipy, statsmodels, openpyxl
This analysis is exploratory: correlation-based D selection still uses observed
schedule contrasts and does not constitute independent feature validation.
"""

from __future__ import annotations

from copy import copy
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from statsmodels.formula.api import mixedlm
from statsmodels.stats.multitest import multipletests


# ========= CONFIGURATION (fixed for Phase A) =========
BASELINE_LABEL = "baseline"
MENTAL_SEGS = ["CM1", "CM2", "AM1", "AM2"]
PHYS_SEGS = ["CP1", "CP2", "AP1", "AP2"]
ALL_SEGS = MENTAL_SEGS + PHYS_SEGS
MIN_NONMISSING_D = 0.90
CORR_THRESH = 0.80
MIN_PAIRWISE_N = 10  # Spearman correlation needs enough common participants.
OPTIMIZERS = ("lbfgs", "powell", "nm")
Z95 = stats.norm.ppf(0.975)


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def load_allfeatures(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Input workbook not found: {path}")
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after stripping whitespace")
    for k in ("Participant", "Segment"):
        if k not in df.columns:
            raise ValueError(f"Missing required column {k!r}")
    if df[["Participant", "Segment"]].isna().any().any():
        raise ValueError("Participant / Segment identifiers contain missing values")
    df["Participant"] = df["Participant"].astype(str).str.strip()
    df["Segment"] = df["Segment"].astype(str).str.strip()
    df = df.loc[df["Segment"].str.lower().eq(BASELINE_LABEL) | df["Segment"].isin(ALL_SEGS)].copy()
    df.loc[df["Segment"].str.lower().eq(BASELINE_LABEL), "Segment"] = BASELINE_LABEL
    if df.duplicated(["Participant", "Segment"]).any():
        dup = df.loc[df.duplicated(["Participant", "Segment"], keep=False),
                     ["Participant", "Segment"]].head(8)
        raise ValueError(f"Duplicate Participant × Segment entries; correct before analysis:\n{dup}")
    participant_ids = sorted(df["Participant"].unique())
    if not participant_ids:
        raise ValueError("No participants found")
    for seg in [BASELINE_LABEL] + ALL_SEGS:
        if seg not in set(df["Segment"]):
            raise ValueError(f"Required segment missing entirely: {seg}")
    return df, participant_ids


def get_feature_columns(df):
    meta = {"participant", "segment", "sequence1", "sequence2"}
    features = []
    for c in df.columns:
        if c.lower() not in meta and safe_numeric(df[c]).notna().any():
            features.append(c)
    if not features:
        raise ValueError("No numeric feature columns found")
    return features


def baseline_correct(df, feature_cols):
    base = df.loc[df["Segment"].eq(BASELINE_LABEL), ["Participant"] + feature_cols].copy()
    base = base.set_index("Participant")
    baseline = df["Participant"].map  # a participant-to-baseline map is used per feature
    delta = {}
    for c in feature_cols:
        delta[c + "_DELTA"] = safe_numeric(df[c]) - safe_numeric(baseline(safe_numeric(base[c])))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(delta).reset_index(drop=True)], axis=1)


def compute_D_wide(df_delta, segments, delta_cols, participants, label):
    """D=(X2-X1)-(Y2-Y1); QC denominator is the FULL participant count."""
    X1, X2, Y1, Y2 = segments
    task = df_delta.loc[df_delta["Segment"].isin(segments)]
    all_d = {}
    qc = []
    for feat_col in delta_cols:
        feat = feat_col.removesuffix("_DELTA")
        wide = task.pivot(index="Participant", columns="Segment", values=feat_col)
        wide = wide.reindex(index=participants, columns=segments)
        wide = wide.apply(safe_numeric)
        D = ((wide[X2] - wide[X1]) - (wide[Y2] - wide[Y1])).replace([np.inf, -np.inf], np.nan)
        vals = D.to_numpy(dtype=float)
        valid = vals[np.isfinite(vals)]
        n_valid = len(valid)
        completeness = n_valid / len(participants)
        unique_count = len(np.unique(valid))
        is_nonconstant = unique_count >= 2  # exact invariant to a change of units
        acceptable = completeness >= MIN_NONMISSING_D and is_nonconstant and n_valid >= 3
        reasons = []
        if completeness < MIN_NONMISSING_D:
            reasons.append("below_coverage_threshold")
        if not is_nonconstant:
            reasons.append("constant_or_insufficient_distinct_D")
        if n_valid < 3:
            reasons.append("fewer_than_3_valid_D")
        qc.append({
            "Feature": feat,
            "N_participants_total": len(participants),
            "N_valid_D": n_valid,
            "Coverage_D": completeness,
            "Distinct_finite_D": unique_count,
            "Var_D_descriptive_only": np.var(valid, ddof=0) if n_valid else np.nan,
            "Pass_QC": bool(acceptable),
            "Reason_if_excluded": ";".join(reasons),
        })
        if acceptable:
            all_d[feat] = D
    D_wide = pd.DataFrame(all_d, index=pd.Index(participants, name="Participant"))
    qc_df = pd.DataFrame(qc).sort_values("Feature").reset_index(drop=True)
    if D_wide.empty:
        raise ValueError(f"No features survived {label} quality control")
    return D_wide, qc_df


def cluster_medoids(D_wide, corr_thresh=CORR_THRESH):
    """Complete linkage, d=1-|Spearman rho|; deterministic correlation medoid."""
    # Sort feature names so linkage ties / cluster IDs are reproducible.
    feats = sorted(D_wide.columns)
    X = D_wide[feats]
    corr_signed = X.corr(method="spearman", min_periods=MIN_PAIRWISE_N)
    missing_corr = int(np.triu(corr_signed.isna().to_numpy(), 1).sum())
    C = corr_signed.abs().fillna(0.0)
    C = C.copy()
    for i in range(len(C)):
        C.iat[i, i] = 1.0
    C = (C + C.T) / 2.0
    distance = (1.0 - C).clip(0.0, 1.0)
    distance = distance.copy()
    for i in range(len(distance)):
        distance.iat[i, i] = 0.0
    if len(feats) == 1:
        group_labels = np.array([1], dtype=int)
    else:
        condensed = squareform(distance.to_numpy(), checks=True)
        tree = linkage(condensed, method="complete", optimal_ordering=False)
        group_labels = fcluster(tree, t=1.0 - corr_thresh, criterion="distance")
    groups = {}
    for feat, lbl in zip(feats, group_labels):
        groups.setdefault(int(lbl), []).append(feat)
    ordered = sorted((sorted(members) for members in groups.values()), key=lambda m: m[0])
    completeness = X.notna().mean().to_dict()
    rows = []
    reps = []
    for idx, members in enumerate(ordered, 1):
        if len(members) == 1:
            rep = members[0]
            avg = np.nan
            minimum = np.nan
        else:
            # Separate similarities with all OTHER members; exclude diagonal self=1.
            centrality = {
                feat: float(C.loc[feat, [m for m in members if m != feat]].mean())
                for feat in members
            }
            # If scores tie, prefer more complete data, then alphabetical feature.
            rep = sorted(members, key=lambda f: (-centrality[f], -completeness[f], f))[0]
            avg = centrality[rep]
            minimum = float(C.loc[rep, [m for m in members if m != rep]].min())
        reps.append(rep)
        pairwise = (C.loc[members, members].to_numpy()[np.triu_indices(len(members), 1)]
                    if len(members) > 1 else np.array([]))
        rows.append({
            "ClusterID": idx,
            "Representative": rep,
            "ClusterSize": len(members),
            "Medoid_MeanAbsRho": avg,
            "Medoid_MinAbsRho": minimum,
            "Cluster_MinPairAbsRho": float(pairwise.min()) if pairwise.size else np.nan,
            "Medoid_Completeness": completeness[rep],
            "Members": ", ".join(members),
        })
    return pd.DataFrame(rows), reps, C, missing_corr


def fit_segment_model(df_delta, feature, seg_order):
    col = feature + "_DELTA"
    data = df_delta.loc[df_delta["Segment"].isin(seg_order),
                        ["Participant", "Segment", col]].copy()
    data["Value"] = safe_numeric(data[col])
    data = data.dropna(subset=["Value"])[["Participant", "Segment", "Value"]]
    n_participants = data["Participant"].nunique()
    info = {"Feature": feature, "N_rows": len(data),
            "N_participants": n_participants, "Optimizer": "",
            "Converged": False, "Status": "", "Warnings": ""}
    if n_participants < 10 or data["Segment"].nunique() != len(seg_order):
        info["Status"] = "insufficient_participants_or_segments"
        return None, info
    data["Segment"] = pd.Categorical(data["Segment"], categories=seg_order, ordered=True)
    formula = f"Value ~ C(Segment, Treatment(reference='{seg_order[0]}'))"
    failures = []
    last_nonconverged = None
    for method in OPTIMIZERS:
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                model = mixedlm(formula, data, groups=data["Participant"])
                result = model.fit(reml=False, method=method, maxiter=2000, disp=False)
            messages = sorted({str(w.message) for w in captured})
            if bool(getattr(result, "converged", False)):
                info.update(Optimizer=method, Converged=True, Status="ok",
                            Warnings=" | ".join(messages)[:1500])
                return result, info
            last_nonconverged = method
            failures.append(f"{method}:nonconverged")
        except Exception as exc:
            failures.append(f"{method}:{type(exc).__name__}({str(exc)[:120]})")
    info.update(Optimizer=last_nonconverged or "", Status="all_optimizers_failed_or_nonconverged",
                Warnings=" | ".join(failures)[:1500])
    return None, info


def segment_mean_vector(res, seg_order, segment):
    """Return a vector over fixed effect parameters (exclude random variance)."""
    names = res.fe_params.index.tolist()
    v = np.zeros(len(names), dtype=float)
    v[names.index("Intercept")] = 1.0
    if segment != seg_order[0]:
        term = f"C(Segment, Treatment(reference='{seg_order[0]}'))[T.{segment}]"
        if term not in names:
            return None
        v[names.index(term)] = 1.0
    return v


def weighted_contrast(res, seg_order, weights):
    L = np.zeros(len(res.fe_params), dtype=float)
    for segment, weight in weights.items():
        v = segment_mean_vector(res, seg_order, segment)
        if v is None:
            return None
        L += weight * v
    return L


def test_contrast(res, L, name):
    params = res.fe_params.to_numpy(dtype=float)
    cov = res.cov_params().loc[res.fe_params.index, res.fe_params.index].to_numpy(dtype=float)
    est = float(L @ params)
    var = float(L @ cov @ L)
    se = float(np.sqrt(var)) if np.isfinite(var) and var > 0 else np.nan
    z = est / se if np.isfinite(se) and se > 0 else np.nan
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    return {"Contrast": name, "Estimate": est, "SE": se, "z": z, "p": p,
            "CI95_Lower_unadjusted": est - Z95 * se if np.isfinite(se) else np.nan,
            "CI95_Upper_unadjusted": est + Z95 * se if np.isfinite(se) else np.nan}


def pair(a, b, name):
    return (name, {a: -1.0, b: 1.0})


def mean_diff(group1, group2, name):
    weights = {}
    for seg in group1:
        weights[seg] = weights.get(seg, 0) - 1 / len(group1)
    for seg in group2:
        weights[seg] = weights.get(seg, 0) + 1 / len(group2)
    return name, weights


def fdr_column(df, output_col="p_FDR_global"):
    if df.empty:
        return df
    df = df.copy()
    df[output_col] = multipletests(df["p"].fillna(1.0), method="fdr_bh")[1]
    return df.sort_values([output_col, "p", "Feature"], na_position="last").reset_index(drop=True)


def run_feature_models(df_delta, representatives, seg_order, standard_contrasts, interaction=None):
    standard_rows, interaction_rows, fit_logs = [], [], []
    for n, feature in enumerate(representatives, 1):
        res, info = fit_segment_model(df_delta, feature, seg_order)
        fit_logs.append(info)
        if res is None:
            continue
        common = {"Feature": feature, "Optimizer": info["Optimizer"],
                  "Converged": info["Converged"], "N_rows": info["N_rows"],
                  "N_participants": info["N_participants"]}
        for name, weights in standard_contrasts:
            L = weighted_contrast(res, seg_order, weights)
            if L is not None:
                standard_rows.append({**test_contrast(res, L, name), **common})
        if interaction is not None:
            name, weights = interaction
            L = weighted_contrast(res, seg_order, weights)
            if L is not None:
                interaction_rows.append({**test_contrast(res, L, name), **common})
        if n % 20 == 0 or n == len(representatives):
            print(f"  LMM fits processed: {n}/{len(representatives)}", flush=True)
    return (fdr_column(pd.DataFrame(standard_rows)),
            fdr_column(pd.DataFrame(interaction_rows)),
            pd.DataFrame(fit_logs))


def sheet_frame_for_matrix(matrix):
    return matrix.reset_index().rename(columns={"index": "Participant"})


def make_summary(participants, features, qc_m, qc_p, cl_m, cl_p, shared, fit_m, fit_p, fit_cross,
                 missing_corr_m, missing_corr_p, input_path):
    def ok(x):
        return int(x["Status"].eq("ok").sum()) if not x.empty else 0
    return pd.DataFrame([
        ("Analysis_version", "Phase A: D-based complete-linkage + cluster medoids"),
        ("Input_file", str(input_path)),
        ("N_participants", len(participants)),
        ("N_numeric_features", len(features)),
        ("D_mental", "(CM2-CM1)-(AM2-AM1)"),
        ("D_physical", "(CP2-CP1)-(AP2-AP1)"),
        ("Minimum_D_coverage", MIN_NONMISSING_D),
        ("Constant_filter", "At least 2 distinct finite participant-level D values"),
        ("Min_valid_pair_for_Spearman", MIN_PAIRWISE_N),
        ("Missing_correlation_handling", "Undefined pairs treated as zero absolute correlation"),
        ("Spearman_abs_rho_threshold", CORR_THRESH),
        ("Clustering", "Complete linkage; distance = 1 - absolute Spearman rho"),
        ("Representative", "Cluster medoid by mean abs rho; tie: coverage, feature name"),
        ("TopK_cap", "NONE"),
        ("Mental_features_pass_QC", int(qc_m["Pass_QC"].sum())),
        ("Physical_features_pass_QC", int(qc_p["Pass_QC"].sum())),
        ("Mental_clusters_and_reps", len(cl_m)),
        ("Physical_clusters_and_reps", len(cl_p)),
        ("Shared_representatives", len(shared)),
        ("Mental_undefined_correlation_pairs", missing_corr_m),
        ("Physical_undefined_correlation_pairs", missing_corr_p),
        ("Mental_LMM_fits_converged", ok(fit_m)),
        ("Physical_LMM_fits_converged", ok(fit_p)),
        ("CrossTask_LMM_fits_converged", ok(fit_cross)),
        ("FDR_original_contrasts", "BH separately across all original 4 mental, 4 physical, 6 cross-task comparisons"),
        ("FDR_added_DID", "BH separately across one DID per mental/physical selected feature"),
        ("Confidence_intervals", "95% two-sided Wald; UNADJUSTED for multiplicity"),
        ("Inferential_status", "EXPLORATORY; D-based selection uses same observed responses"),
        ("Phase_B", "NOT run: no bootstrap or threshold sensitivity yet"),
    ], columns=["Parameter", "Value"])


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=here / "ALL_FEATURES.xlsx")
    parser.add_argument("--output", type=Path, default=here / "ALLFEATURES_PhaseA_Hierarchical_Medoid.xlsx")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output path must not overwrite the input workbook")
    df, participants = load_allfeatures(args.input)
    features = get_feature_columns(df)
    print(f"Loaded {len(participants)} participants, {len(features)} numeric features", flush=True)
    corrected = baseline_correct(df, features)
    task_df = corrected.loc[corrected["Segment"].isin(ALL_SEGS)].copy()
    delta_cols = [c + "_DELTA" for c in features]
    Dm, qc_m = compute_D_wide(task_df, MENTAL_SEGS, delta_cols, participants, "mental")
    Dp, qc_p = compute_D_wide(task_df, PHYS_SEGS, delta_cols, participants, "physical")
    cm, rm, corr_m, nan_m = cluster_medoids(Dm)
    cp, rp, corr_p, nan_p = cluster_medoids(Dp)
    shared = sorted(set(rm).intersection(rp))
    print(f"QC: mental {Dm.shape[1]}/{len(features)}; physical {Dp.shape[1]}/{len(features)}", flush=True)
    print(f"Clusters: mental {len(cm)}; physical {len(cp)}; shared reps {len(shared)}", flush=True)

    standard_m = [pair("CM1", "CM2", "CM2_vs_CM1"),
                  pair("AM1", "AM2", "AM2_vs_AM1"),
                  pair("AM1", "CM1", "CM1_vs_AM1"),
                  pair("AM2", "CM2", "CM2_vs_AM2")]
    standard_p = [pair("CP1", "CP2", "CP2_vs_CP1"),
                  pair("AP1", "AP2", "AP2_vs_AP1"),
                  pair("AP1", "CP1", "CP1_vs_AP1"),
                  pair("AP2", "CP2", "CP2_vs_AP2")]
    # Direct schedule-by-repetition interaction: exact same sign as D construction.
    interaction_m = ("DID_(CM2-CM1)-(AM2-AM1)",
                     {"CM2": +1, "CM1": -1, "AM2": -1, "AM1": +1})
    interaction_p = ("DID_(CP2-CP1)-(AP2-AP1)",
                     {"CP2": +1, "CP1": -1, "AP2": -1, "AP1": +1})
    cross = [pair("CP1", "CM2", "CM2_vs_CP1"),
             pair("AP1", "AM1", "AM1_vs_AP1"),
             pair("AP2", "AM2", "AM2_vs_AP2"),
             mean_diff(["CM1", "CM2"], ["CP1", "CP2"],
                       "Mean(CP1,CP2)_minus_Mean(CM1,CM2)"),
             mean_diff(["AM1", "AM2"], ["AP1", "AP2"],
                       "Mean(AP1,AP2)_minus_Mean(AM1,AM2)"),
             mean_diff(["AM1", "AM2"], ["CM1", "CM2"],
                       "Mean(CM1,CM2)_minus_Mean(AM1,AM2)")]

    print("Running mental models...", flush=True)
    lm, did_m, fit_m = run_feature_models(task_df, rm, MENTAL_SEGS, standard_m, interaction_m)
    print("Running physical models...", flush=True)
    lp, did_p, fit_p = run_feature_models(task_df, rp, PHYS_SEGS, standard_p, interaction_p)
    print("Running shared-feature cross-task models...", flush=True)
    lc, _, fit_c = run_feature_models(task_df, shared, ALL_SEGS, cross)
    summary = make_summary(participants, features, qc_m, qc_p, cm, cp, shared, fit_m, fit_p,
                           fit_c, nan_m, nan_p, args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        sheets = {
            "Readme_Summary": summary,
            "QC_Mental_D": qc_m,
            "QC_Physical_D": qc_p,
            "Clusters_Mental": cm,
            "Clusters_Physical": cp,
            "Reps_Mental": pd.DataFrame({"Representative": rm}),
            "Reps_Physical": pd.DataFrame({"Representative": rp}),
            "Shared_Reps": pd.DataFrame({"SharedRepresentative": shared}),
            "D_Mental_Wide": sheet_frame_for_matrix(Dm),
            "D_Physical_Wide": sheet_frame_for_matrix(Dp),
            "Corr_Mental_D": corr_m.reset_index().rename(columns={"index": "Feature"}),
            "Corr_Physical_D": corr_p.reset_index().rename(columns={"index": "Feature"}),
            "LMM_Mental_Contrasts": lm,
            "LMM_Physical_Contrasts": lp,
            "LMM_CrossTask_Contrasts": lc,
            "DID_Mental_Contrast": did_m,
            "DID_Physical_Contrast": did_p,
            "FitLog_Mental": fit_m,
            "FitLog_Physical": fit_p,
            "FitLog_CrossTask": fit_c,
        }
        for sheet_name, table in sheets.items():
            table.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "B2" if sheet_name.startswith(("Corr_", "D_")) else "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                font = copy(cell.font)
                font.bold = True
                cell.font = font
                fill = copy(cell.fill)
                fill.fgColor = "DDEBF7"
                fill.patternType = "solid"
                cell.fill = fill
    print(f"Saved Phase A results: {args.output}", flush=True)
    print("Send the resulting workbook for review BEFORE implementing Phase B.", flush=True)


if __name__ == "__main__":
    main()
