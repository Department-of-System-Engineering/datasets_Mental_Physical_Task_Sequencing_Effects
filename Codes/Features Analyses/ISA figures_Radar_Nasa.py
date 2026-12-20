import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats

warnings.filterwarnings("ignore")

# =========================================================
# Paths: use the two raw uploaded files directly
# =========================================================
# Place both input workbooks next to this script, or set BASE_DIR to their folder.
BASE_DIR = r"F:\A. Research\3rd_paper_workload_distribution\Analyses_final_v\Figures"
FILE_CONT = os.path.join(BASE_DIR, "MMPP_PPMM_Non_Physiological Features.xlsx")
FILE_ALT  = os.path.join(BASE_DIR, "MPMP_Non_Physiological Features.xlsx")
OUT_DIR = BASE_DIR

OPTIMIZERS = ["lbfgs", "powell", "nm"]

NASA_COLS_CANON = [
    "Mental", "Physical", "Temporal", "Performance", "Effort", "Frustration", "Work Load"
]

# =========================================================
# Helpers from the user's workflow
# =========================================================
def safe_numeric(x):
    return pd.to_numeric(x, errors="coerce")


def load_excel(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    if "Participant" in df.columns:
        df["Participant"] = df["Participant"].astype(str).str.strip()
    return df


def require_cols(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"{name} is missing columns: {miss}. Found: {df.columns.tolist()[:30]}")


def find_nasa_columns(df):
    low = {str(c).strip().lower(): c for c in df.columns}
    out = {}
    for canon in NASA_COLS_CANON:
        key = canon.strip().lower()
        if key in low:
            out[canon] = low[key]
    return out


def build_nasa_session_table(df_cont, df_alt):
    mapC = find_nasa_columns(df_cont)
    mapA = find_nasa_columns(df_alt)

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

    for c in out.columns:
        if c.startswith("NASA_"):
            out[c] = safe_numeric(out[c])

    return out, mapC, mapA


def build_segment_long(df_cont, df_alt):
    require_cols(df_cont, ["Participant"], "Continuous file")
    require_cols(df_alt,  ["Participant"], "Alternating file")

    def cont_rows(r):
        return [
            {"Participant": r["Participant"], "Segment": "CM1", "ISA": r.get("ISA 1", np.nan),
             "M_Correct": r.get("M_Correct1", np.nan), "M_Errors": r.get("M_Errors1", np.nan), "P_Num": np.nan},
            {"Participant": r["Participant"], "Segment": "CM2", "ISA": r.get("ISA 2", np.nan),
             "M_Correct": r.get("M_Correct2", np.nan), "M_Errors": r.get("M_Errors2", np.nan), "P_Num": np.nan},
            {"Participant": r["Participant"], "Segment": "CP1", "ISA": np.nan,
             "M_Correct": np.nan, "M_Errors": np.nan, "P_Num": r.get("P_Num1", np.nan)},
            {"Participant": r["Participant"], "Segment": "CP2", "ISA": np.nan,
             "M_Correct": np.nan, "M_Errors": np.nan, "P_Num": r.get("P_Num2", np.nan)},
        ]

    def alt_rows(r):
        return [
            {"Participant": r["Participant"], "Segment": "AM1", "ISA": r.get("ISA 1", np.nan),
             "M_Correct": r.get("M_Correct1", np.nan), "M_Errors": r.get("M_Errors1", np.nan), "P_Num": np.nan},
            {"Participant": r["Participant"], "Segment": "AM2", "ISA": r.get("ISA 2", np.nan),
             "M_Correct": r.get("M_Correct2", np.nan), "M_Errors": r.get("M_Errors2", np.nan), "P_Num": np.nan},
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
    for c in ["ISA", "M_Correct", "M_Errors", "P_Num"]:
        out[c] = safe_numeric(out[c])

    keep_mask = out[["ISA", "M_Correct", "M_Errors", "P_Num"]].notna().any(axis=1)
    return out.loc[keep_mask].copy()


def fit_mixedlm_segment(d, reference_segment, segment_order):
    d = d.dropna(subset=["Participant", "Segment", "Value"]).copy()
    if d["Participant"].nunique() < 8:
        raise ValueError("Too few participants to fit model.")

    d["Segment"] = pd.Categorical(d["Segment"], categories=segment_order, ordered=True)
    formula = f"Value ~ C(Segment, Treatment(reference='{reference_segment}'))"

    last_err = None
    for method in OPTIMIZERS:
        try:
            res = smf.mixedlm(formula, d, groups=d["Participant"]).fit(
                reml=False, method=method, maxiter=3000, disp=False
            )
            res._optimizer_used = method
            res._segment_reference = reference_segment
            res._segment_order = segment_order
            return res
        except Exception as e:
            last_err = e
    raise last_err


def build_L_for_mean(res, seg):
    params = list(res.params.index)
    ref = res._segment_reference
    v = np.zeros(len(params), dtype=float)
    v[params.index("Intercept")] = 1.0
    if seg != ref:
        term = f"C(Segment, Treatment(reference='{ref}'))[T.{seg}]"
        if term not in params:
            raise ValueError(f"Missing parameter for segment {seg}")
        v[params.index(term)] = 1.0
    return v


def wald_test(res, L, name):
    beta = res.params.values
    cov = res.cov_params().values
    est = float(L @ beta)
    var = float(L @ cov @ L.T)
    se = float(np.sqrt(var)) if var >= 0 else np.nan
    z = est / se if (np.isfinite(se) and se > 0) else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    ci_low = est - 1.96 * se
    ci_high = est + 1.96 * se
    return {
        "Contrast": name,
        "Estimate": est,
        "SE": se,
        "z": z,
        "p": p,
        "CI_low": ci_low,
        "CI_high": ci_high,
    }


def get_segment_estimates(res, ordered_segments):
    rows = []
    for seg in ordered_segments:
        L = build_L_for_mean(res, seg)
        out = wald_test(res, L, name=seg)
        rows.append({
            "Segment": seg,
            "Estimate": out["Estimate"],
            "SE": out["SE"],
            "CI_low": out["CI_low"],
            "CI_high": out["CI_high"],
        })
    return pd.DataFrame(rows)


def planned_contrasts_for_outcome(res, outcome_name):
    if outcome_name in ["ISA", "M_Correct", "M_Errors"]:
        c1, c2, a1, a2 = "CM1", "CM2", "AM1", "AM2"
    elif outcome_name == "P_Num":
        c1, c2, a1, a2 = "CP1", "CP2", "AP1", "AP2"
    else:
        raise ValueError(f"Unknown outcome {outcome_name}")

    planned = [(c2, c1), (a2, a1), (c1, a1), (c2, a2)]
    # Use the primary analysis's six distinct pairwise comparisons for BH.
    # Only the four planned comparisons are displayed and exported.
    rows = []
    for first, second in planned + [(c1, a2), (c2, a1)]:
        L = build_L_for_mean(res, first) - build_L_for_mean(res, second)
        row = wald_test(res, L, f"{first} vs {second}")
        row["Outcome"] = outcome_name
        rows.append(row)

    out = pd.DataFrame(rows)
    out["p_FDR"] = multipletests(out["p"].fillna(1.0), method="fdr_bh")[1]
    return out.iloc[:len(planned)].copy()


def fit_nasa_lmm(nasa_df, nasa_col):
    d = nasa_df[["Participant", "Session", nasa_col]].rename(columns={nasa_col: "Value"}).copy()
    d["Value"] = safe_numeric(d["Value"])
    d = d.dropna(subset=["Value"]).copy()

    if d["Participant"].nunique() < 8:
        raise ValueError(f"Too few participants to fit NASA model for {nasa_col}.")

    d["Session"] = pd.Categorical(d["Session"], categories=["A", "C"], ordered=True)
    formula = "Value ~ C(Session, Treatment(reference='A'))"

    last_err = None
    for method in OPTIMIZERS:
        try:
            res = smf.mixedlm(formula, d, groups=d["Participant"]).fit(
                reml=False, method=method, maxiter=3000, disp=False
            )
            res._optimizer_used = method
            return res
        except Exception as e:
            last_err = e
    raise last_err


def get_nasa_session_estimates(res):
    params = res.params
    cov = res.cov_params()
    names = list(params.index)

    # Alternating mean = intercept
    L_A = np.zeros(len(names), dtype=float)
    L_A[names.index("Intercept")] = 1.0

    # Continuous mean = intercept + session effect
    L_C = np.zeros(len(names), dtype=float)
    L_C[names.index("Intercept")] = 1.0
    term = "C(Session, Treatment(reference='A'))[T.C]"
    if term in names:
        L_C[names.index(term)] = 1.0

    rows = []
    for label, L in [("Alternating", L_A), ("Continuous", L_C)]:
        out = wald_test(res, L, label)
        rows.append({
            "Session": label,
            "Estimate": out["Estimate"],
            "SE": out["SE"],
            "CI_low": out["CI_low"],
            "CI_high": out["CI_high"],
        })
    return pd.DataFrame(rows)

# =========================================================
# Style
# =========================================================
COLORS = {
    "Block 1": "#1E3A5F",   # navy
    "Block 2": "#C9782D",   # muted orange
}
POINT_COLOR = "#1E3A5F"
CI_COLOR = "#6B7280"
ZERO_COLOR = "#9CA3AF"
TEXT_COLOR = "#374151"
EDGE_COLOR = "#243B53"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 14,
})

# =========================================================
# Plot functions
# =========================================================
def plot_segment_means(est_df, outcome_name, title, ylabel, schedule_type):
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    if schedule_type == "mental":
        group_labels = ["Continuous", "Alternating"]
        b1_segments = ["CM1", "AM1"]
        b2_segments = ["CM2", "AM2"]
        label1 = "Mental 1"
        label2 = "Mental 2"
    else:
        group_labels = ["Continuous", "Alternating"]
        b1_segments = ["CP1", "AP1"]
        b2_segments = ["CP2", "AP2"]
        label1 = "Physical 1"
        label2 = "Physical 2"

    x = np.array([0, 1], dtype=float)
    width = 0.34

    means_b1 = [est_df.loc[est_df["Segment"] == s, "Estimate"].iloc[0] for s in b1_segments]
    means_b2 = [est_df.loc[est_df["Segment"] == s, "Estimate"].iloc[0] for s in b2_segments]
    ci_b1_low = [est_df.loc[est_df["Segment"] == s, "Estimate"].iloc[0] - est_df.loc[est_df["Segment"] == s, "CI_low"].iloc[0] for s in b1_segments]
    ci_b1_high = [est_df.loc[est_df["Segment"] == s, "CI_high"].iloc[0] - est_df.loc[est_df["Segment"] == s, "Estimate"].iloc[0] for s in b1_segments]
    ci_b2_low = [est_df.loc[est_df["Segment"] == s, "Estimate"].iloc[0] - est_df.loc[est_df["Segment"] == s, "CI_low"].iloc[0] for s in b2_segments]
    ci_b2_high = [est_df.loc[est_df["Segment"] == s, "CI_high"].iloc[0] - est_df.loc[est_df["Segment"] == s, "Estimate"].iloc[0] for s in b2_segments]

    ax.bar(
        x - width / 2, means_b1, width,
        color=COLORS["Block 1"], edgecolor=EDGE_COLOR, linewidth=0.8, label=label1, zorder=3
    )
    ax.bar(
        x + width / 2, means_b2, width,
        color=COLORS["Block 2"], edgecolor=EDGE_COLOR, linewidth=0.8, label=label2, zorder=3
    )

    ax.errorbar(
        x - width / 2, means_b1, yerr=[ci_b1_low, ci_b1_high],
        fmt="none", ecolor=CI_COLOR, elinewidth=1.2, capsize=4, capthick=1.2, zorder=4
    )
    ax.errorbar(
        x + width / 2, means_b2, yerr=[ci_b2_low, ci_b2_high],
        fmt="none", ecolor=CI_COLOR, elinewidth=1.2, capsize=4, capthick=1.2, zorder=4
    )

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.set_ylabel(ylabel)
    # ax.set_title(title, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=2,
        borderaxespad=0.0,
        handlelength=1.8,
    )

    fig.subplots_adjust(top=0.80, bottom=0.16)

    stem = f"{outcome_name}_segment_means_model_revised"
    png = os.path.join(OUT_DIR, f"{stem}.png")
    svg = os.path.join(OUT_DIR, f"{stem}.svg")
    fig.savefig(png, dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(svg, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return png, svg


def plot_forest(contrast_df, outcome_name, title, xlabel):
    contrast_df = contrast_df.copy()
    display_order = contrast_df["Contrast"].tolist()
    contrast_df["Contrast"] = pd.Categorical(contrast_df["Contrast"], categories=display_order[::-1], ordered=True)
    contrast_df = contrast_df.sort_values("Contrast")

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    y = np.arange(len(contrast_df))
    est = contrast_df["Estimate"].values
    low = contrast_df["Estimate"].values - contrast_df["CI_low"].values
    high = contrast_df["CI_high"].values - contrast_df["Estimate"].values

    ax.errorbar(
        est, y, xerr=[low, high],
        fmt="o", markersize=6.5,
        color=POINT_COLOR, ecolor=CI_COLOR,
        elinewidth=1.3, capsize=4, capthick=1.3, zorder=3
    )
    ax.axvline(0, linestyle="--", linewidth=1.1, color=ZERO_COLOR, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels(contrast_df["Contrast"].astype(str).tolist())
    ax.set_xlabel(xlabel)
    # ax.set_title(title, pad=18)
    ax.grid(axis="x", linestyle="--", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

    fig.subplots_adjust(top=0.83, bottom=0.10, left=0.24)

    stem = f"{outcome_name}_planned_contrasts_forest"
    png = os.path.join(OUT_DIR, f"{stem}.png")
    svg = os.path.join(OUT_DIR, f"{stem}.svg")
    fig.savefig(png, dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(svg, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return png, svg


def plot_nasa_radar(nasa_means, out_stem="NASA_TLX_radar_model_estimated"):
    display_order = [
        ("NASA_Mental", "Mental Demand"),
        ("NASA_Physical", "Physical Demand"),
        ("NASA_Temporal", "Temporal Demand"),
        ("NASA_Performance", "Performance"),
        ("NASA_Effort", "Effort"),
        ("NASA_Frustration", "Frustration"),
        ("NASA_WorkLoad", "Work Load"),
    ]

    scale_labels = [label for col, label in display_order if col in nasa_means["Column"].unique()]
    angles = np.linspace(0, 2 * np.pi, len(scale_labels), endpoint=False).tolist()
    angles += angles[:1]

    def values_for_session(session_name):
        vals = []
        for col, label in display_order:
            if col not in nasa_means["Column"].unique():
                continue
            vals.append(
                nasa_means.loc[
                    (nasa_means["Session"] == session_name) & (nasa_means["Column"] == col),
                    "Estimate"
                ].iloc[0]
            )
        vals += vals[:1]
        return vals

    vals_cont = values_for_session("Continuous")
    vals_alt = values_for_session("Alternating")

    fig = plt.figure(figsize=(8.2, 6.6))
    fig.patch.set_alpha(0.0)
    ax = plt.subplot(111, polar=True)
    ax.set_facecolor("none")

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.plot(angles, vals_cont, linewidth=2.5, color=COLORS["Block 1"], label="Continuous")
    ax.fill(angles, vals_cont, color=COLORS["Block 1"], alpha=0.12)

    ax.plot(angles, vals_alt, linewidth=2.5, color=COLORS["Block 2"], label="Alternating")
    ax.fill(angles, vals_alt, color=COLORS["Block 2"], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(scale_labels)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_yticklabels(["20", "40", "60", "80"])
    ax.grid(alpha=0.35)

    # ax.set_title("NASA-TLX", pad=22)

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        borderaxespad=0.0,
        handlelength=1.8,
    )

    fig.subplots_adjust(top=0.90, bottom=0.06)

    png = os.path.join(OUT_DIR, f"{out_stem}.png")
    svg = os.path.join(OUT_DIR, f"{out_stem}.svg")
    fig.savefig(png, dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(svg, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return png, svg

# =========================================================
# Run from the two raw uploaded files
# =========================================================
cont = load_excel(FILE_CONT)
alt = load_excel(FILE_ALT)
seg_long = build_segment_long(cont, alt)

plot_specs = [
    {
        "outcome": "ISA",
        "segments": ["CM1", "CM2", "AM1", "AM2"],
        "reference": "CM1",
        "ylabel": "ISA score",
        "means_title": "ISA by schedule and block",
        "forest_title": "ISA planned contrasts",
        "xlabel": "Estimated difference",
        "schedule_type": "mental",
    },
    {
        "outcome": "M_Correct",
        "segments": ["CM1", "CM2", "AM1", "AM2"],
        "reference": "CM1",
        "ylabel": "Arithmetic output (line equivalents)",
        "means_title": "Arithmetic output by schedule and block",
        "forest_title": "M_Correct planned contrasts",
        "xlabel": "Estimated difference (line equivalents)",
        "schedule_type": "mental",
    },
    {
        "outcome": "M_Errors",
        "segments": ["CM1", "CM2", "AM1", "AM2"],
        "reference": "CM1",
        "ylabel": "Errors",
        "means_title": "Mental performance (errors) by schedule and block",
        "forest_title": "M_Errors planned contrasts",
        "xlabel": "Estimated difference",
        "schedule_type": "mental",
    },
    {
        "outcome": "P_Num",
        "segments": ["CP1", "CP2", "AP1", "AP2"],
        "reference": "CP1",
        "ylabel": "Screw equivalents",
        "means_title": "Physical performance by schedule and block",
        "forest_title": "P_Num planned contrasts",
        "xlabel": "Estimated difference (screw equivalents)",
        "schedule_type": "physical",
    },
]

saved_files = []
all_estimates = []
all_contrasts = []

for spec in plot_specs:
    d = seg_long[["Participant", "Segment", spec["outcome"]]].rename(columns={spec["outcome"]: "Value"}).copy()
    d["Value"] = safe_numeric(d["Value"])
    d = d.dropna(subset=["Value"]).copy()

    res = fit_mixedlm_segment(d, spec["reference"], spec["segments"])
    est_df = get_segment_estimates(res, spec["segments"])
    est_df.insert(0, "Outcome", spec["outcome"])
    all_estimates.append(est_df)

    contrast_df = planned_contrasts_for_outcome(res, spec["outcome"])
    all_contrasts.append(contrast_df)

    p1, p2 = plot_segment_means(
        est_df=est_df,
        outcome_name=spec["outcome"],
        title=spec["means_title"],
        ylabel=spec["ylabel"],
        schedule_type=spec["schedule_type"],
    )
    f1, f2 = plot_forest(
        contrast_df=contrast_df,
        outcome_name=spec["outcome"],
        title=spec["forest_title"],
        xlabel=spec["xlabel"],
    )
    saved_files.extend([p1, p2, f1, f2])

# =========================================================
# NASA-TLX radar from model-estimated session means
# =========================================================
nasa_df, mapC, mapA = build_nasa_session_table(cont, alt)

nasa_rows = []
nasa_display_order = [
    ("NASA_Mental", "Mental Demand"),
    ("NASA_Physical", "Physical Demand"),
    ("NASA_Temporal", "Temporal Demand"),
    ("NASA_Performance", "Performance"),
    ("NASA_Effort", "Effort"),
    ("NASA_Frustration", "Frustration"),
    ("NASA_WorkLoad", "Work Load"),
]

for col, label in nasa_display_order:
    if col not in nasa_df.columns:
        continue
    res = fit_nasa_lmm(nasa_df, col)
    est_df = get_nasa_session_estimates(res)
    est_df["Scale"] = label
    est_df["Column"] = col
    nasa_rows.append(est_df)

nasa_means = pd.concat(nasa_rows, ignore_index=True)

nasa_png, nasa_svg = plot_nasa_radar(nasa_means, out_stem="NASA_TLX_radar_model_estimated")
saved_files.extend([nasa_png, nasa_svg])

# Export plotting values
estimates_out = pd.concat(all_estimates, ignore_index=True)
contrasts_out = pd.concat(all_contrasts, ignore_index=True)
values_xlsx = os.path.join(OUT_DIR, "NonPhys_plot_values_revised.xlsx")

with pd.ExcelWriter(values_xlsx, engine="openpyxl") as writer:
    seg_long.to_excel(writer, sheet_name="SegmentLong_rebuilt", index=False)
    estimates_out.to_excel(writer, sheet_name="SegmentMeans_95CI", index=False)
    contrasts_out.to_excel(writer, sheet_name="PlannedContrasts_95CI", index=False)
    nasa_df.to_excel(writer, sheet_name="NASA_SessionTable", index=False)
    nasa_means.to_excel(writer, sheet_name="NASA_ModelEstimatedMeans", index=False)

print("Created files:")
for f in saved_files:
    print(f)
print(values_xlsx)
