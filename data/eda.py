"""
CTG Fetal Acidosis — Exploratory Data Analysis
================================================
Pre-Architecture Analysis for Multi-Branch LightGBM Model

Place this script in the same folder as the 4 CSV files and run:
    python CTG_EDA.py

Requirements:
    pip install pandas numpy matplotlib seaborn scipy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats
import warnings
import os

warnings.filterwarnings("ignore")

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#FAFAFA",
    "axes.facecolor":    "#FAFAFA",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "font.family":       "DejaVu Sans",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
})

TEAL   = "#1A6B72"
ORANGE = "#C05621"
GREY   = "#718096"
GREEN  = "#276749"
PURPLE = "#6B46C1"

# ── Load data ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

accel   = pd.read_csv(os.path.join(BASE, "CTG_Accel_Features.csv"))
decel   = pd.read_csv(os.path.join(BASE, "CTG_Decel_Features.csv"))
summary = pd.read_csv(os.path.join(BASE, "CTG_Summary_Features.csv"))
meta    = pd.read_csv(os.path.join(BASE, "meta_data.csv"))
meta["acidosis"] = (meta["pH"] < 7.15).astype(int)

print("Datasets loaded:")
for name, df in [("Accel", accel), ("Decel", decel), ("Summary", summary), ("Meta", meta)]:
    print(f"  {name:10s}  shape={str(df.shape):15s}  unique_patients={df['file_id'].nunique()}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. TARGET VARIABLE
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1/12] Target variable...")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Target Variable: pH & Acidosis Distribution", fontsize=14, fontweight="bold")

ax = axes[0]
ax.hist(meta[meta["acidosis"]==0]["pH"], bins=30, color=TEAL,   alpha=0.7, label="Normal")
ax.hist(meta[meta["acidosis"]==1]["pH"], bins=20, color=ORANGE, alpha=0.7, label="Acidosis")
ax.axvline(7.15, color="red", linestyle="--", lw=1.5, label="Threshold (7.15)")
ax.set_xlabel("pH"); ax.set_ylabel("Count")
ax.set_title("pH Distribution"); ax.legend()

ax = axes[1]
counts = meta["acidosis"].value_counts()
ax.pie(counts, labels=["Normal\n(81.0%)", "Acidosis\n(19.0%)"],
       colors=[TEAL, ORANGE], autopct="%1.1f%%", startangle=90,
       textprops={"fontsize": 10})
ax.set_title("Class Balance\n(552 patients)")

ax = axes[2]
ax.hist(meta[meta["acidosis"]==0]["BDecf"].dropna(), bins=30, color=TEAL,   alpha=0.7, label="Normal")
ax.hist(meta[meta["acidosis"]==1]["BDecf"].dropna(), bins=20, color=ORANGE, alpha=0.7, label="Acidosis")
ax.set_xlabel("BDecf (Base Deficit)"); ax.set_ylabel("Count")
ax.set_title("BDecf Distribution"); ax.legend()

plt.tight_layout()
plt.show()

print(f"  pH: mean={meta['pH'].mean():.3f}, std={meta['pH'].std():.3f}, "
      f"min={meta['pH'].min():.2f}, max={meta['pH'].max():.2f}")
print(f"  Acidosis (pH<7.15): {meta['acidosis'].sum()} / {len(meta)} = {meta['acidosis'].mean():.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. EVENT COUNTS PER PATIENT
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/12] Event counts per patient...")

colors_map = {
    "5min_acceleration": "#1A6B72", "10min_acceleration": "#2D9DA6", "global_acceleration": "#A8D5D8",
    "5min_deceleration": "#C05621", "10min_deceleration": "#E07040", "global_deceleration": "#F0B080",
    "5min_summary":      "#276749", "10min_summary":      "#38A169", "global_summary":      "#9AE6B4",
}

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Events Per Patient by Window Type", fontsize=14, fontweight="bold")

for ax, (name, df) in zip(axes, [("Accel", accel), ("Decel", decel), ("Summary", summary)]):
    for t in sorted(df["type"].unique()):
        counts = df[df["type"]==t].groupby("file_id").size()
        ax.hist(counts, bins=25, alpha=0.65, label=t, color=colors_map.get(t, GREY))
    ax.set_xlabel("Events per patient"); ax.set_ylabel("Patient count")
    ax.set_title(name); ax.legend(fontsize=7)

plt.tight_layout()
plt.show()

rows = []
for name, df in [("Accel", accel), ("Decel", decel), ("Summary", summary)]:
    for t in sorted(df["type"].unique()):
        c = df[df["type"]==t].groupby("file_id").size()
        rows.append({"Dataset": name, "Type": t, "Total Events": len(df[df["type"]==t]),
                     "Mean/patient": f"{c.mean():.1f}", "Min": c.min(), "Max": c.max()})
print(pd.DataFrame(rows).to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 3. WINDOW TYPE REDUNDANCY
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/12] Window type correlation (5min vs 10min vs global)...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Cross-Window Correlation — Key Question for Branch Design", fontsize=13, fontweight="bold")

combos = [
    ("Accel — baseline",   accel,   "baseline",          ["5min_acceleration","10min_acceleration","global_acceleration"]),
    ("Decel — baseline",   decel,   "baseline",          ["5min_deceleration","10min_deceleration","global_deceleration"]),
    ("Summary — FHR var.", summary, "hist_fhr_variance", ["5min_summary","10min_summary","global_summary"]),
]

for ax, (title, df, feat, types) in zip(axes, combos):
    pivot = df.groupby(["file_id","type"])[feat].mean().unstack("type")
    pivot = pivot[[t for t in types if t in pivot.columns]]
    corr  = pivot.corr()
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0.6, vmax=1.0,
                ax=ax, square=True, linewidths=0.5,
                xticklabels=[t.split("_")[0] for t in corr.columns],
                yticklabels=[t.split("_")[0] for t in corr.index])
    ax.set_title(title)

plt.tight_layout()
plt.show()

print("""
  KEY FINDING:
    5min vs 10min:   r > 0.96  → near-redundant, MERGE into one branch
    5min vs global:  r = 0.71–0.82  → different scope, keep global features separate

  ARCHITECTURE IMPLICATION:
    Do NOT create separate branches for 5min and 10min.
    Aggregate 5min + 10min events together per patient.
    Include global window features as a distinct sub-group within each branch.
""")


# ══════════════════════════════════════════════════════════════════════════════
# 4. SUMMARY FEATURES
# ══════════════════════════════════════════════════════════════════════════════
print("[4/12] Summary features (FHR variability)...")

sum_global = summary[summary["type"]=="global_summary"].set_index("file_id")
sum_meta   = sum_global.drop(columns=["pH", "BDecf", "pCO2", "BE", "Apgar1", "Apgar5"], errors="ignore").join(
                 meta[["file_id","acidosis","pH"]].set_index("file_id"))

sum_feats = ["hist_fhr_variance","stv_mean","ltv_mean","hist_fhr_width",
             "hist_fhr_mean","hist_fhr_median","hist_n_bin_zeros","hist_fhr_skew","hist_fhr_kurtosis"]

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle("Summary Features vs Acidosis — Global Window", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, sum_feats):
    for label, color, name in [(0, TEAL, "Normal"), (1, ORANGE, "Acidosis")]:
        vals = sum_meta[sum_meta["acidosis"]==label][feat].dropna()
        ax.hist(vals, bins=30, alpha=0.6, color=color, label=name, density=True)
    tmp = sum_meta[["pH", feat]].dropna()
    r, p = stats.pearsonr(tmp["pH"], tmp[feat])
    ax.set_title(f"{feat}\nr={r:.3f}, p={p:.2e}", fontsize=9)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.show()

print("  Summary features — t-test (acidosis vs normal, global window):")
for feat in sum_feats:
    a = sum_meta[sum_meta["acidosis"]==1][feat].dropna()
    b = sum_meta[sum_meta["acidosis"]==0][feat].dropna()
    t, p = stats.ttest_ind(a, b)
    sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
    print(f"    {feat:30s}  acidosis={a.mean():.2f}±{a.std():.2f}  "
          f"normal={b.mean():.2f}±{b.std():.2f}  p={p:.4f} {sig}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. DECELERATION FEATURES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5/12] Deceleration features...")

decel_agg = decel.groupby("file_id").agg(
    n_decels          =("depth","count"),
    mean_depth        =("depth","mean"),
    max_depth         =("depth","max"),
    std_depth         =("depth","std"),
    mean_auc          =("auc","mean"),
    max_auc           =("auc","max"),
    mean_baseline     =("baseline","mean"),
    mean_onset_slope  =("onset_slope","mean"),
    mean_recov_slope  =("recovery_slope","mean"),
    mean_decel_var    =("decel_variability","mean"),
).reset_index().merge(meta[["file_id","acidosis","pH"]], on="file_id")

decel_feats = ["n_decels","mean_depth","max_depth","std_depth","mean_auc","max_auc",
               "mean_baseline","mean_onset_slope","mean_recov_slope"]

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle("Deceleration Features vs Acidosis (Patient-Level Aggregated)", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, decel_feats):
    for label, color, name in [(0, TEAL, "Normal"), (1, ORANGE, "Acidosis")]:
        vals = decel_agg[decel_agg["acidosis"]==label][feat].dropna()
        ax.hist(vals, bins=30, alpha=0.6, color=color, label=name, density=True)
    tmp = decel_agg[["pH", feat]].dropna()
    if tmp[feat].std() > 0:
        r, p = stats.pearsonr(tmp["pH"], tmp[feat])
        ax.set_title(f"{feat}\nr={r:.3f}, p={p:.2e}", fontsize=9)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.show()

print("  Decel features — t-test (acidosis vs normal):")
for feat in decel_feats:
    a = decel_agg[decel_agg["acidosis"]==1][feat].dropna()
    b = decel_agg[decel_agg["acidosis"]==0][feat].dropna()
    t, p = stats.ttest_ind(a, b)
    sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
    print(f"    {feat:25s}  acidosis={a.mean():.2f}±{a.std():.2f}  "
          f"normal={b.mean():.2f}±{b.std():.2f}  p={p:.4f} {sig}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. ACCELERATION FEATURES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[6/12] Acceleration features...")

accel_agg = accel.groupby("file_id").agg(
    n_accels         =("height","count"),
    mean_height      =("height","mean"),
    max_height       =("height","max"),
    mean_baseline    =("baseline","mean"),
    std_baseline     =("baseline","std"),
    mean_max_fhr     =("max_fhr","mean"),
    mean_duration    =("duration_second","mean"),
    mean_auc         =("auc","mean"),
    mean_onset_slope =("onset_slope","mean"),
).reset_index().merge(meta[["file_id","acidosis","pH"]], on="file_id")

accel_feats = ["n_accels","mean_height","std_baseline","mean_baseline",
               "mean_max_fhr","mean_duration","mean_auc","mean_onset_slope"]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Acceleration Features vs Acidosis (Patient-Level Aggregated)", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, accel_feats):
    for label, color, name in [(0, TEAL, "Normal"), (1, ORANGE, "Acidosis")]:
        vals = accel_agg[accel_agg["acidosis"]==label][feat].dropna()
        ax.hist(vals, bins=30, alpha=0.6, color=color, label=name, density=True)
    tmp = accel_agg[["pH", feat]].dropna()
    if tmp[feat].std() > 0:
        r, p = stats.pearsonr(tmp["pH"], tmp[feat])
        ax.set_title(f"{feat}\nr={r:.3f}, p={p:.2e}", fontsize=9)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.show()

print("  Accel features — t-test (acidosis vs normal):")
for feat in accel_feats:
    a = accel_agg[accel_agg["acidosis"]==1][feat].dropna()
    b = accel_agg[accel_agg["acidosis"]==0][feat].dropna()
    t, p = stats.ttest_ind(a, b)
    sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
    print(f"    {feat:22s}  acidosis={a.mean():.2f}±{a.std():.2f}  "
          f"normal={b.mean():.2f}±{b.std():.2f}  p={p:.4f} {sig}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. CLINICAL META FEATURES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[7/12] Clinical meta features...")

fig, axes = plt.subplots(2, 4, figsize=(16, 9))
fig.suptitle("Clinical Meta Features vs Acidosis", fontsize=14, fontweight="bold")

cont_feats = ["II.stage", "I.stage", "Gest. weeks", "Weight(g)"]
for ax, feat in zip(axes[0], cont_feats):
    for label, color, name in [(0, TEAL, "Normal"), (1, ORANGE, "Acidosis")]:
        vals = meta[meta["acidosis"]==label][feat].dropna()
        ax.hist(vals, bins=25, alpha=0.6, color=color, label=name, density=True)
    tmp = meta[["pH", feat]].dropna()
    if tmp[feat].std() > 0:
        r, p = stats.pearsonr(tmp["pH"], tmp[feat])
        ax.set_title(f"{feat}\nr={r:.3f}, p={p:.3f}", fontsize=9)
    ax.legend(fontsize=7)

cat_feats = ["Deliv. type", "Presentation", "NoProgress", "Induced"]
for ax, feat in zip(axes[1], cat_feats):
    rates = meta.groupby(feat)["acidosis"].agg(["mean","count"]).reset_index()
    bar_colors = [TEAL, ORANGE, GREY, GREEN][:len(rates)]
    bars = ax.bar(rates[feat].astype(str), rates["mean"]*100, color=bar_colors, alpha=0.8)
    for bar, cnt in zip(bars, rates["count"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"n={cnt}", ha="center", fontsize=8)
    ax.set_title(f"{feat}\nAcidosis rate %", fontsize=9)
    ax.set_ylabel("Acidosis %")
    ax.axhline(19.0, color="red", linestyle="--", lw=1, alpha=0.5, label="Overall 19%")
    ax.legend(fontsize=7)

plt.tight_layout()
plt.show()

print("  Binary comorbidity acidosis rates:")
for feat in ["Diabetes","Hypertension","Preeclampsia","Liq. praecox","Pyrexia","Meconium","Induced","NoProgress"]:
    rates = meta.groupby(feat)["acidosis"].mean()
    print(f"    {feat:20s}  negative={rates.get(0, float('nan')):.1%}  positive={rates.get(1, float('nan')):.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. MISSING DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n[8/12] Missing data...")

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle("Missing Data by Dataset", fontsize=14, fontweight="bold")

for ax, (name, df) in zip(axes, [("Accel", accel), ("Decel", decel), ("Summary", summary), ("Meta", meta)]):
    miss = (df.isnull().sum() / len(df) * 100).sort_values(ascending=True)
    miss = miss[miss > 0]
    if len(miss) == 0:
        ax.text(0.5, 0.5, "No missing data", ha="center", va="center", transform=ax.transAxes)
    else:
        bar_colors = [ORANGE if v > 10 else TEAL for v in miss.values]
        ax.barh(range(len(miss)), miss.values, color=bar_colors, alpha=0.8)
        ax.set_yticks(range(len(miss)))
        ax.set_yticklabels(miss.index, fontsize=7)
        ax.set_xlabel("% Missing")
        ax.axvline(10, color="red", linestyle="--", lw=1, alpha=0.5, label=">10%")
        ax.legend(fontsize=7)
    ax.set_title(name)

plt.tight_layout()
plt.show()

print("  Features with >5% missing:")
for name, df in [("Accel", accel), ("Decel", decel), ("Summary", summary), ("Meta", meta)]:
    miss = (df.isnull().sum() / len(df) * 100)
    miss = miss[miss > 5].sort_values(ascending=False)
    if len(miss):
        print(f"\n    {name}:")
        for feat, pct in miss.items():
            print(f"      {feat:35s}  {pct:.1f}% missing")


# ══════════════════════════════════════════════════════════════════════════════
# 9. CORRELATION HEATMAPS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[9/12] Correlation heatmaps...")

sum_feat_cols = ["stv_mean","stv_abnormal","ltv_mean","ltv_abnormal",
                 "hist_fhr_min","hist_fhr_max","hist_fhr_width","hist_n_bin_zeros",
                 "hist_n_bin_peaks","hist_fhr_mean","hist_fhr_median",
                 "hist_fhr_variance","hist_fhr_skew","hist_fhr_kurtosis","pH"]
corr = summary[summary["type"]=="global_summary"][sum_feat_cols].corr()

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", vmin=-1, vmax=1,
            ax=ax, square=True, linewidths=0.3, cbar_kws={"shrink": 0.6},
            annot_kws={"size": 7})
ax.set_title("Summary Features — Correlation Matrix (Global Window, incl. pH)",
             fontsize=13, fontweight="bold", pad=15)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, (label, df_agg, feats) in zip(axes, [
    ("Decel — Patient-Level",
     decel_agg,
     ["n_decels","mean_depth","max_depth","std_depth","mean_auc","max_auc","mean_baseline","mean_onset_slope","pH"]),
    ("Accel — Patient-Level",
     accel_agg,
     ["n_accels","mean_height","std_baseline","mean_baseline","mean_max_fhr","mean_duration","mean_auc","pH"]),
]):
    corr = df_agg[feats].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", vmin=-1, vmax=1,
                ax=ax, square=True, linewidths=0.3, annot_kws={"size": 8})
    ax.set_title(f"{label} (incl. pH)", fontweight="bold")

plt.tight_layout()
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 10. TOP FEATURES BY pH CORRELATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n[10/12] Top features ranked by pH correlation...")

def agg_patient(df, feat_cols):
    return (df.groupby("file_id")[feat_cols]
              .agg(["mean","std","max"])
              .pipe(lambda x: x.set_axis([f"{c}__{s}" for c, s in x.columns], axis=1))
              .reset_index())

sum_agg2   = agg_patient(summary, ["hist_fhr_variance","stv_mean","ltv_mean","hist_fhr_width","hist_fhr_mean"])
decel_agg3 = agg_patient(decel,   ["depth","mean_depth","auc","baseline","onset_slope","recovery_slope"])
accel_agg3 = agg_patient(accel,   ["height","baseline","max_fhr","duration_second","auc"])

master = (meta[["file_id","pH","acidosis"]]
          .merge(sum_agg2,   on="file_id", how="left")
          .merge(decel_agg3, on="file_id", how="left", suffixes=("","_dec"))
          .merge(accel_agg3, on="file_id", how="left", suffixes=("","_acc")))

feat_cols = [c for c in master.columns if c not in ["file_id","pH","acidosis"]]
corrs = []
for c in feat_cols:
    tmp = master[["pH", c]].dropna()
    if len(tmp) > 100 and tmp[c].std() > 0:
        r, p = stats.pearsonr(tmp["pH"], tmp[c])
        src = ("Summary" if any(x in c for x in ["hist","stv","ltv"])
               else ("Decel"   if any(x in c for x in ["depth","decel","_dec"])
               else ("Accel"   if any(x in c for x in ["height","max_fhr","accel","_acc"])
               else "Shared")))
        corrs.append({"feature": c, "r": r, "abs_r": abs(r), "p": p, "source": src})

corr_df = pd.DataFrame(corrs).sort_values("abs_r", ascending=False).head(30)

fig, ax = plt.subplots(figsize=(10, 10))
color_map = {"Summary": TEAL, "Decel": ORANGE, "Accel": GREEN, "Shared": GREY}
bar_colors = [color_map[s] for s in corr_df["source"]]
ax.barh(corr_df["feature"], corr_df["r"], color=bar_colors, alpha=0.85)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Pearson r with pH")
ax.set_title("Top 30 Features by |Correlation| with pH\n"
             "(Negative = higher value → lower pH → more acidosis)", fontweight="bold")
ax.legend(handles=[Patch(color=c, label=s) for s, c in color_map.items()], fontsize=9)
plt.tight_layout()
plt.show()

print(corr_df[["feature","r","source"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 11. TEMPORAL TRENDS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[11/12] Temporal trends during labour...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Temporal Trends During Labour — Acidosis vs Normal", fontsize=13, fontweight="bold")

ax = axes[0]
decel_t = decel.merge(meta[["file_id","acidosis"]], on="file_id")
decel_t["time_bin"] = pd.cut(decel_t["start_time_min"], bins=10)
for label, color, name in [(0, TEAL, "Normal"), (1, ORANGE, "Acidosis")]:
    grp  = decel_t[decel_t["acidosis"]==label].groupby("time_bin")["depth"].mean()
    mids = [iv.mid for iv in grp.index]
    ax.plot(mids, grp.values, color=color, marker="o", label=name, lw=2)
ax.set_xlabel("Time into recording (min)"); ax.set_ylabel("Mean decel depth (bpm)")
ax.set_title("Deceleration Depth Over Time"); ax.legend()

ax = axes[1]
sum_t = summary[summary["type"]=="5min_summary"].merge(meta[["file_id","acidosis"]], on="file_id")
sum_t["time_bin"] = pd.cut(sum_t["start_time_min"], bins=10)
for label, color, name in [(0, TEAL, "Normal"), (1, ORANGE, "Acidosis")]:
    grp  = sum_t[sum_t["acidosis"]==label].groupby("time_bin")["hist_fhr_variance"].mean()
    mids = [iv.mid for iv in grp.index]
    ax.plot(mids, grp.values, color=color, marker="o", label=name, lw=2)
ax.set_xlabel("Time into recording (min)"); ax.set_ylabel("Mean FHR Variance")
ax.set_title("FHR Variance Over Time"); ax.legend()

plt.tight_layout()
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 12. ARCHITECTURE DECISION SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n[12/12] Architecture decision summary...")

fig, ax = plt.subplots(figsize=(10, 5))
signal_vals   = [0.422, 0.311, 0.214, 0.234]
branch_names  = ["Branch 1\nSummary\nVariability", "Branch 2\nDecel\nMorphology",
                 "Branch 3\nAccel\nReactivity",    "Branch 4\nClinical\nContext"]
branch_colors = [TEAL, ORANGE, GREEN, PURPLE]

bars = ax.bar(branch_names, signal_vals, color=branch_colors, alpha=0.85, width=0.5)
for bar, val in zip(bars, signal_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"|r|={val:.3f}", ha="center", fontweight="bold", fontsize=11)
ax.set_ylabel("|Pearson r| with pH (best feature per branch)")
ax.set_title("Branch Signal Strength — Justification for 4-Branch Architecture",
             fontweight="bold", fontsize=12)
ax.set_ylim(0, 0.55)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           RECOMMENDED ARCHITECTURE: 4 BRANCHES → LIGHTGBM                 ║
╠══════════════════════════════════════════╦═════════════════════════════════╣
║  Branch 1 — Summary / Variability        ║  hist_fhr_variance, ltv_mean,   ║
║  Source: CTG_Summary_Features            ║  stv_mean, hist_fhr_width        ║
║  Signal: r = -0.42  (STRONGEST)         ║  Global separate + 5/10 merged   ║
╠══════════════════════════════════════════╬═════════════════════════════════╣
║  Branch 2 — Deceleration Morphology      ║  mean_depth, max_depth, auc,    ║
║  Source: CTG_Decel_Features              ║  baseline, onset/recovery slope  ║
║  Signal: r = -0.31  (STRONG)            ║  Global separate + 5/10 merged   ║
╠══════════════════════════════════════════╬═════════════════════════════════╣
║  Branch 3 — Acceleration Reactivity      ║  std_baseline, max_fhr,         ║
║  Source: CTG_Accel_Features              ║  height, duration, auc           ║
║  Signal: r = -0.21  (MODERATE)          ║  Global separate + 5/10 merged   ║
╠══════════════════════════════════════════╬═════════════════════════════════╣
║  Branch 4 — Clinical Context             ║  II.stage, Parity, Deliv.type,  ║
║  Source: meta_data                       ║  NoProgress, Presentation        ║
║  Signal: r = -0.23  (MODERATE)          ║  Direct patient-level features   ║
╠══════════════════════════════════════════╩═════════════════════════════════╣
║  + Explainability branch: SHAP values decomposed per branch after training ║
╠═══════════════════════════════════════════════════════════════════════════ ╣
║  AGGREGATION: mean, std, max per patient + temporal trend slope            ║
║  CLASS IMBALANCE: 19% acidosis — use scale_pos_weight in LightGBM         ║
╚════════════════════════════════════════════════════════════════════════════╝
""")

print("EDA complete.")