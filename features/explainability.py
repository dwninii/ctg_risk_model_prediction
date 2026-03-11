"""
explainability.py
═════════════════
Branch-level explainability for the CTG acidosis risk model.

No external explainability libraries required — works purely on
the 4 branch risk scores produced by branches.py.

Outputs:
  1. Branch contribution heatmap — all patients
  2. Global branch summary — acidosis vs normal
  3. Waterfall plots — individual patient explanations
  4. High-risk patient profiles
  5. False negative analysis — the 15 missed acidosis cases
  6. Risk explanation report — CSV with per-patient text summaries
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from config import (
    TARGET_COL, RESULT_DIR, PLOT_DIR, MODEL_DIR,
    RANDOM_STATE, CV_FOLDS,
)

# ── Constants ──────────────────────────────────────────────────────────────────
SCORE_COLS = ["score_summary", "score_decel", "score_accel", "score_clinical"]

BRANCH_LABELS = {
    "score_summary":  "Summary / FHR Variability",
    "score_decel":    "Deceleration Morphology",
    "score_accel":    "Acceleration Reactivity",
    "score_clinical": "Clinical Context",
}

BRANCH_COLORS = {
    "score_summary":  "#1A6B72",
    "score_decel":    "#C05621",
    "score_accel":    "#276749",
    "score_clinical": "#6B46C1",
}

RISK_COLORS = {
    "Very Low":  "#276749",
    "Low":       "#1A6B72",
    "Medium":    "#E8A838",
    "High":      "#C05621",
    "Very High": "#7B2D2D",
}


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_risk_tier(score):
    if score < 0.20: return "Very Low"
    if score < 0.40: return "Low"
    if score < 0.60: return "Medium"
    if score < 0.80: return "High"
    return "Very High"


def load_artifacts():
    """Load meta features, OOF probabilities, and final models."""
    # Load feature matrix to get file_ids
    feat_path = os.path.join(RESULT_DIR, "feature_matrix.csv")
    feature_matrix = pd.read_csv(feat_path)

    # Load branch metrics
    metrics_path = os.path.join(RESULT_DIR, "branch_metrics.json")
    with open(metrics_path) as f:
        branch_metrics = json.load(f)

    # Load final metrics
    final_metrics_path = os.path.join(RESULT_DIR, "metrics.json")
    with open(final_metrics_path) as f:
        final_metrics = json.load(f)

    return feature_matrix, branch_metrics, final_metrics


def rebuild_meta_features(feature_matrix):
    """
    Rebuild the meta-feature matrix (branch OOF scores) by re-running
    inference through the saved branch models.
    """
    from sklearn.model_selection import StratifiedKFold

    y = feature_matrix[TARGET_COL]
    BRANCHES = {
        "summary":  "sum__",
        "decel":    "dec__",
        "accel":    "acc__",
        "clinical": "clin__",
    }

    meta_scores = {}

    for branch_name, prefix in BRANCHES.items():
        # Load saved models
        model_path = os.path.join(MODEL_DIR, f"branch_{branch_name}.pkl")
        with open(model_path, "rb") as f:
            models = pickle.load(f)

        # Load selected features
        sel_path = os.path.join(RESULT_DIR, f"selected_features_{branch_name}.json")
        if os.path.exists(sel_path):
            with open(sel_path) as f:
                selected_cols = json.load(f)
        else:
            selected_cols = [c for c in feature_matrix.columns if c.startswith(prefix)]

        X = feature_matrix[selected_cols]

        # Regenerate OOF scores using saved fold models
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        oof_scores = np.zeros(len(y))

        for fold_idx, (_, val_idx) in enumerate(skf.split(X, y)):
            model = models[fold_idx]
            oof_scores[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]

        meta_scores[f"score_{branch_name}"] = oof_scores

    meta_features = pd.DataFrame(meta_scores, index=feature_matrix.index)
    meta_features[TARGET_COL] = y.values
    meta_features["file_id"]  = feature_matrix["file_id"].values

    return meta_features


def get_oof_probabilities(meta_features):
    """
    Rebuild the final OOF probabilities from the saved final model.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.isotonic import IsotonicRegression

    y = meta_features[TARGET_COL]

    # Calibrate scores
    cal_features = meta_features.copy()
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for col in SCORE_COLS:
        cal_scores = np.zeros(len(y))
        for train_idx, val_idx in skf.split(meta_features[SCORE_COLS], y):
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(meta_features[col].iloc[train_idx].values,
                    y.iloc[train_idx].values)
            cal_scores[val_idx] = iso.predict(
                meta_features[col].iloc[val_idx].values)
        cal_features[f"{col}_cal"] = cal_scores

    # Get final OOF probs from saved models
    cal_cols = [f"{c}_cal" for c in SCORE_COLS]
    X = cal_features[cal_cols]

    model_path = os.path.join(MODEL_DIR, "final_model.pkl")
    with open(model_path, "rb") as f:
        models = pickle.load(f)

    oof_probs = np.zeros(len(y))
    for fold_idx, (_, val_idx) in enumerate(skf.split(X, y)):
        model = models[fold_idx]
        oof_probs[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]

    return oof_probs


# ══════════════════════════════════════════════════════════════════════════════
# 1. BRANCH CONTRIBUTION HEATMAP
# ══════════════════════════════════════════════════════════════════════════════

def plot_branch_heatmap(meta_features, oof_probs):
    """
    Heatmap of branch scores for all patients, sorted by final risk score.
    Rows = patients, columns = 4 branch scores.
    Colour = score value (low=teal, high=red).
    """
    print("\n1. Generating branch contribution heatmap...")
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = meta_features.copy()
    df["final_prob"] = oof_probs
    df["risk_tier"]  = df["final_prob"].apply(get_risk_tier)
    df = df.sort_values("final_prob", ascending=False).reset_index(drop=True)

    score_matrix = df[SCORE_COLS].values

    cmap = LinearSegmentedColormap.from_list(
        "risk", ["#E8F5F6", "#1A6B72", "#E8A838", "#C05621", "#7B2D2D"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 10),
                             gridspec_kw={"width_ratios": [4, 1]})

    # Heatmap
    ax = axes[0]
    im = ax.imshow(score_matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(
        [BRANCH_LABELS[c].replace(" / ", "\n").replace(" ", "\n", 1)
         for c in SCORE_COLS],
        fontsize=9
    )
    ax.set_ylabel("Patients (sorted by final risk, highest first)")
    ax.set_title("Branch Score Heatmap — All Patients\n(sorted by final risk score)",
                 fontweight="bold")

    # Add tier dividers
    tier_counts = df["risk_tier"].value_counts()
    tier_order  = ["Very High", "High", "Medium", "Low", "Very Low"]
    cumulative  = 0
    for tier in tier_order:
        count = tier_counts.get(tier, 0)
        if count > 0:
            cumulative += count
            ax.axhline(cumulative - 0.5, color="white", lw=1.5, alpha=0.8)
            ax.text(4.1, cumulative - count/2,
                    f"{tier}\n(n={count})",
                    va="center", fontsize=7, color=RISK_COLORS.get(tier, "grey"))

    plt.colorbar(im, ax=ax, label="Branch Risk Score", shrink=0.6)

    # Final probability bar chart on right
    ax2 = axes[1]
    colors = [RISK_COLORS.get(t, "grey") for t in df["risk_tier"]]
    ax2.barh(range(len(df)), df["final_prob"], color=colors, alpha=0.8)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Final Risk")
    ax2.set_title("Final\nRisk Score", fontweight="bold", fontsize=9)
    ax2.axvline(0.291, color="black", linestyle="--", lw=1, alpha=0.6,
                label="Threshold")
    ax2.set_yticks([])

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "branch_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. GLOBAL BRANCH SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def plot_global_branch_summary(meta_features):
    """
    For each branch, show mean score ± std for acidosis vs normal.
    Immediately shows which branches separate the classes best.
    """
    print("\n2. Generating global branch summary...")
    os.makedirs(PLOT_DIR, exist_ok=True)

    normal   = meta_features[meta_features[TARGET_COL] == 0]
    acidosis = meta_features[meta_features[TARGET_COL] == 1]

    x      = np.arange(4)
    width  = 0.35
    labels = [BRANCH_LABELS[c] for c in SCORE_COLS]

    norm_means = [normal[c].mean()   for c in SCORE_COLS]
    norm_stds  = [normal[c].std()    for c in SCORE_COLS]
    acid_means = [acidosis[c].mean() for c in SCORE_COLS]
    acid_stds  = [acidosis[c].std()  for c in SCORE_COLS]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Branch Score Summary — Acidosis vs Normal",
                 fontsize=14, fontweight="bold")

    # Mean scores with error bars
    ax = axes[0]
    bars1 = ax.bar(x - width/2, norm_means, width, yerr=norm_stds,
                   label="Normal",   color="#1A6B72", alpha=0.8, capsize=5)
    bars2 = ax.bar(x + width/2, acid_means, width, yerr=acid_stds,
                   label="Acidosis", color="#C05621", alpha=0.8, capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean Branch Risk Score")
    ax.set_title("Mean Branch Scores ± Std", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Separation ratio (acidosis mean / normal mean)
    ax2 = axes[1]
    ratios = [a/n if n > 0 else 0 for a, n in zip(acid_means, norm_means)]
    bar_colors = [BRANCH_COLORS[c] for c in SCORE_COLS]
    bars = ax2.bar(labels, ratios, color=bar_colors, alpha=0.85)
    for bar, ratio in zip(bars, ratios):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{ratio:.2f}x", ha="center", fontweight="bold", fontsize=11)
    ax2.axhline(1.0, color="grey", linestyle="--", lw=1,
                label="No separation (1.0x)")
    ax2.set_ylabel("Acidosis / Normal Mean Score Ratio")
    ax2.set_title("Branch Separation Ratio\n(higher = better discrimination)",
                  fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "global_branch_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path}")

    # Print separation stats
    print("\n   Branch separation (acidosis mean vs normal mean):")
    for col, ratio, am, nm in zip(SCORE_COLS, ratios, acid_means, norm_means):
        print(f"   {BRANCH_LABELS[col]:35s}  "
              f"Normal: {nm:.3f}  Acidosis: {am:.3f}  Ratio: {ratio:.2f}x")


# ══════════════════════════════════════════════════════════════════════════════
# 3. WATERFALL PLOT — INDIVIDUAL PATIENT
# ══════════════════════════════════════════════════════════════════════════════

def plot_waterfall(meta_features, oof_probs, patient_idx=None, label=None):
    """
    Waterfall chart for a single patient showing how each branch score
    contributes to moving the prediction from baseline to final risk.

    patient_idx: integer row index in meta_features
                 if None, picks the highest-risk acidosis patient
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    if patient_idx is None:
        # Default: highest-risk true acidosis patient
        acidosis_idx = meta_features[meta_features[TARGET_COL] == 1].index
        patient_idx  = acidosis_idx[np.argmax(oof_probs[acidosis_idx])]

    baseline   = oof_probs.mean()
    final_prob = oof_probs[patient_idx]
    actual     = meta_features[TARGET_COL].iloc[patient_idx]
    file_id    = meta_features["file_id"].iloc[patient_idx] \
                 if "file_id" in meta_features.columns else patient_idx
    risk_tier  = get_risk_tier(final_prob)

    # Compute per-branch contribution as deviation from population mean
    contributions = []
    for col in SCORE_COLS:
        pop_mean  = meta_features[col].mean()
        pat_score = meta_features[col].iloc[patient_idx]
        contrib   = pat_score - pop_mean
        contributions.append({
            "branch":  BRANCH_LABELS[col],
            "score":   pat_score,
            "contrib": contrib,
            "color":   BRANCH_COLORS[col],
        })

    # Sort by absolute contribution
    contributions.sort(key=lambda x: abs(x["contrib"]), reverse=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Draw waterfall bars
    running = baseline
    for i, c in enumerate(contributions):
        color  = "#C05621" if c["contrib"] >= 0 else "#1A6B72"
        height = abs(c["contrib"])
        bottom = min(running, running + c["contrib"])
        ax.bar(i, height, bottom=bottom, color=color, alpha=0.85, width=0.5)
        ax.text(i, running + c["contrib"] + (0.005 if c["contrib"] >= 0 else -0.015),
                f"{c['contrib']:+.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.text(i, -0.08,
                f"{c['branch']}\n(score={c['score']:.3f})",
                ha="center", fontsize=8, va="top")
        running += c["contrib"]

    # Baseline and final markers
    ax.axhline(baseline, color="grey", linestyle="--", lw=1.5,
               label=f"Population baseline ({baseline:.3f})")
    ax.axhline(final_prob, color="black", linestyle="-", lw=1.5,
               label=f"Final risk score ({final_prob:.3f})")
    ax.axhline(0.291, color="#E07040", linestyle=":", lw=1.5,
               label="Decision threshold (0.291)")

    ax.set_xlim(-0.6, len(contributions) - 0.4)
    ax.set_ylim(-0.12, max(1.0, final_prob + 0.1))
    ax.set_xticks(range(len(contributions)))
    ax.set_xticklabels([])
    ax.set_ylabel("Risk Score")
    ax.set_title(
        f"Patient {file_id} — Branch Contribution Waterfall\n"
        f"Actual: {'Acidosis ⚠' if actual == 1 else 'Normal ✓'}  |  "
        f"Risk Tier: {risk_tier}  |  Final Score: {final_prob:.3f}",
        fontweight="bold"
    )

    # Colour legend for direction
    pos_patch = mpatches.Patch(color="#C05621", alpha=0.85, label="↑ Increases risk")
    neg_patch = mpatches.Patch(color="#1A6B72", alpha=0.85, label="↓ Decreases risk")
    handles, labels_leg = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [pos_patch, neg_patch], fontsize=8, loc="upper right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    fname = f"waterfall_{label or patient_idx}.png"
    path  = os.path.join(PLOT_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# 4. HIGH-RISK PATIENT PROFILES
# ══════════════════════════════════════════════════════════════════════════════

def plot_high_risk_profiles(meta_features, oof_probs):
    """
    For all patients in the High risk tier (final_prob >= 0.6),
    show a heatmap of their 4 branch scores with actual outcome marked.
    """
    print("\n4. Generating high-risk patient profiles...")
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = meta_features.copy()
    df["final_prob"] = oof_probs
    df["risk_tier"]  = df["final_prob"].apply(get_risk_tier)

    high_risk = df[df["final_prob"] >= 0.6].sort_values(
        "final_prob", ascending=False).reset_index(drop=True)

    if len(high_risk) == 0:
        print("   No patients in High risk tier — skipping.")
        return

    print(f"   High-risk patients (score ≥ 0.6): {len(high_risk)}")
    print(f"   Actual acidosis among them: "
          f"{high_risk[TARGET_COL].sum()} / {len(high_risk)} "
          f"({high_risk[TARGET_COL].mean():.1%})")

    score_matrix = high_risk[SCORE_COLS].values
    cmap = LinearSegmentedColormap.from_list(
        "risk", ["#E8F5F6", "#1A6B72", "#E8A838", "#C05621", "#7B2D2D"])

    fig, axes = plt.subplots(1, 2, figsize=(13, max(6, len(high_risk) * 0.3)),
                             gridspec_kw={"width_ratios": [4, 1]})

    ax = axes[0]
    im = ax.imshow(score_matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels([BRANCH_LABELS[c] for c in SCORE_COLS],
                       fontsize=9, rotation=15, ha="right")

    # Y-axis: patient IDs with outcome marker
    y_labels = []
    for _, row in high_risk.iterrows():
        fid    = row.get("file_id", "")
        marker = " ⚠" if row[TARGET_COL] == 1 else " ✓"
        y_labels.append(f"{fid}{marker}")
    ax.set_yticks(range(len(high_risk)))
    ax.set_yticklabels(y_labels, fontsize=7)
    ax.set_title("High-Risk Patient Branch Scores\n⚠ = Actual Acidosis  ✓ = Normal",
                 fontweight="bold")
    plt.colorbar(im, ax=ax, label="Branch Score", shrink=0.6)

    # Final probability bars
    ax2 = axes[1]
    colors = ["#C05621" if t == 1 else "#1A6B72"
              for t in high_risk[TARGET_COL]]
    ax2.barh(range(len(high_risk)), high_risk["final_prob"],
             color=colors, alpha=0.8)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Final Risk")
    ax2.set_title("Final\nRisk", fontweight="bold", fontsize=9)
    ax2.axvline(0.291, color="black", linestyle="--", lw=1)
    ax2.set_yticks([])

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "high_risk_profiles.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. FALSE NEGATIVE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def plot_false_negative_analysis(meta_features, oof_probs, threshold=0.291):
    """
    Deep dive on missed acidosis cases (false negatives).
    Compares branch scores of FN patients vs TP patients.
    """
    print("\n5. Generating false negative analysis...")
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = meta_features.copy()
    df["final_prob"] = oof_probs
    df["predicted"]  = (df["final_prob"] >= threshold).astype(int)

    acidosis = df[df[TARGET_COL] == 1]
    tp = acidosis[acidosis["predicted"] == 1]  # caught
    fn = acidosis[acidosis["predicted"] == 0]  # missed

    print(f"   True Positives (caught):  {len(tp)}")
    print(f"   False Negatives (missed): {len(fn)}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"False Negative Analysis — Missed vs Caught Acidosis Cases\n"
                 f"(threshold = {threshold})",
                 fontsize=13, fontweight="bold")

    # Branch score comparison
    ax = axes[0]
    x     = np.arange(4)
    width = 0.35
    labels = [BRANCH_LABELS[c] for c in SCORE_COLS]

    tp_means = [tp[c].mean() for c in SCORE_COLS]
    fn_means = [fn[c].mean() for c in SCORE_COLS]
    tp_stds  = [tp[c].std()  for c in SCORE_COLS]
    fn_stds  = [fn[c].std()  for c in SCORE_COLS]

    ax.bar(x - width/2, tp_means, width, yerr=tp_stds,
           label=f"Caught (TP, n={len(tp)})", color="#1A6B72", alpha=0.85, capsize=4)
    ax.bar(x + width/2, fn_means, width, yerr=fn_stds,
           label=f"Missed (FN, n={len(fn)})", color="#C05621", alpha=0.85, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean Branch Score")
    ax.set_title("Branch Scores: Caught vs Missed Acidosis", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Final probability distribution
    ax2 = axes[1]
    ax2.hist(tp["final_prob"], bins=15, alpha=0.7, color="#1A6B72",
             label=f"Caught (n={len(tp)})", density=True)
    ax2.hist(fn["final_prob"], bins=15, alpha=0.7, color="#C05621",
             label=f"Missed (n={len(fn)})", density=True)
    ax2.axvline(threshold, color="black", linestyle="--", lw=1.5,
                label=f"Threshold ({threshold})")
    ax2.set_xlabel("Final Risk Score")
    ax2.set_ylabel("Density")
    ax2.set_title("Final Risk Score Distribution\nCaught vs Missed", fontweight="bold")
    ax2.legend()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "false_negative_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path}")

    # Print FN patient details
    print("\n   Missed acidosis patients — branch scores:")
    print(f"   {'file_id':>10}  {'final_prob':>10}  "
          f"{'sum':>6}  {'dec':>6}  {'acc':>6}  {'clin':>6}")
    print("   " + "-" * 58)
    for _, row in fn.sort_values("final_prob", ascending=False).iterrows():
        fid = row.get("file_id", "?")
        print(f"   {str(fid):>10}  {row['final_prob']:>10.3f}  "
              f"{row['score_summary']:>6.3f}  {row['score_decel']:>6.3f}  "
              f"{row['score_accel']:>6.3f}  {row['score_clinical']:>6.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. RISK EXPLANATION REPORT
# ══════════════════════════════════════════════════════════════════════════════

def generate_explanation_report(meta_features, oof_probs, threshold=0.291):
    """
    Generate a per-patient text explanation CSV.

    For each patient:
      - Risk tier
      - Final score
      - Primary driver branch
      - Supporting branches
      - Plain text clinical summary
    """
    print("\n6. Generating risk explanation report...")
    os.makedirs(RESULT_DIR, exist_ok=True)

    df = meta_features.copy()
    df["final_prob"] = oof_probs
    df["risk_tier"]  = df["final_prob"].apply(get_risk_tier)
    df["predicted"]  = (df["final_prob"] >= threshold).astype(int)

    pop_means = {col: meta_features[col].mean() for col in SCORE_COLS}

    rows = []
    for _, patient in df.iterrows():
        # Rank branches by how elevated they are vs population mean
        elevations = {
            col: patient[col] - pop_means[col]
            for col in SCORE_COLS
        }
        ranked = sorted(elevations.items(), key=lambda x: x[1], reverse=True)

        primary   = ranked[0]
        secondary = [r for r in ranked[1:] if r[1] > 0]

        # Build text explanation
        risk_tier  = patient["risk_tier"]
        final_prob = patient["final_prob"]
        predicted  = patient["predicted"]
        actual     = patient[TARGET_COL]

        primary_label = BRANCH_LABELS[primary[0]]

        if predicted == 1:
            if len(secondary) > 0:
                sec_labels = ", ".join(BRANCH_LABELS[s[0]] for s in secondary)
                explanation = (
                    f"FLAGGED {risk_tier.upper()} RISK (score={final_prob:.3f}). "
                    f"Primary driver: {primary_label} "
                    f"(+{primary[1]:.3f} above average). "
                    f"Supporting signals: {sec_labels}."
                )
            else:
                explanation = (
                    f"FLAGGED {risk_tier.upper()} RISK (score={final_prob:.3f}). "
                    f"Primary driver: {primary_label} "
                    f"(+{primary[1]:.3f} above average). "
                    f"Other branches within normal range."
                )
        else:
            explanation = (
                f"CLEARED {risk_tier.upper()} RISK (score={final_prob:.3f}). "
                f"All branch scores within acceptable range. "
                f"Lowest risk signal: {BRANCH_LABELS[ranked[-1][0]]}."
            )

        rows.append({
            "file_id":          patient.get("file_id", ""),
            "final_risk_score": round(final_prob, 4),
            "risk_tier":        risk_tier,
            "predicted_acidosis": predicted,
            "actual_acidosis":  int(actual),
            "correct":          int(predicted == actual),
            "score_summary":    round(patient["score_summary"], 4),
            "score_decel":      round(patient["score_decel"], 4),
            "score_accel":      round(patient["score_accel"], 4),
            "score_clinical":   round(patient["score_clinical"], 4),
            "primary_driver":   primary_label,
            "primary_elevation": round(primary[1], 4),
            "explanation":      explanation,
        })

    report = pd.DataFrame(rows)
    path   = os.path.join(RESULT_DIR, "risk_explanation_report.csv")
    report.to_csv(path, index=False)
    print(f"   Saved: {path}")

    # Summary stats
    print(f"\n   Report summary:")
    print(f"   Total patients:    {len(report)}")
    print(f"   Flagged:           {report['predicted_acidosis'].sum()}")
    print(f"   Cleared:           {(report['predicted_acidosis']==0).sum()}")
    print(f"   Correct:           {report['correct'].sum()} ({report['correct'].mean():.1%})")
    print(f"\n   Primary drivers across all flagged patients:")
    flagged = report[report["predicted_acidosis"] == 1]
    print(flagged["primary_driver"].value_counts().to_string())

    # Show 3 example explanations
    print("\n   Example explanations:")
    examples = pd.concat([
        report[report["actual_acidosis"]==1].head(2),
        report[report["actual_acidosis"]==0].head(1),
    ])
    for _, row in examples.iterrows():
        print(f"\n   Patient {row['file_id']}:")
        print(f"   {row['explanation']}")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_explainability():
    """Run the full explainability pipeline."""

    print("=" * 65)
    print("EXPLAINABILITY PIPELINE")
    print("=" * 65)

    # ── Load ───────────────────────────────────────────────────────────────────
    print("\nLoading artifacts...")
    feature_matrix, branch_metrics, final_metrics = load_artifacts()
    print(f"  Feature matrix: {feature_matrix.shape}")
    print(f"  Final model AUC: {final_metrics['oof_auc']}")

    # ── Rebuild meta features and OOF probs ───────────────────────────────────
    print("\nRebuilding branch scores from saved models...")
    meta_features = rebuild_meta_features(feature_matrix)
    oof_probs     = get_oof_probabilities(meta_features)
    print(f"  Meta features: {meta_features.shape}")
    print(f"  OOF prob range: {oof_probs.min():.3f} — {oof_probs.max():.3f}")

    threshold = final_metrics.get("optimal_threshold", 0.291)

    # ── Run all explainability modules ─────────────────────────────────────────
    plot_branch_heatmap(meta_features, oof_probs)
    plot_global_branch_summary(meta_features)

    # Waterfall — highest risk true acidosis patient
    print("\n3. Generating waterfall plots...")
    acidosis_idx = np.where(meta_features[TARGET_COL].values == 1)[0]
    top_acidosis = acidosis_idx[np.argmax(oof_probs[acidosis_idx])]
    plot_waterfall(meta_features, oof_probs,
                   patient_idx=top_acidosis, label="highest_risk_acidosis")

    # Waterfall — a false negative (missed acidosis)
    predicted = (oof_probs >= threshold).astype(int)
    fn_idx    = np.where(
        (meta_features[TARGET_COL].values == 1) & (predicted == 0)
    )[0]
    if len(fn_idx) > 0:
        plot_waterfall(meta_features, oof_probs,
                       patient_idx=fn_idx[0], label="missed_acidosis_fn")

    plot_high_risk_profiles(meta_features, oof_probs)
    plot_false_negative_analysis(meta_features, oof_probs, threshold)
    report = generate_explanation_report(meta_features, oof_probs, threshold)

    print("\n" + "=" * 65)
    print("EXPLAINABILITY COMPLETE")
    print("=" * 65)
    print(f"  Plots saved to:   outputs/plots/")
    print(f"  Report saved to:  outputs/results/risk_explanation_report.csv")

    return meta_features, oof_probs, report


if __name__ == "__main__":
    run_explainability()