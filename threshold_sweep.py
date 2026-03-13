"""
threshold_sweep.py
══════════════════
Sweep all possible decision thresholds and show the full
sensitivity / specificity / PPV / NPV tradeoff curve.

Loads saved models — no retraining required.

Usage:
  python threshold_sweep.py

Outputs:
  outputs/plots/threshold_sweep.png
  outputs/results/threshold_sweep.csv
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_curve, auc

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'features'))

from config import (
    TARGET_COL, RESULT_DIR, PLOT_DIR, MODEL_DIR,
    RANDOM_STATE, CV_FOLDS,
)

SCORE_COLS = ["score_summary", "score_decel", "score_accel", "score_clinical"]


# ── Load OOF probabilities ─────────────────────────────────────────────────

def get_oof_probs():
    """Rebuild OOF probabilities from saved models."""
    from explainability import rebuild_meta_features, get_oof_probabilities

    feat_path      = os.path.join(RESULT_DIR, "feature_matrix.csv")
    feature_matrix = pd.read_csv(feat_path)

    meta_features = rebuild_meta_features(feature_matrix)
    oof_probs     = get_oof_probabilities(meta_features)
    y             = meta_features[TARGET_COL].values

    return oof_probs, y


# ── Sweep ──────────────────────────────────────────────────────────────────

def sweep_thresholds(oof_probs, y):
    """Compute metrics at every threshold from 0.05 to 0.95."""
    thresholds = np.arange(0.05, 0.96, 0.01)
    rows = []

    for t in thresholds:
        preds = (oof_probs >= t).astype(int)

        tp = int(((preds == 1) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv  = tn / (tn + fn) if (tn + fn) > 0 else 0
        f1   = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 0
        j    = sens + spec - 1

        rows.append({
            "threshold":   round(t, 2),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "ppv":         round(ppv,  4),
            "npv":         round(npv,  4),
            "f1":          round(f1,   4),
            "youden_j":    round(j,    4),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "flagged":     tp + fp,
            "cleared":     tn + fn,
        })

    return pd.DataFrame(rows)


# ── Key operating points ───────────────────────────────────────────────────

def find_operating_points(df, y):
    n_acidosis = int(y.sum())

    points = {}

    # Youden's J
    j_idx = df["youden_j"].idxmax()
    points["Youden's J"] = df.loc[j_idx]

    # Sensitivity ≥ 90%
    s90 = df[df["sensitivity"] >= 0.90]
    if len(s90) > 0:
        points["Sensitivity ≥ 90%"] = s90.iloc[-1]  # highest threshold achieving 90%

    # Sensitivity ≥ 85%
    s85 = df[df["sensitivity"] >= 0.85]
    if len(s85) > 0:
        points["Sensitivity ≥ 85%"] = s85.iloc[-1]

    # PPV ≥ 50%
    p50 = df[df["ppv"] >= 0.50]
    if len(p50) > 0:
        points["PPV ≥ 50%"] = p50.iloc[0]  # lowest threshold achieving 50% PPV

    # Best F1
    f1_idx = df["f1"].idxmax()
    points["Best F1"] = df.loc[f1_idx]

    return points


# ── Plot ───────────────────────────────────────────────────────────────────

def plot_sweep(df, points, oof_probs, y):
    os.makedirs(PLOT_DIR, exist_ok=True)

    TEAL   = "#1A6B72"
    ORANGE = "#C05621"
    GREEN  = "#276749"
    PURPLE = "#6B46C1"
    GREY   = "#4A5568"

    point_colors = {
        "Youden's J":       "black",
        "Sensitivity ≥ 90%": ORANGE,
        "Sensitivity ≥ 85%": "#E8A838",
        "PPV ≥ 50%":         GREEN,
        "Best F1":           PURPLE,
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("Threshold Sweep — Sensitivity / Specificity / PPV / NPV Tradeoffs",
                 fontsize=14, fontweight="bold", y=0.98)

    # ── Panel 1: Sensitivity & Specificity ──────────────────────────────
    ax = axes[0, 0]
    ax.plot(df["threshold"], df["sensitivity"], color=ORANGE, lw=2.5,
            label="Sensitivity (catch rate)")
    ax.plot(df["threshold"], df["specificity"], color=TEAL,   lw=2.5,
            label="Specificity (clear rate)")
    ax.plot(df["threshold"], df["f1"],          color=PURPLE, lw=1.5,
            linestyle="--", label="F1 Score")

    for name, row in points.items():
        ax.axvline(row["threshold"], color=point_colors[name],
                   linestyle=":", lw=1.2, alpha=0.7)
        ax.plot(row["threshold"], row["sensitivity"],
                "o", color=point_colors[name], ms=7)

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Sensitivity vs Specificity", fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlim(0.05, 0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Panel 2: PPV & NPV ───────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(df["threshold"], df["ppv"], color=GREEN,  lw=2.5,
            label="PPV (precision — of flagged, % truly acidotic)")
    ax.plot(df["threshold"], df["npv"], color=TEAL,   lw=2.5,
            label="NPV (of cleared, % truly normal)")
    ax.axhline(0.50, color="grey", linestyle="--", lw=1,
               label="50% PPV line")

    for name, row in points.items():
        ax.axvline(row["threshold"], color=point_colors[name],
                   linestyle=":", lw=1.2, alpha=0.7)
        ax.plot(row["threshold"], row["ppv"],
                "o", color=point_colors[name], ms=7)

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("PPV vs NPV", fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlim(0.05, 0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Panel 3: False Positives & False Negatives ───────────────────────
    ax = axes[1, 0]
    ax.plot(df["threshold"], df["fp"], color=ORANGE, lw=2.5,
            label="False Positives (false alarms)")
    ax.plot(df["threshold"], df["fn"], color=TEAL,   lw=2.5,
            label="False Negatives (missed acidosis)")

    for name, row in points.items():
        ax.axvline(row["threshold"], color=point_colors[name],
                   linestyle=":", lw=1.2, alpha=0.7,
                   label=f"{name} (t={row['threshold']:.2f})")
        ax.plot(row["threshold"], row["fp"],
                "o", color=point_colors[name], ms=7)

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Number of Patients")
    ax.set_title("False Alarms vs Missed Cases", fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_xlim(0.05, 0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Panel 4: Operating points summary table ───────────────────────────
    ax = axes[1, 1]
    ax.axis("off")

    table_data = [["Operating Point", "Threshold", "Sens", "Spec", "PPV", "FP", "FN"]]
    for name, row in points.items():
        table_data.append([
            name,
            f"{row['threshold']:.2f}",
            f"{row['sensitivity']:.1%}",
            f"{row['specificity']:.1%}",
            f"{row['ppv']:.1%}",
            str(int(row['fp'])),
            str(int(row['fn'])),
        ])

    tbl = ax.table(
        cellText=table_data[1:],
        colLabels=table_data[0],
        cellLoc="center",
        loc="center",
        bbox=[0, 0.1, 1, 0.85],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)

    for j in range(len(table_data[0])):
        tbl[0, j].set_facecolor("#1A6B72")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    for i, (name, _) in enumerate(points.items(), 1):
        tbl[i, 0].set_facecolor(point_colors[name])
        tbl[i, 0].set_text_props(color="white", fontweight="bold")

    ax.set_title("Operating Point Comparison", fontweight="bold", pad=20)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "threshold_sweep.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {path}")


# ── Print summary ──────────────────────────────────────────────────────────

def print_summary(points, y):
    n_acidosis = int(y.sum())
    n_normal   = int((y == 0).sum())
    n_total    = len(y)

    print("\n" + "=" * 70)
    print("THRESHOLD SWEEP — OPERATING POINT SUMMARY")
    print("=" * 70)
    print(f"  Dataset: {n_total} patients | {n_acidosis} acidosis | {n_normal} normal\n")

    print(f"  {'Operating Point':<22} {'Thresh':>7} {'Sens':>7} {'Spec':>7} "
          f"{'PPV':>7} {'NPV':>7} {'FP':>5} {'FN':>5} {'F1':>7}")
    print("  " + "-" * 68)

    for name, row in points.items():
        print(f"  {name:<22} {row['threshold']:>7.2f} "
              f"{row['sensitivity']:>7.1%} {row['specificity']:>7.1%} "
              f"{row['ppv']:>7.1%} {row['npv']:>7.1%} "
              f"{int(row['fp']):>5} {int(row['fn']):>5} "
              f"{row['f1']:>7.4f}")

    print("\n  Interpretation:")
    print("  ─────────────────────────────────────────────────────────────")
    print("  FP = false alarms (normal patients flagged as acidosis)")
    print("  FN = missed cases (acidosis patients cleared as normal)")
    print("  PPV = of every alert fired, this % are genuinely acidotic")
    print("  NPV = of every clearance, this % are genuinely normal")
    print("\n  Clinical guidance:")
    print("  → If missing acidosis is unacceptable: use Sensitivity ≥ 90%")
    print("  → If false alarms cause alert fatigue: use PPV ≥ 50%")
    print("  → Balanced default: Youden's J or Best F1")


# ── Main ───────────────────────────────────────────────────────────────────

def run_sweep():
    print("=" * 70)
    print("THRESHOLD SWEEP")
    print("=" * 70)

    print("\nLoading saved models and rebuilding OOF probabilities...")
    oof_probs, y = get_oof_probs()
    print(f"  Patients: {len(y)} | Acidosis: {y.sum():.0f} | "
          f"OOF prob range: {oof_probs.min():.3f} — {oof_probs.max():.3f}")

    print("\nSweeping thresholds 0.05 → 0.95...")
    df = sweep_thresholds(oof_probs, y)

    # Save CSV
    os.makedirs(RESULT_DIR, exist_ok=True)
    csv_path = os.path.join(RESULT_DIR, "threshold_sweep.csv")
    df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    points = find_operating_points(df, y)
    print_summary(points, y)

    print("\nGenerating plot...")
    plot_sweep(df, points, oof_probs, y)

    print("\n" + "=" * 70)
    print("SWEEP COMPLETE")
    print("=" * 70)
    print("\n  To apply a threshold, set in src/config.py:")
    print("  DECISION_THRESHOLD = <your chosen value>")
    print("  Then update model.py to use it instead of Youden's J.")

    return df, points


if __name__ == "__main__":
    run_sweep()