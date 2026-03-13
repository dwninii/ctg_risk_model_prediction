"""
model_lr.py
═══════════
Identical to model.py but replaces the final meta LightGBM with
Logistic Regression.

Rationale: the meta model only sees 4 input features (the 4 branch
scores). LightGBM is overkill for 4 inputs — logistic regression is
simpler, less prone to overfitting, and often gives cleaner probability
estimates on small feature sets.

The 4 branch models are unchanged — only the final combination step
is swapped.

Usage (from project root):
  python train.py --meta lr      # use this file
  python train.py --meta lgbm    # use original model.py

Outputs:
  outputs/models/final_model_lr.pkl
  outputs/results/metrics_lr.json
  outputs/plots/evaluation_dashboard_lr.png
  outputs/plots/meta_importance_lr.png
  outputs/plots/risk_stratification_lr.png
  outputs/plots/score_distributions_lr.png
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from config import (
    CV_FOLDS, RANDOM_STATE, TARGET_COL,
    MODEL_DIR, PLOT_DIR, RESULT_DIR,
    APPLY_CALIBRATION,
)

# ── Constants ──────────────────────────────────────────────────────────────────
SCORE_COLS = ["score_summary", "score_decel", "score_accel", "score_clinical"]

BRANCH_COLORS = {
    "score_summary":  "#1A6B72",
    "score_decel":    "#C05621",
    "score_accel":    "#276749",
    "score_clinical": "#6B46C1",
}

BRANCH_LABELS = {
    "score_summary":  "Summary / FHR Variability",
    "score_decel":    "Deceleration Morphology",
    "score_accel":    "Acceleration Reactivity",
    "score_clinical": "Clinical Context",
}

METRICS_PATH_LR    = os.path.join(RESULT_DIR, "metrics_lr.json")
MODEL_PATH_LR      = os.path.join(MODEL_DIR,  "final_model_lr.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRATION  (identical to model.py)
# ══════════════════════════════════════════════════════════════════════════════

def calibrate_scores(meta_features: pd.DataFrame) -> pd.DataFrame:
    """Isotonic regression calibration — same as model.py."""
    print("\nCalibrating branch scores with isotonic regression...")
    y           = meta_features[TARGET_COL]
    cal_features = meta_features.copy()
    skf         = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                                  random_state=RANDOM_STATE)

    for col in SCORE_COLS:
        cal_scores = np.zeros(len(y))
        for train_idx, val_idx in skf.split(meta_features[SCORE_COLS], y):
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(meta_features[col].iloc[train_idx].values,
                    y.iloc[train_idx].values)
            cal_scores[val_idx] = iso.predict(
                meta_features[col].iloc[val_idx].values)

        cal_features[f"{col}_cal"] = cal_scores

        raw_auc = roc_auc_score(y, meta_features[col])
        cal_auc = roc_auc_score(y, cal_scores)
        print(f"  {col}:")
        print(f"    Raw  — AUC: {raw_auc:.4f} | "
              f"range: {meta_features[col].min():.3f}-{meta_features[col].max():.3f}")
        print(f"    Cal  — AUC: {cal_auc:.4f} | "
              f"range: {cal_scores.min():.3f}-{cal_scores.max():.3f}")

    return cal_features


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING — LOGISTIC REGRESSION META MODEL
# ══════════════════════════════════════════════════════════════════════════════

def train_meta_model_lr(meta_features: pd.DataFrame) -> tuple:
    """
    Train the final meta model using Logistic Regression.

    Uses a Pipeline of StandardScaler + LogisticRegression so features
    are normalised before fitting — important for LR to weight branches fairly.

    class_weight="balanced" replaces scale_pos_weight — LR's equivalent
    of LightGBM's class imbalance correction.

    C parameter controls regularisation strength (lower = more regularised).
    We try C in [0.01, 0.1, 1.0, 10.0] per fold via a light inner search
    and pick the best on validation AUC.
    """
    input_cols = (
        [f"{c}_cal" for c in SCORE_COLS]
        if APPLY_CALIBRATION and f"{SCORE_COLS[0]}_cal" in meta_features.columns
        else SCORE_COLS
    )

    X = meta_features[input_cols]
    y = meta_features[TARGET_COL]

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)

    skf       = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                                random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y))
    fold_aucs = []
    models    = []
    best_Cs   = []

    print("=" * 65)
    print("FINAL META MODEL TRAINING — LOGISTIC REGRESSION")
    print("=" * 65)
    print(f"Input features: {input_cols}")
    print(f"Calibration: {'ON' if APPLY_CALIBRATION else 'OFF'}")
    print(f"Patients: {len(y)} | Acidosis: {n_pos} ({n_pos/len(y):.1%}) | Normal: {n_neg}")
    print(f"Class weight: balanced (auto)\n")

    C_grid = [0.001, 0.01, 0.1, 1.0, 10.0]

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Light C search on validation fold
        best_C, best_auc = 0.1, 0.0
        for C in C_grid:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    solver="lbfgs",
                )),
            ])
            pipe.fit(X_train, y_train)
            val_auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
            if val_auc > best_auc:
                best_auc = val_auc
                best_C   = C

        # Refit with best C
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                C=best_C,
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
                solver="lbfgs",
            )),
        ])
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = val_probs

        fold_auc = roc_auc_score(y_val, val_probs)
        fold_aucs.append(fold_auc)
        models.append(pipe)
        best_Cs.append(best_C)

        print(f"  Fold {fold}/{CV_FOLDS} — AUC: {fold_auc:.4f} | Best C: {best_C}")

    print(f"\n  C values chosen per fold: {best_Cs}")

    # ── OOF metrics ────────────────────────────────────────────────────────────
    oof_auc   = roc_auc_score(y, oof_probs)
    oof_ap    = average_precision_score(y, oof_probs)
    oof_brier = brier_score_loss(y, oof_probs)

    fpr, tpr, thresholds = roc_curve(y, oof_probs)
    youden_idx    = np.argmax(tpr - fpr)
    opt_threshold = float(thresholds[youden_idx])
    oof_preds     = (oof_probs >= opt_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, oof_preds).ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1          = (2 * ppv * sensitivity / (ppv + sensitivity)
                   if (ppv + sensitivity) > 0 else 0)

    metrics = {
        "meta_model":     "logistic_regression",
        "oof_auc":        round(oof_auc, 4),
        "oof_ap":         round(oof_ap, 4),
        "oof_brier":      round(oof_brier, 4),
        "fold_aucs":      [round(a, 4) for a in fold_aucs],
        "fold_auc_std":   round(float(np.std(fold_aucs)), 4),
        "optimal_threshold": round(opt_threshold, 4),
        "sensitivity":    round(sensitivity, 4),
        "specificity":    round(specificity, 4),
        "ppv":            round(ppv, 4),
        "npv":            round(npv, 4),
        "f1":             round(f1, 4),
        "tp": int(tp), "fp": int(fp),
        "tn": int(tn), "fn": int(fn),
        "n_patients":     int(len(y)),
        "n_acidosis":     int(n_pos),
        "n_normal":       int(n_neg),
        "best_Cs":        best_Cs,
    }

    print(f"\n{'='*65}")
    print("FINAL META MODEL (LR) — OOF RESULTS")
    print(f"{'='*65}")
    print(f"  AUC:               {oof_auc:.4f}  (fold std: {np.std(fold_aucs):.4f})")
    print(f"  Average Precision: {oof_ap:.4f}")
    print(f"  Brier Score:       {oof_brier:.4f}")
    print(f"  Optimal threshold: {opt_threshold:.4f}  (Youden's J)")
    print(f"  Sensitivity:       {sensitivity:.4f}  ({tp}/{tp+fn} acidosis cases caught)")
    print(f"  Specificity:       {specificity:.4f}  ({tn}/{tn+fp} normal cases correctly cleared)")
    print(f"  PPV:               {ppv:.4f}")
    print(f"  NPV:               {npv:.4f}")
    print(f"  F1:                {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Acidosis")
    print(f"  Actual Normal       {tn:>4}                {fp:>4}")
    print(f"  Actual Acidosis     {fn:>4}                {tp:>4}")

    return oof_probs, fold_aucs, models, metrics, y, opt_threshold


# ══════════════════════════════════════════════════════════════════════════════
# SAVING
# ══════════════════════════════════════════════════════════════════════════════

def save_final_model_lr(models, metrics):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    with open(MODEL_PATH_LR, "wb") as f:
        pickle.dump(models, f)
    print(f"\n  Final LR model saved to: {MODEL_PATH_LR}")

    with open(METRICS_PATH_LR, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to:        {METRICS_PATH_LR}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def plot_evaluation_lr(oof_probs, y, metrics, opt_threshold):
    os.makedirs(PLOT_DIR, exist_ok=True)

    TEAL   = "#1A6B72"
    ORANGE = "#C05621"

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Final Meta Model (Logistic Regression) — Evaluation Dashboard",
                 fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # ROC
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y, oof_probs)
    ax1.plot(fpr, tpr, color=TEAL, lw=2,
             label=f"OOF ROC (AUC = {metrics['oof_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (0.5)")
    ax1.scatter(1 - metrics["specificity"], metrics["sensitivity"],
                color=ORANGE, s=100, zorder=5,
                label=f"Optimal threshold ({metrics['optimal_threshold']:.3f})")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # PR curve
    ax2 = fig.add_subplot(gs[0, 1])
    precision, recall, _ = precision_recall_curve(y, oof_probs)
    ax2.plot(recall, precision, color=ORANGE, lw=2,
             label=f"OOF PR (AP = {metrics['oof_ap']:.4f})")
    ax2.axhline(y.mean(), color="grey", linestyle="--", lw=1,
                label=f"Baseline ({y.mean():.2f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Calibration
    ax3 = fig.add_subplot(gs[1, 0])
    prob_true, prob_pred = calibration_curve(y, oof_probs, n_bins=10)
    ax3.plot(prob_pred, prob_true, color=TEAL, lw=2, marker="o",
             label=f"Model (Brier={metrics['oof_brier']:.4f})")
    ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect")
    ax3.set_xlabel("Mean Predicted Probability")
    ax3.set_ylabel("Fraction of Positives")
    ax3.set_title("Calibration Plot", fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Confusion matrix
    ax4 = fig.add_subplot(gs[1, 1])
    cm = np.array([[metrics["tn"], metrics["fp"]],
                   [metrics["fn"], metrics["tp"]]])
    cm_labels = np.array([
        [f"TN\n{metrics['tn']}\n(Correct Normal)",  f"FP\n{metrics['fp']}\n(False Alarm)"],
        [f"FN\n{metrics['fn']}\n(Missed Acidosis)", f"TP\n{metrics['tp']}\n(Caught Acidosis)"],
    ])
    ax4.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax4.set_xticks([0, 1])
    ax4.set_yticks([0, 1])
    ax4.set_xticklabels(["Predicted\nNormal", "Predicted\nAcidosis"])
    ax4.set_yticklabels(["Actual\nNormal", "Actual\nAcidosis"])
    for i in range(2):
        for j in range(2):
            ax4.text(j, i, cm_labels[i, j], ha="center", va="center",
                     fontsize=10,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax4.set_title(f"Confusion Matrix (threshold={metrics['optimal_threshold']:.3f})",
                  fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "evaluation_dashboard_lr.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Evaluation dashboard saved to: {path}")


def plot_lr_coefficients(models, input_cols):
    """
    Show the logistic regression coefficients for each branch score.
    This replaces the LightGBM feature importance plot — coefficients
    directly show how much each branch pushes the prediction up or down.
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    # Average coefficients across folds
    coefs = np.array([pipe.named_steps["lr"].coef_[0] for pipe in models])
    mean_coef = coefs.mean(axis=0)
    std_coef  = coefs.std(axis=0)

    # Map input_cols back to branch labels
    base_cols = [c.replace("_cal", "") for c in input_cols]
    labels    = [BRANCH_LABELS.get(c, c) for c in base_cols]
    colors    = [BRANCH_COLORS.get(c, "#888888") for c in base_cols]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, mean_coef, yerr=std_coef,
                  color=colors, alpha=0.85, capsize=5, width=0.5)
    for bar, val in zip(bars, mean_coef):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + (0.02 if val >= 0 else -0.06),
                f"{val:+.3f}", ha="center", fontweight="bold", fontsize=11)

    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("Logistic Regression Coefficient\n(positive = increases acidosis risk)")
    ax.set_title("Meta Model (LR) — Branch Coefficients\n"
                 "How much each branch score drives the final prediction",
                 fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "meta_importance_lr.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  LR coefficients plot saved to: {path}")

    # Print coefficients
    print("\n  Logistic Regression coefficients (mean across folds):")
    for label, coef, std in zip(labels, mean_coef, std_coef):
        print(f"  {label:<35} {coef:+.4f} ± {std:.4f}")


def plot_risk_stratification_lr(oof_probs, y):
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = pd.DataFrame({"prob": oof_probs, "acidosis": y.values})
    df["risk_tier"] = pd.cut(
        df["prob"],
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=["Very Low\n(0-20%)", "Low\n(20-40%)",
                "Medium\n(40-60%)", "High\n(60-80%)", "Very High\n(80-100%)"],
    )

    tier_stats = df.groupby("risk_tier", observed=True).agg(
        n=("acidosis", "count"),
        prevalence=("acidosis", "mean"),
    ).reset_index()

    colors = ["#276749", "#1A6B72", "#E8A838", "#C05621", "#7B2D2D"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Risk Stratification — Logistic Regression Meta Model",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    bars = ax.bar(tier_stats["risk_tier"],
                  tier_stats["prevalence"] * 100, color=colors, alpha=0.85)
    for bar, row in zip(bars, tier_stats.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{row.prevalence*100:.1f}%\n(n={row.n})",
                ha="center", fontsize=9, fontweight="bold")
    ax.axhline(y.mean() * 100, color="grey", linestyle="--", lw=1,
               label=f"Overall prevalence ({y.mean():.0%})")
    ax.set_ylabel("Acidosis Prevalence (%)")
    ax.set_title("Acidosis Rate per Risk Tier")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.bar(tier_stats["risk_tier"], tier_stats["n"],
           color=colors, alpha=0.85)
    for i, row in enumerate(tier_stats.itertuples()):
        ax.text(i, row.n + 1, str(row.n),
                ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Patients")
    ax.set_title("Patient Count per Risk Tier")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "risk_stratification_lr.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Risk stratification saved to: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_final_model_lr(meta_features: pd.DataFrame):
    """
    Full LR meta model pipeline — drop-in replacement for run_final_model()
    in model.py.
    """
    if APPLY_CALIBRATION:
        meta_features = calibrate_scores(meta_features)

    oof_probs, fold_aucs, models, metrics, y, opt_threshold = \
        train_meta_model_lr(meta_features)

    save_final_model_lr(models, metrics)

    input_cols = (
        [f"{c}_cal" for c in SCORE_COLS]
        if APPLY_CALIBRATION and f"{SCORE_COLS[0]}_cal" in meta_features.columns
        else SCORE_COLS
    )

    print("\nGenerating evaluation plots...")
    plot_evaluation_lr(oof_probs, y, metrics, opt_threshold)
    plot_lr_coefficients(models, input_cols)
    plot_risk_stratification_lr(oof_probs, y)

    print("\n" + "=" * 65)
    print("LR META MODEL — COMPLETE")
    print("=" * 65)
    print(f"  AUC:          {metrics['oof_auc']:.4f}")
    print(f"  Sensitivity:  {metrics['sensitivity']:.4f}")
    print(f"  Specificity:  {metrics['specificity']:.4f}")
    print(f"  PPV:          {metrics['ppv']:.4f}")
    print(f"  NPV:          {metrics['npv']:.4f}")
    print(f"  F1:           {metrics['f1']:.4f}")
    print(f"\n  Outputs saved with _lr suffix in outputs/")

    return models, metrics, oof_probs


# ══════════════════════════════════════════════════════════════════════════════
# RUN STANDALONE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from feature_engineering import build_feature_matrix
    from branches import run_branches

    print("Step 1: Building feature matrix...")
    _, _, feature_matrix = build_feature_matrix()

    print("\nStep 2: Training branch models...")
    meta_features = run_branches(feature_matrix)

    print("\nStep 3: Training LR meta model...")
    run_final_model_lr(meta_features)