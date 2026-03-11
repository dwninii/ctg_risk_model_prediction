"""
model.py
════════
Trains the final meta LightGBM on the 4 branch risk scores
produced by branches.py.

The meta model learns the optimal combination of:
  score_summary   — FHR variability risk
  score_decel     — deceleration morphology risk
  score_accel     — acceleration reactivity risk
  score_clinical  — clinical context risk

Output:
  - Final model saved to outputs/models/final_model.pkl
  - Full evaluation metrics saved to outputs/results/metrics.json
  - ROC curve, Precision-Recall curve, calibration plot, confusion matrix
  - Feature importance of the 4 branch scores in the meta model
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
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, classification_report,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
import lightgbm as lgb

from sklearn.isotonic import IsotonicRegression

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from config import (
    LGBM_PARAMS, CV_FOLDS, RANDOM_STATE,
    EARLY_STOPPING_ROUNDS, TARGET_COL,
    MODEL_DIR, PLOT_DIR, RESULT_DIR, METRICS_PATH,
    APPLY_CALIBRATION,
)

# ── Meta model params — lighter than branch models (only 4 features) ───────────
META_LGBM_PARAMS = {
    "objective":         "binary",
    "metric":            "auc",
    "boosting_type":     "gbdt",
    "n_estimators":      300,
    "learning_rate":     0.01,
    "num_leaves":        8,           # very shallow — only 4 input features
    "max_depth":         3,
    "min_child_samples": 10,
    "subsample":         0.8,
    "colsample_bytree":  1.0,         # use all 4 features every split
    "reg_alpha":         0.5,
    "reg_lambda":        0.5,
    "n_jobs":            -1,
    "random_state":      RANDOM_STATE,
    "verbose":           -1,
}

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

# ══════════════════════════════════════════════════════════════════════════════
# CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

def calibrate_scores(meta_features: pd.DataFrame) -> pd.DataFrame:
    """
    Apply isotonic regression calibration to each branch OOF score.

    Isotonic regression fits a monotone non-decreasing function that maps
    the raw compressed scores (0.15-0.45) to the full 0-1 probability range.

    Uses leave-one-out cross-fitting to avoid data leakage:
      - For each fold, fit calibrator on training fold scores
      - Apply to validation fold scores
    This ensures calibrated scores are still leak-free OOF estimates.

    Returns a copy of meta_features with calibrated score columns added
    as score_{branch}_cal alongside the original raw scores.
    """
    print("\nCalibrating branch scores with isotonic regression...")
    y = meta_features[TARGET_COL]
    cal_features = meta_features.copy()

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for col in SCORE_COLS:
        cal_col = f"{col}_cal"
        cal_scores = np.zeros(len(y))

        for train_idx, val_idx in skf.split(meta_features[SCORE_COLS], y):
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(
                meta_features[col].iloc[train_idx].values,
                y.iloc[train_idx].values,
            )
            cal_scores[val_idx] = iso.predict(
                meta_features[col].iloc[val_idx].values
            )

        cal_features[cal_col] = cal_scores

        # Report improvement
        raw_auc = roc_auc_score(y, meta_features[col])
        cal_auc = roc_auc_score(y, cal_scores)
        raw_range = f"{meta_features[col].min():.3f}-{meta_features[col].max():.3f}"
        cal_range = f"{cal_scores.min():.3f}-{cal_scores.max():.3f}"
        print(f"  {col}:")
        print(f"    Raw  — AUC: {raw_auc:.4f} | range: {raw_range}")
        print(f"    Cal  — AUC: {cal_auc:.4f} | range: {cal_range}")

    return cal_features


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_meta_model(meta_features: pd.DataFrame) -> tuple:
    """
    Train the final meta LightGBM on the 4 branch risk scores.

    Uses nested stratified k-fold CV:
      - Outer loop: 5 folds for OOF evaluation
      - Early stopping on each fold's validation set

    Returns:
      oof_probs  : np.array (552,) — final OOF probabilities
      fold_aucs  : list of per-fold AUCs
      models     : list of 5 trained meta models
      metrics    : dict of evaluation metrics
    """
    # Use calibrated scores if available, otherwise raw
    input_cols = [f"{c}_cal" for c in SCORE_COLS] if APPLY_CALIBRATION and                  f"{SCORE_COLS[0]}_cal" in meta_features.columns else SCORE_COLS
    X = meta_features[input_cols]
    y = meta_features[TARGET_COL]

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale_pos_weight = n_neg / n_pos

    params = {**META_LGBM_PARAMS, "scale_pos_weight": scale_pos_weight}

    skf       = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y))
    fold_aucs = []
    models    = []

    print("=" * 65)
    print("FINAL META MODEL TRAINING")
    print("=" * 65)
    print(f"Input features: {input_cols}")
    print(f"Calibration: {'ON — using isotonic-calibrated scores' if APPLY_CALIBRATION else 'OFF — using raw scores'}")
    print(f"Patients: {len(y)} | Acidosis: {n_pos} ({n_pos/len(y):.1%}) | Normal: {n_neg}")
    print(f"scale_pos_weight: {scale_pos_weight:.2f}\n")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=-1),
            ],
        )

        val_probs = model.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = val_probs

        fold_auc = roc_auc_score(y_val, val_probs)
        fold_aucs.append(fold_auc)
        models.append(model)

        print(f"  Fold {fold}/{CV_FOLDS} — AUC: {fold_auc:.4f} | "
              f"Best iteration: {model.best_iteration_}")

    # ── OOF metrics ────────────────────────────────────────────────────────────
    oof_auc    = roc_auc_score(y, oof_probs)
    oof_ap     = average_precision_score(y, oof_probs)
    oof_brier  = brier_score_loss(y, oof_probs)

    # Optimal threshold via Youden's J (maximises sensitivity + specificity)
    fpr, tpr, thresholds = roc_curve(y, oof_probs)
    youden_idx  = np.argmax(tpr - fpr)
    opt_threshold = thresholds[youden_idx]
    oof_preds   = (oof_probs >= opt_threshold).astype(int)

    cm = confusion_matrix(y, oof_preds)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1          = 2 * ppv * sensitivity / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0

    metrics = {
        "oof_auc":        round(oof_auc, 4),
        "oof_ap":         round(oof_ap, 4),
        "oof_brier":      round(oof_brier, 4),
        "fold_aucs":      [round(a, 4) for a in fold_aucs],
        "fold_auc_std":   round(np.std(fold_aucs), 4),
        "optimal_threshold": round(float(opt_threshold), 4),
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
    }

    print(f"\n{'='*65}")
    print("FINAL META MODEL — OOF RESULTS")
    print(f"{'='*65}")
    print(f"  AUC:              {oof_auc:.4f}  (fold std: {np.std(fold_aucs):.4f})")
    print(f"  Average Precision:{oof_ap:.4f}")
    print(f"  Brier Score:      {oof_brier:.4f}  (lower = better calibrated, 0 = perfect)")
    print(f"  Optimal threshold:{opt_threshold:.4f}  (Youden's J)")
    print(f"  Sensitivity:      {sensitivity:.4f}  ({tp}/{tp+fn} acidosis cases caught)")
    print(f"  Specificity:      {specificity:.4f}  ({tn}/{tn+fp} normal cases correctly cleared)")
    print(f"  PPV:              {ppv:.4f}  (of flagged cases, this % are truly acidotic)")
    print(f"  NPV:              {npv:.4f}  (of cleared cases, this % are truly normal)")
    print(f"  F1:               {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Acidosis")
    print(f"  Actual Normal       {tn:>4}                {fp:>4}")
    print(f"  Actual Acidosis     {fn:>4}                {tp:>4}")

    return oof_probs, fold_aucs, models, metrics, y, opt_threshold


# ══════════════════════════════════════════════════════════════════════════════
# SAVING
# ══════════════════════════════════════════════════════════════════════════════

def save_final_model(models, metrics):
    """Save all fold models and metrics to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "final_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(models, f)
    print(f"\n  Final model saved to: {model_path}")

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to:     {METRICS_PATH}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def plot_evaluation(oof_probs, y, metrics, opt_threshold, meta_features):
    """
    4-panel evaluation figure:
      1. ROC curve
      2. Precision-Recall curve
      3. Calibration plot
      4. Confusion matrix heatmap
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Final Meta Model — Evaluation Dashboard",
                 fontsize=15, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    TEAL   = "#1A6B72"
    ORANGE = "#C05621"

    # ── 1. ROC Curve ───────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, thresholds = roc_curve(y, oof_probs)
    ax1.plot(fpr, tpr, color=TEAL, lw=2,
             label=f"OOF ROC (AUC = {metrics['oof_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (0.5)")

    # Mark optimal threshold point
    opt_fpr = 1 - metrics["specificity"]
    opt_tpr = metrics["sensitivity"]
    ax1.scatter(opt_fpr, opt_tpr, color=ORANGE, s=100, zorder=5,
                label=f"Optimal threshold ({metrics['optimal_threshold']:.3f})")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title("ROC Curve", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ── 2. Precision-Recall Curve ──────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    precision, recall, _ = precision_recall_curve(y, oof_probs)
    baseline = y.mean()
    ax2.plot(recall, precision, color=ORANGE, lw=2,
             label=f"OOF PR (AP = {metrics['oof_ap']:.4f})")
    ax2.axhline(baseline, color="grey", linestyle="--", lw=1,
                label=f"Baseline ({baseline:.2f})")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("Precision-Recall Curve", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ── 3. Calibration Plot ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    prob_true, prob_pred = calibration_curve(y, oof_probs, n_bins=10)
    ax3.plot(prob_pred, prob_true, color=TEAL, lw=2, marker="o",
             label=f"Model (Brier={metrics['oof_brier']:.4f})")
    ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect calibration")
    ax3.set_xlabel("Mean Predicted Probability")
    ax3.set_ylabel("Fraction of Positives")
    ax3.set_title("Calibration Plot", fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # ── 4. Confusion Matrix ────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    cm = np.array([[metrics["tn"], metrics["fp"]],
                   [metrics["fn"], metrics["tp"]]])
    cm_labels = np.array([
        [f"TN\n{metrics['tn']}\n(Correct Normal)",   f"FP\n{metrics['fp']}\n(False Alarm)"],
        [f"FN\n{metrics['fn']}\n(Missed Acidosis)",  f"TP\n{metrics['tp']}\n(Caught Acidosis)"],
    ])
    im = ax4.imshow(cm, interpolation="nearest",
                    cmap=plt.cm.Blues)  # noqa
    ax4.set_xticks([0, 1])
    ax4.set_yticks([0, 1])
    ax4.set_xticklabels(["Predicted\nNormal", "Predicted\nAcidosis"])
    ax4.set_yticklabels(["Actual\nNormal", "Actual\nAcidosis"])
    for i in range(2):
        for j in range(2):
            ax4.text(j, i, cm_labels[i, j], ha="center", va="center",
                     fontsize=10, color="white" if cm[i, j] > cm.max()/2 else "black")
    ax4.set_title(f"Confusion Matrix\n(threshold={metrics['optimal_threshold']:.3f})",
                  fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "evaluation_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Evaluation dashboard saved to: {path}")


def plot_score_distributions(meta_features):
    """
    Show the distribution of each branch risk score split by acidosis/normal.
    Helps visualise how well each branch separates the classes.
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Branch Risk Score Distributions — Acidosis vs Normal",
                 fontsize=14, fontweight="bold")

    for ax, col in zip(axes.flat, SCORE_COLS):
        normal   = meta_features[meta_features[TARGET_COL]==0][col]
        acidosis = meta_features[meta_features[TARGET_COL]==1][col]
        ax.hist(normal,   bins=25, alpha=0.65, color="#1A6B72", label="Normal",   density=True)
        ax.hist(acidosis, bins=25, alpha=0.65, color="#C05621", label="Acidosis", density=True)
        auc = roc_auc_score(meta_features[TARGET_COL], meta_features[col])
        ax.set_title(f"{BRANCH_LABELS[col]}\nAUC = {auc:.4f}", fontweight="bold", fontsize=10)
        ax.set_xlabel("Risk Score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "score_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Score distributions saved to: {path}")


def plot_meta_feature_importance(models, meta_features):
    """
    Show how much the final meta model relies on each branch score.
    This is the top-level explainability — which branch drives the prediction.
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    importances = np.array([m.feature_importances_ for m in models])
    mean_imp    = importances.mean(axis=0)
    std_imp     = importances.std(axis=0)

    colors = [BRANCH_COLORS[c] for c in SCORE_COLS]
    labels = [BRANCH_LABELS[c] for c in SCORE_COLS]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, mean_imp, yerr=std_imp,
                  color=colors, alpha=0.85, capsize=5, width=0.5)
    for bar, val in zip(bars, mean_imp):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.1f}", ha="center", fontweight="bold", fontsize=11)
    ax.set_ylabel("Mean Feature Importance (across folds)")
    ax.set_title("Meta Model — Branch Contribution to Final Prediction",
                 fontweight="bold", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "meta_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Meta importance plot saved to: {path}")


def plot_risk_stratification(oof_probs, y):
    """
    Bin patients into risk tiers (Low / Medium / High) and show
    acidosis prevalence per tier. Clinically useful for decision thresholds.
    """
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
        n_acidosis=("acidosis", "sum"),
        prevalence=("acidosis", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Risk Stratification by Predicted Probability",
                 fontsize=13, fontweight="bold")

    colors = ["#276749", "#1A6B72", "#E8A838", "#C05621", "#7B2D2D"]

    ax = axes[0]
    bars = ax.bar(tier_stats["risk_tier"], tier_stats["prevalence"] * 100,
                  color=colors, alpha=0.85)
    for bar, row in zip(bars, tier_stats.itertuples()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{row.prevalence*100:.1f}%\n(n={row.n})",
                ha="center", fontsize=9, fontweight="bold")
    ax.axhline(19.0, color="grey", linestyle="--", lw=1, label="Overall prevalence (19%)")
    ax.set_ylabel("Acidosis Prevalence (%)")
    ax.set_title("Acidosis Rate per Risk Tier")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.bar(tier_stats["risk_tier"], tier_stats["n"],
           color=colors, alpha=0.85)
    for i, row in enumerate(tier_stats.itertuples()):
        ax.text(i, row.n + 1, str(row.n), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Patients")
    ax.set_title("Patient Count per Risk Tier")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "risk_stratification.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Risk stratification plot saved to: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_final_model(meta_features: pd.DataFrame):
    """
    Full final model pipeline:
      1. Train meta LightGBM on 4 branch scores
      2. Evaluate with OOF metrics
      3. Save model and metrics
      4. Generate all evaluation plots

    Args:
        meta_features: DataFrame with columns
                       [score_summary, score_decel, score_accel, score_clinical, acidosis]
    """

    # ── Calibrate branch scores ────────────────────────────────────────────────
    if APPLY_CALIBRATION:
        meta_features = calibrate_scores(meta_features)

    # ── Train ──────────────────────────────────────────────────────────────────
    oof_probs, fold_aucs, models, metrics, y, opt_threshold = train_meta_model(meta_features)

    # ── Save ───────────────────────────────────────────────────────────────────
    save_final_model(models, metrics)

    # ── Plots ──────────────────────────────────────────────────────────────────
    print("\nGenerating evaluation plots...")
    plot_evaluation(oof_probs, y, metrics, opt_threshold, meta_features)
    plot_score_distributions(meta_features)
    plot_meta_feature_importance(models, meta_features)
    plot_risk_stratification(oof_probs, y)

    print("\n" + "="*65)
    print("PIPELINE COMPLETE")
    print("="*65)
    print(f"  Final OOF AUC:    {metrics['oof_auc']:.4f}")
    print(f"  Sensitivity:      {metrics['sensitivity']:.4f}")
    print(f"  Specificity:      {metrics['specificity']:.4f}")
    print(f"  PPV:              {metrics['ppv']:.4f}")
    print(f"  NPV:              {metrics['npv']:.4f}")
    print(f"\n  All outputs saved to: outputs/")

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

    print("\nStep 3: Training final meta model...")
    models, metrics, oof_probs = run_final_model(meta_features)