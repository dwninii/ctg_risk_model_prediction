"""
branches.py
═══════════
Trains one LightGBM model per branch on the feature matrix
produced by feature_engineering.py.

Each branch model:
  - Receives only its own prefix columns (sum__, dec__, acc__, clin__)
  - Is trained with stratified k-fold cross-validation
  - Outputs an out-of-fold risk score (probability) per patient
  - Is saved to outputs/models/

The 4 risk scores per patient are stacked into a meta-feature matrix
which is passed to model.py for the final LightGBM.

Branch layout:
  Branch 1 — sum__   → FHR Variability / Summary
  Branch 2 — dec__   → Deceleration Morphology
  Branch 3 — acc__   → Acceleration Reactivity
  Branch 4 — clin__  → Clinical / Meta
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from config import (
    LGBM_PARAMS, CV_FOLDS, RANDOM_STATE,
    EARLY_STOPPING_ROUNDS, TARGET_COL,
    MODEL_DIR, PLOT_DIR, RESULT_DIR,
    TOP_N_FEATURES,
)

# ── Branch definitions ─────────────────────────────────────────────────────────
BRANCHES = {
    "summary":  "sum__",
    "decel":    "dec__",
    "accel":    "acc__",
    "clinical": "clin__",
}

BRANCH_LABELS = {
    "summary":  "Branch 1 — Summary / FHR Variability",
    "decel":    "Branch 2 — Deceleration Morphology",
    "accel":    "Branch 3 — Acceleration Reactivity",
    "clinical": "Branch 4 — Clinical Context",
}

BRANCH_COLORS = {
    "summary":  "#1A6B72",
    "decel":    "#C05621",
    "accel":    "#276749",
    "clinical": "#6B46C1",
}


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_branch_features(feature_matrix, prefix):
    """Return only the columns belonging to a given branch prefix."""
    return [c for c in feature_matrix.columns if c.startswith(prefix)]


def select_top_features(X, y, branch_name, n_top):
    """
    Run a quick single-pass LightGBM to get feature importances,
    then return only the top n_top features by importance.

    This is a feature selection pre-pass — not the final model.
    The selected feature names are saved for reproducibility.
    """
    n_pos = y.sum()
    n_neg = len(y) - n_pos

    params = {**LGBM_PARAMS,
              "scale_pos_weight": n_neg / n_pos,
              "n_estimators": 200,   # lighter pass for selection only
              "learning_rate": 0.05}

    model = lgb.LGBMClassifier(**params)
    model.fit(X, y, callbacks=[lgb.log_evaluation(period=-1)])

    imp = pd.DataFrame({
        "feature":    X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    # Always keep at least n_top features that have importance > 0
    nonzero = imp[imp["importance"] > 0]
    n_keep  = min(n_top, len(nonzero)) if len(nonzero) > 0 else n_top
    top_features = imp.head(n_keep)["feature"].tolist()

    print(f"  Feature selection: {X.shape[1]} → {len(top_features)} features "
          f"(top {n_top}, non-zero importance: {len(nonzero)})")

    # Save selected features list
    os.makedirs(RESULT_DIR, exist_ok=True)
    sel_path = os.path.join(RESULT_DIR, f"selected_features_{branch_name}.json")
    import json as _json
    with open(sel_path, "w") as f:
        _json.dump(top_features, f, indent=2)

    return top_features


def train_branch(
    X: pd.DataFrame,
    y: pd.Series,
    branch_name: str,
    n_folds: int = CV_FOLDS,
) -> tuple:
    """
    Train a LightGBM model for one branch using stratified k-fold CV.

    For each fold:
      - Train on the training split
      - Generate out-of-fold (OOF) predictions on the validation split

    Returns:
      oof_scores   : np.array of shape (n_patients,) — OOF risk scores
      fold_aucs    : list of per-fold AUC scores
      models       : list of trained LightGBM models (one per fold)
      fold_features: feature importance dataframe averaged across folds
    """
    print(f"\n  Training {BRANCH_LABELS[branch_name]}...")
    print(f"  Features: {X.shape[1]} | Patients: {X.shape[0]}")

    # Compute class weight
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale_pos_weight = n_neg / n_pos

    # Build params for this branch
    params = {**LGBM_PARAMS, "scale_pos_weight": scale_pos_weight}

    skf       = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    oof_scores = np.zeros(len(y))
    fold_aucs  = []
    models     = []
    importances = []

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

        val_preds = model.predict_proba(X_val)[:, 1]
        oof_scores[val_idx] = val_preds

        fold_auc = roc_auc_score(y_val, val_preds)
        fold_aucs.append(fold_auc)
        models.append(model)

        # Feature importance for this fold
        imp = pd.DataFrame({
            "feature":    X.columns,
            "importance": model.feature_importances_,
            "fold":       fold,
        })
        importances.append(imp)

        print(f"    Fold {fold}/{n_folds} — AUC: {fold_auc:.4f} | "
              f"Best iteration: {model.best_iteration_}")

    # Overall OOF metrics
    oof_auc = roc_auc_score(y, oof_scores)
    oof_ap  = average_precision_score(y, oof_scores)
    print(f"  OOF AUC:  {oof_auc:.4f}")
    print(f"  OOF AP:   {oof_ap:.4f}  (Average Precision — accounts for imbalance)")

    # Average feature importance across folds
    feat_imp = (
        pd.concat(importances)
        .groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    return oof_scores, fold_aucs, models, feat_imp, oof_auc, oof_ap


def save_branch_model(models, branch_name):
    """Save all fold models for a branch to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"branch_{branch_name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(models, f)
    print(f"  Saved to: {path}")


def plot_feature_importance(feat_imp, branch_name, top_n=20):
    """
    Plot top N feature importances for a branch.
    Colour coded by feature type:
      - Dark branch colour  : global window features  (__global__)
      - Mid tone            : temporal slope features (__slope__)
      - Light tone          : windowed aggregation features (5min/10min)
    """
    os.makedirs(PLOT_DIR, exist_ok=True)
    top = feat_imp.head(top_n).copy()

    base_color = BRANCH_COLORS.get(branch_name, "#718096")

    # Colour by feature type
    TYPE_COLORS = {
        "global": base_color,       # darkest — global window
        "slope":  "#E07040",        # orange  — temporal trend
        "windowed": "#A8D5D8",      # light   — windowed aggregation
    }

    def get_color(feat):
        if "__global__" in feat:  return TYPE_COLORS["global"]
        if "__slope__"  in feat:  return TYPE_COLORS["slope"]
        return TYPE_COLORS["windowed"]

    colors = [get_color(f) for f in top["feature"][::-1]]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(top["feature"][::-1], top["importance"][::-1],
                   color=colors, alpha=0.9)

    ax.set_xlabel("Mean Feature Importance (across folds)")
    ax.set_title(f"Top {top_n} Features — {BRANCH_LABELS[branch_name]}",
                 fontweight="bold", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=TYPE_COLORS["global"],   label="Global window feature"),
        Patch(facecolor=TYPE_COLORS["slope"],    label="Temporal trend slope"),
        Patch(facecolor=TYPE_COLORS["windowed"], label="Windowed aggregation (5min/10min)"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="lower right")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, f"importance_{branch_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Plot saved to: {path}")


def plot_branch_comparison(branch_metrics):
    """Bar chart comparing OOF AUC across all 4 branches."""
    os.makedirs(PLOT_DIR, exist_ok=True)

    names  = list(branch_metrics.keys())
    aucs   = [branch_metrics[n]["oof_auc"] for n in names]
    colors = [BRANCH_COLORS[n] for n in names]
    labels = [BRANCH_LABELS[n].split(" — ")[1] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, aucs, color=colors, alpha=0.85, width=0.5)
    for bar, auc in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{auc:.4f}", ha="center", fontweight="bold", fontsize=11)
    ax.set_ylabel("OOF AUC")
    ax.set_title("Branch Model Performance Comparison", fontweight="bold", fontsize=13)
    ax.set_ylim(0.5, 1.0)
    ax.axhline(0.5, color="red", linestyle="--", lw=1, alpha=0.5, label="Random (0.5)")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "branch_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Branch comparison plot saved to: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_branches(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Train all 4 branch models and return the meta-feature matrix.

    Args:
        feature_matrix : full patient-level feature matrix from feature_engineering.py

    Returns:
        meta_features  : DataFrame of shape (552, 4) — one risk score per branch
                         columns: score_summary, score_decel, score_accel, score_clinical
    """
    y = feature_matrix[TARGET_COL]

    meta_scores    = {}
    branch_metrics = {}
    all_feat_imps  = {}

    print("=" * 65)
    print("BRANCH MODEL TRAINING")
    print("=" * 65)

    for branch_name, prefix in BRANCHES.items():

        # ── Select branch features ─────────────────────────────────────────
        branch_cols = get_branch_features(feature_matrix, prefix)
        X_branch    = feature_matrix[branch_cols]

        if X_branch.shape[1] == 0:
            print(f"\nWARNING: No features found for branch '{branch_name}' "
                  f"with prefix '{prefix}'. Skipping.")
            continue

        # ── Feature selection — keep only top N by importance ──────────────
        n_top = TOP_N_FEATURES.get(branch_name, X_branch.shape[1])
        if X_branch.shape[1] > n_top:
            print(f"\n  Running feature selection for {branch_name}...")
            top_cols = select_top_features(X_branch, y, branch_name, n_top)
            X_branch = X_branch[top_cols]
        else:
            print(f"\n  Skipping feature selection for {branch_name} "
                  f"(only {X_branch.shape[1]} features)")

        # ── Train ──────────────────────────────────────────────────────────
        oof_scores, fold_aucs, models, feat_imp, oof_auc, oof_ap = train_branch(
            X=X_branch,
            y=y,
            branch_name=branch_name,
        )

        # ── Store results ──────────────────────────────────────────────────
        meta_scores[f"score_{branch_name}"] = oof_scores
        branch_metrics[branch_name] = {
            "oof_auc":   oof_auc,
            "oof_ap":    oof_ap,
            "fold_aucs": fold_aucs,
            "n_features": X_branch.shape[1],
        }
        all_feat_imps[branch_name] = feat_imp

        # ── Save model ─────────────────────────────────────────────────────
        save_branch_model(models, branch_name)

        # ── Plot feature importance ────────────────────────────────────────
        plot_feature_importance(feat_imp, branch_name)

    # ── Save metrics ───────────────────────────────────────────────────────
    os.makedirs(RESULT_DIR, exist_ok=True)
    metrics_path = os.path.join(RESULT_DIR, "branch_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(branch_metrics, f, indent=2)
    print(f"\nBranch metrics saved to: {metrics_path}")

    # ── Branch comparison plot ─────────────────────────────────────────────
    plot_branch_comparison(branch_metrics)

    # ── Print summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("BRANCH SUMMARY")
    print("=" * 65)
    for branch_name, metrics in branch_metrics.items():
        print(f"  {BRANCH_LABELS[branch_name]}")
        print(f"    Features : {metrics['n_features']}")
        print(f"    OOF AUC  : {metrics['oof_auc']:.4f}")
        print(f"    OOF AP   : {metrics['oof_ap']:.4f}")
        print(f"    Fold AUCs: {[round(a, 4) for a in metrics['fold_aucs']]}")

    # ── Build meta-feature matrix ──────────────────────────────────────────
    meta_features = pd.DataFrame(meta_scores, index=feature_matrix.index)
    meta_features[TARGET_COL] = y.values

    print(f"\nMeta-feature matrix shape: {meta_features.shape}")
    print(f"Columns: {list(meta_features.columns)}")
    print("\nBranch risk score correlations with acidosis:")
    for col in meta_scores.keys():
        corr = meta_features[col].corr(meta_features[TARGET_COL])
        print(f"  {col}: r = {corr:.4f}")

    return meta_features


# ══════════════════════════════════════════════════════════════════════════════
# RUN STANDALONE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from feature_engineering import build_feature_matrix

    print("Loading feature matrix...")
    _, _, feature_matrix = build_feature_matrix()

    meta_features = run_branches(feature_matrix)
    print("\nDone. Meta-feature matrix ready for model.py") 