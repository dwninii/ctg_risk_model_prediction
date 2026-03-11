"""
train.py
════════
Main entry point for the CTG fetal acidosis risk prediction pipeline.

Runs the full pipeline end to end:
  Step 1 — Feature Engineering   : builds patient-level feature matrix
  Step 2 — Branch Model Training  : trains 4 LightGBM branch models
  Step 3 — Final Meta Model       : trains meta LightGBM on branch scores
  Step 4 — Explainability         : generates all explanation plots and report

Usage:
  python train.py                  # full pipeline
  python train.py --skip-features  # skip feature engineering (use saved matrix)
  python train.py --only-explain   # only run explainability on saved models
  python train.py --no-plots       # skip all plots (faster, CI/server use)

Outputs:
  outputs/models/   — saved branch and final models
  outputs/plots/    — all evaluation and explainability plots
  outputs/results/  — metrics JSON, feature matrix CSV, explanation report CSV
"""

import os
import sys
import time
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'features'))

from config import (
    ROOT, OUTPUT_DIR, MODEL_DIR, PLOT_DIR, RESULT_DIR,
    FEATURE_MATRIX_PATH,
)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def banner(title):
    width = 65
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def elapsed(start):
    secs = time.time() - start
    if secs < 60:
        return f"{secs:.1f}s"
    return f"{secs//60:.0f}m {secs%60:.0f}s"


def ensure_dirs():
    for d in [OUTPUT_DIR, MODEL_DIR, PLOT_DIR, RESULT_DIR]:
        os.makedirs(d, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="CTG Fetal Acidosis Risk Prediction — Training Pipeline"
    )
    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip feature engineering and load saved feature matrix from disk",
    )
    parser.add_argument(
        "--only-explain",
        action="store_true",
        help="Only run explainability on already-trained saved models",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable all matplotlib plots (useful for CI or headless servers)",
    )
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE STEPS
# ══════════════════════════════════════════════════════════════════════════════

def step1_feature_engineering(skip=False):
    """Build the patient-level feature matrix from raw CSVs."""
    banner("STEP 1 — FEATURE ENGINEERING")
    t = time.time()

    if skip:
        if not os.path.exists(FEATURE_MATRIX_PATH):
            print("  ERROR: --skip-features was set but no saved feature matrix found.")
            print(f"  Expected: {FEATURE_MATRIX_PATH}")
            print("  Run without --skip-features first.")
            sys.exit(1)
        import pandas as pd
        feature_matrix = pd.read_csv(FEATURE_MATRIX_PATH)
        print(f"  Loaded saved feature matrix: {feature_matrix.shape}")
        print(f"  Time: {elapsed(t)}")
        return None, None, feature_matrix

    from feature_engineering import build_feature_matrix
    features, target, feature_matrix = build_feature_matrix()

    print(f"\n  ✓ Feature engineering complete — {elapsed(t)}")
    print(f"  Matrix: {feature_matrix.shape[0]} patients × {feature_matrix.shape[1]} columns")
    return features, target, feature_matrix


def step2_branch_training(feature_matrix, no_plots=False):
    """Train 4 branch LightGBM models and produce meta-feature matrix."""
    banner("STEP 2 — BRANCH MODEL TRAINING")
    t = time.time()

    if no_plots:
        import matplotlib
        matplotlib.use("Agg")

    from branches import run_branches
    meta_features = run_branches(feature_matrix)

    print(f"\n  ✓ Branch training complete — {elapsed(t)}")
    print(f"  Meta-feature matrix: {meta_features.shape}")
    return meta_features


def step3_final_model(meta_features, no_plots=False):
    """Train final meta LightGBM and generate evaluation plots."""
    banner("STEP 3 — FINAL META MODEL")
    t = time.time()

    if no_plots:
        import matplotlib
        matplotlib.use("Agg")

    from model import run_final_model
    models, metrics, oof_probs = run_final_model(meta_features)

    print(f"\n  ✓ Final model complete — {elapsed(t)}")
    return models, metrics, oof_probs


def step4_explainability(no_plots=False):
    """Run explainability pipeline on saved models."""
    banner("STEP 4 — EXPLAINABILITY")
    t = time.time()

    if no_plots:
        import matplotlib
        matplotlib.use("Agg")

    from explainability import run_explainability
    meta_features, oof_probs, report = run_explainability()

    print(f"\n  ✓ Explainability complete — {elapsed(t)}")
    return meta_features, oof_probs, report


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def print_final_summary(metrics, total_time):
    banner("PIPELINE COMPLETE")
    print(f"""
  Dataset
  ───────────────────────────────────────────────
  Patients:          {metrics['n_patients']}
  Acidosis cases:    {metrics['n_acidosis']} ({metrics['n_acidosis']/metrics['n_patients']:.1%})
  Normal cases:      {metrics['n_normal']}

  Final Model Performance
  ───────────────────────────────────────────────
  AUC:               {metrics['oof_auc']:.4f}
  Average Precision: {metrics['oof_ap']:.4f}
  Brier Score:       {metrics['oof_brier']:.4f}

  At threshold = {metrics['optimal_threshold']:.3f} (Youden's J):
  Sensitivity:       {metrics['sensitivity']:.4f}  ({metrics['tp']}/{metrics['tp']+metrics['fn']} acidosis caught)
  Specificity:       {metrics['specificity']:.4f}  ({metrics['tn']}/{metrics['tn']+metrics['fp']} normal cleared)
  PPV:               {metrics['ppv']:.4f}
  NPV:               {metrics['npv']:.4f}
  F1:                {metrics['f1']:.4f}

  Confusion Matrix
  ───────────────────────────────────────────────
                   Predicted Normal   Predicted Acidosis
  Actual Normal        {metrics['tn']:>4}                  {metrics['fp']:>4}
  Actual Acidosis      {metrics['fn']:>4}                  {metrics['tp']:>4}

  Outputs
  ───────────────────────────────────────────────
  Models:            outputs/models/
  Plots:             outputs/plots/
  Metrics:           outputs/results/metrics.json
  Explanation:       outputs/results/risk_explanation_report.csv

  Total runtime:     {total_time}
""")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    total_start = time.time()
    args        = parse_args()
    ensure_dirs()

    print("═" * 65)
    print("  CTG FETAL ACIDOSIS RISK PREDICTION")
    print("  Multi-Branch LightGBM Pipeline")
    print("═" * 65)
    print(f"  Project root: {ROOT}")
    if args.skip_features: print("  Mode: --skip-features (loading saved matrix)")
    if args.only_explain:  print("  Mode: --only-explain (explainability only)")
    if args.no_plots:      print("  Mode: --no-plots (saving plots silently)")

    # ── Only explainability ────────────────────────────────────────────────────
    if args.only_explain:
        step4_explainability(no_plots=args.no_plots)
        print(f"\n  Total runtime: {elapsed(total_start)}")
        return

    # ── Full pipeline ──────────────────────────────────────────────────────────
    _, _, feature_matrix = step1_feature_engineering(skip=args.skip_features)
    meta_features        = step2_branch_training(feature_matrix, no_plots=args.no_plots)
    models, metrics, _   = step3_final_model(meta_features, no_plots=args.no_plots)
    step4_explainability(no_plots=args.no_plots)

    print_final_summary(metrics, elapsed(total_start))


if __name__ == "__main__":
    main()