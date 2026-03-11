"""
config.py
═════════
Single source of truth for all paths, feature definitions,
aggregation settings, and model hyperparameters.

Any change to the pipeline should start here — never hardcode
values in other files.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR     = os.path.join(ROOT, "data")
FEATURES_DIR = os.path.join(ROOT, "features")
OUTPUT_DIR   = os.path.join(ROOT, "outputs")
MODEL_DIR    = os.path.join(OUTPUT_DIR, "models")
PLOT_DIR     = os.path.join(OUTPUT_DIR, "plots")
RESULT_DIR   = os.path.join(OUTPUT_DIR, "results")

# Raw data files
ACCEL_PATH   = os.path.join(DATA_DIR, "CTG_Accel_Features.csv")
DECEL_PATH   = os.path.join(DATA_DIR, "CTG_Decel_Features.csv")
SUMMARY_PATH = os.path.join(DATA_DIR, "CTG_Summary_Features.csv")
META_PATH    = os.path.join(DATA_DIR, "meta_data.csv")

# ── Target ─────────────────────────────────────────────────────────────────────
TARGET_COL       = "acidosis"
PH_COL           = "pH"
ACIDOSIS_THRESHOLD = 7.20          # pH < this → acidosis = 1

# Outcome columns present in all 3 FHR datasets (must be dropped before merging)
OUTCOME_COLS = ["pH", "BDecf", "pCO2", "BE", "Apgar1", "Apgar5"]

# ── Window types ───────────────────────────────────────────────────────────────
ACCEL_WINDOWS   = ["5min_acceleration",  "10min_acceleration"]   # merged
ACCEL_GLOBAL    = "global_acceleration"

DECEL_WINDOWS   = ["5min_deceleration",  "10min_deceleration"]   # merged
DECEL_GLOBAL    = "global_deceleration"

SUMMARY_WINDOWS = ["5min_summary",       "10min_summary"]        # merged
SUMMARY_GLOBAL  = "global_summary"

# ── Feature definitions per branch ────────────────────────────────────────────

# Branch 1 — Summary / FHR Variability
SUMMARY_FEATURES = [
    "hist_fhr_variance",
    "stv_mean",
    "stv_abnormal",
    "ltv_mean",
    "ltv_abnormal",
    "hist_fhr_width",
    "hist_fhr_mean",
    "hist_fhr_median",
    "hist_fhr_min",
    "hist_fhr_max",
    "hist_n_bin_zeros",
    "hist_n_bin_peaks",
    "hist_fhr_skew",
    "hist_fhr_kurtosis",
]

# Branch 2 — Deceleration Morphology
DECEL_FEATURES = [
    "depth",
    "mean_depth",
    "auc",
    "decel_std",
    "decel_variability",
    "onset_slope",
    "recovery_slope",
    "baseline",
    "min_fhr",
    "decel_skew",
    "decel_kurtosis",
]

# Branch 3 — Acceleration Reactivity
ACCEL_FEATURES = [
    "height",
    "mean_height",
    "auc",
    "accel_std",
    "accel_variability",
    "onset_slope",
    "recovery_slope",
    "baseline",
    "max_fhr",
    "duration_second",
    "accel_skew",
    "accel_kurtosis",
]

# Branch 4 — Clinical / Meta
CLINICAL_FEATURES = [
    "II.stage",
    "I.stage",
    "Parity",
    "Gravidity",
    "Deliv. type",
    "Presentation",
    "NoProgress",
    "Induced",
    "Gest. weeks",
    "Weight(g)",
    "Sex",
    "Age",
    "Diabetes",
    "Hypertension",
    "Preeclampsia",
    "Liq. praecox",
    "Pyrexia",
    "Meconium",
    "CK/KP",
]

# Time columns (used for temporal trend slope computation)
ACCEL_TIME_COL   = "start_time_minute"
DECEL_TIME_COL   = "start_time_min"
SUMMARY_TIME_COL = "start_time_min"

# Features to compute temporal trend slope for (per patient, slope of feature vs time)
ACCEL_TREND_FEATURES   = ["baseline", "height", "auc"]
DECEL_TREND_FEATURES   = ["depth", "mean_depth", "auc", "baseline"]
SUMMARY_TREND_FEATURES = ["hist_fhr_variance", "ltv_mean", "hist_fhr_mean"]

# ── Aggregation functions ──────────────────────────────────────────────────────
# Applied to all windowed (5min + 10min merged) features per patient
AGG_FUNCS = ["mean", "std", "max", "min", "median"]

# Applied separately to global window features (already 1 row per patient)
# No aggregation needed — values used directly

# ── Model hyperparameters ──────────────────────────────────────────────────────
LGBM_PARAMS = {
    "objective":         "binary",
    "metric":            "auc",
    "boosting_type":     "gbdt",
    "n_estimators":      1000,         # increased — more rounds at lower lr
    "learning_rate":     0.01,         # reduced — slower learning, more iterations
    "num_leaves":        15,           # reduced — shallower trees, less overfit
    "max_depth":         5,            # explicit cap to prevent deep trees
    "min_child_samples": 20,           # keep — prevents tiny leaf splits
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.3,          # increased L1 regularisation
    "reg_lambda":        0.3,          # increased L2 regularisation
    "n_jobs":            -1,
    "random_state":      42,
    "verbose":           -1,
    # scale_pos_weight computed at runtime: n_negative / n_positive
}

# Cross-validation
CV_FOLDS      = 5
CV_STRATIFIED = True
RANDOM_STATE  = 42

# Early stopping — increased patience to allow proper training
EARLY_STOPPING_ROUNDS = 100
EVAL_METRIC           = "auc"

# Feature selection — top N features to keep per branch after importance ranking
# Reduces feature:patient ratio from ~1:4 to ~1:17
TOP_N_FEATURES = {
    "summary":  25,    # 88 -> 25
    "decel":    30,    # 115 -> 30
    "accel":    30,    # 124 -> 30
    "clinical": 19,    # 19 -> 19 (keep all)
}

# Calibration — apply isotonic regression to branch OOF scores
APPLY_CALIBRATION = True

# ── Imputation ─────────────────────────────────────────────────────────────────
# Strategy per feature group
IMPUTE_STRATEGY_DEFAULT  = "median"   # for most continuous features
IMPUTE_STRATEGY_CLINICAL = "median"   # for clinical continuous features
IMPUTE_CONSTANT          = 0          # for binary/flag features

# Quartile features with >10% missing — add missingness indicator flag
HIGH_MISSING_ACCEL_FEATURES = [
    "q1_first_minute", "q2_first_minute", "q3_first_minute",
    "q1_last_minute",  "q2_last_minute",  "q3_last_minute",
    "q1_first_norm",   "q2_first_norm",   "q3_first_norm",
    "q1_last_norm",    "q2_last_norm",    "q3_last_norm",
]

# ── Output filenames ───────────────────────────────────────────────────────────
FEATURE_MATRIX_PATH = os.path.join(RESULT_DIR, "feature_matrix.csv")
MODEL_SAVE_PATH     = os.path.join(MODEL_DIR,  "lgbm_acidosis.pkl")
METRICS_PATH        = os.path.join(RESULT_DIR, "metrics.json")
SHAP_VALUES_PATH    = os.path.join(RESULT_DIR, "shap_values.csv")