"""
feature_engineering.py
══════════════════════
Reads the 4 raw CSVs and produces a single patient-level feature matrix.

Steps:
  1. Load all 4 datasets
  2. Create the target variable (acidosis)
  3. For each FHR dataset (accel, decel, summary):
       a. Separate windowed (5min + 10min) from global rows
       b. Aggregate windowed rows per patient (mean, std, max, min, median)
       c. Compute temporal trend slopes per patient
       d. Extract global window features directly (1 row per patient)
       e. Prefix all column names with branch label
  4. Extract clinical features from meta
  5. Merge all branches into one patient-level matrix
  6. Impute missing values
  7. Save feature matrix to outputs/results/feature_matrix.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

# ── Import config ──────────────────────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from config import (
    ACCEL_PATH, DECEL_PATH, SUMMARY_PATH, META_PATH,
    OUTCOME_COLS, TARGET_COL, PH_COL, ACIDOSIS_THRESHOLD,
    ACCEL_WINDOWS, ACCEL_GLOBAL, ACCEL_FEATURES, ACCEL_TIME_COL, ACCEL_TREND_FEATURES,
    DECEL_WINDOWS, DECEL_GLOBAL, DECEL_FEATURES, DECEL_TIME_COL, DECEL_TREND_FEATURES,
    SUMMARY_WINDOWS, SUMMARY_GLOBAL, SUMMARY_FEATURES, SUMMARY_TIME_COL, SUMMARY_TREND_FEATURES,
    CLINICAL_FEATURES, AGG_FUNCS,
    IMPUTE_STRATEGY_DEFAULT, IMPUTE_CONSTANT, HIGH_MISSING_ACCEL_FEATURES,
    FEATURE_MATRIX_PATH, RESULT_DIR,
)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    """Load all 4 raw CSVs and create the acidosis target."""
    print("Loading raw data...")
    accel   = pd.read_csv(ACCEL_PATH)
    decel   = pd.read_csv(DECEL_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    meta    = pd.read_csv(META_PATH)

    meta[TARGET_COL] = (meta[PH_COL] < ACIDOSIS_THRESHOLD).astype(int)

    n_pos = meta[TARGET_COL].sum()
    n_neg = len(meta) - n_pos
    print(f"  Patients: {len(meta)} | Acidosis: {n_pos} ({n_pos/len(meta):.1%}) | Normal: {n_neg}")
    print(f"  scale_pos_weight = {n_neg/n_pos:.2f}  (use in LightGBM)")

    return accel, decel, summary, meta


def get_valid_features(df, feature_list):
    """Return only features that actually exist in the dataframe."""
    return [f for f in feature_list if f in df.columns]


def aggregate_windowed(df, feature_list, time_col, trend_features, window_types, prefix):
    """
    For rows belonging to windowed types (5min + 10min merged):
      - Compute mean, std, max, min, median per patient per feature
      - Compute temporal trend slope (scipy linregress) per patient per trend feature
      - Compute event count per patient

    Returns a patient-level dataframe with prefixed column names.
    """
    sub = df[df["type"].isin(window_types)].copy()
    feats = get_valid_features(sub, feature_list)

    # ── Standard aggregations ──────────────────────────────────────────────────
    agg_dict = {f: AGG_FUNCS for f in feats}
    agg_df   = sub.groupby("file_id").agg(agg_dict)
    agg_df.columns = [f"{prefix}__{col}__{stat}" for col, stat in agg_df.columns]

    # ── Event count ───────────────────────────────────────────────────────────
    count_df = sub.groupby("file_id").size().rename(f"{prefix}__n_events")

    # ── Temporal trend slopes ─────────────────────────────────────────────────
    trend_feats = get_valid_features(sub, trend_features)
    trend_rows  = {}

    if time_col in sub.columns:
        for pid, grp in sub.groupby("file_id"):
            row = {}
            t = grp[time_col].values
            for feat in trend_feats:
                vals = grp[feat].dropna()
                t_clean = grp.loc[vals.index, time_col].values
                if len(vals) >= 3 and len(np.unique(t_clean)) > 1:
                    slope, _, _, _, _ = stats.linregress(t_clean, vals.values)
                else:
                    slope = np.nan
                row[f"{prefix}__slope__{feat}"] = slope
            trend_rows[pid] = row

        trend_df = pd.DataFrame.from_dict(trend_rows, orient="index")
        trend_df.index.name = "file_id"
    else:
        trend_df = pd.DataFrame()

    # ── Combine ───────────────────────────────────────────────────────────────
    result = agg_df.join(count_df)
    if not trend_df.empty:
        result = result.join(trend_df)

    return result.reset_index()


def extract_global(df, feature_list, window_type, prefix):
    """
    For the global window rows — aggregate per patient (mean, std, max, min, median).
    Global rows have a different temporal scope to 5min/10min so kept separate
    with a global prefix to distinguish them.

    Returns a patient-level dataframe with prefixed column names.
    """
    sub   = df[df["type"] == window_type].copy()
    feats = get_valid_features(sub, feature_list)

    agg_df = sub.groupby("file_id")[feats].agg(AGG_FUNCS)
    agg_df.columns = [f"{prefix}__global__{col}__{stat}" for col, stat in agg_df.columns]

    return agg_df.reset_index()


def impute(df, id_col="file_id"):
    """
    Impute missing values:
      - Add missingness indicator flags for high-missing accel quartile features
      - Median impute all remaining numeric columns
      - Zero-fill any remaining NaNs (binary/flag columns)
    """
    print("  Imputing missing values...")

    # Missingness indicator flags for high-missing features
    for feat in HIGH_MISSING_ACCEL_FEATURES:
        windowed_cols = [c for c in df.columns if feat in c]
        for col in windowed_cols:
            if df[col].isnull().any():
                df[f"{col}__missing"] = df[col].isnull().astype(int)

    # Median impute numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != id_col]
    medians  = df[num_cols].median()
    df[num_cols] = df[num_cols].fillna(medians)

    # Zero-fill anything left
    df = df.fillna(IMPUTE_CONSTANT)

    remaining = df.isnull().sum().sum()
    print(f"  Remaining NaNs after imputation: {remaining}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_feature_matrix():
    """
    Full feature engineering pipeline.
    Returns the patient-level feature matrix and the target series.
    """

    # ── 1. Load ───────────────────────────────────────────────────────────────
    accel, decel, summary, meta = load_data()

    # Drop outcome columns from FHR datasets to avoid clashes on merge
    for df in [accel, decel, summary]:
        cols_to_drop = [c for c in OUTCOME_COLS if c in df.columns]
        df.drop(columns=cols_to_drop, inplace=True)

    # ── 2. Branch 1 — Summary / FHR Variability ───────────────────────────────
    print("\nBuilding Branch 1 — Summary / FHR Variability...")
    sum_windowed = aggregate_windowed(
        df            = summary,
        feature_list  = SUMMARY_FEATURES,
        time_col      = SUMMARY_TIME_COL,
        trend_features= SUMMARY_TREND_FEATURES,
        window_types  = SUMMARY_WINDOWS,
        prefix        = "sum",
    )
    # Summary global is exactly 1 row per patient — extract directly, no aggregation needed
    sum_global_raw = summary[summary["type"] == SUMMARY_GLOBAL].copy()
    sum_feats_valid = get_valid_features(sum_global_raw, SUMMARY_FEATURES)
    sum_global = sum_global_raw[["file_id"] + sum_feats_valid].rename(
        columns={f: f"sum__global__{f}" for f in sum_feats_valid}
    )
    branch1 = sum_windowed.merge(sum_global, on="file_id", how="left")
    print(f"  Branch 1 shape: {branch1.shape}")

    # ── 3. Branch 2 — Deceleration Morphology ─────────────────────────────────
    print("\nBuilding Branch 2 — Deceleration Morphology...")
    dec_windowed = aggregate_windowed(
        df            = decel,
        feature_list  = DECEL_FEATURES,
        time_col      = DECEL_TIME_COL,
        trend_features= DECEL_TREND_FEATURES,
        window_types  = DECEL_WINDOWS,
        prefix        = "dec",
    )
    dec_global = extract_global(
        df           = decel,
        feature_list = DECEL_FEATURES,
        window_type  = DECEL_GLOBAL,
        prefix       = "dec",
    )
    branch2 = dec_windowed.merge(dec_global, on="file_id", how="left")
    print(f"  Branch 2 shape: {branch2.shape}")

    # ── 4. Branch 3 — Acceleration Reactivity ─────────────────────────────────
    print("\nBuilding Branch 3 — Acceleration Reactivity...")
    acc_windowed = aggregate_windowed(
        df            = accel,
        feature_list  = ACCEL_FEATURES,
        time_col      = ACCEL_TIME_COL,
        trend_features= ACCEL_TREND_FEATURES,
        window_types  = ACCEL_WINDOWS,
        prefix        = "acc",
    )
    acc_global = extract_global(
        df           = accel,
        feature_list = ACCEL_FEATURES,
        window_type  = ACCEL_GLOBAL,
        prefix       = "acc",
    )
    branch3 = acc_windowed.merge(acc_global, on="file_id", how="left")
    print(f"  Branch 3 shape: {branch3.shape}")

    # ── 5. Branch 4 — Clinical / Meta ─────────────────────────────────────────
    print("\nBuilding Branch 4 — Clinical / Meta...")
    clin_feats  = get_valid_features(meta, CLINICAL_FEATURES)
    branch4     = meta[["file_id"] + clin_feats].copy()
    branch4     = branch4.rename(columns={f: f"clin__{f}" for f in clin_feats})
    print(f"  Branch 4 shape: {branch4.shape}")

    # ── 6. Merge all branches ─────────────────────────────────────────────────
    print("\nMerging all branches...")
    feature_matrix = (
        meta[["file_id", TARGET_COL, PH_COL]]
        .merge(branch1, on="file_id", how="left")
        .merge(branch2, on="file_id", how="left")
        .merge(branch3, on="file_id", how="left")
        .merge(branch4, on="file_id", how="left")
    )
    print(f"  Full feature matrix shape: {feature_matrix.shape}")

    # ── 7. Impute ─────────────────────────────────────────────────────────────
    print("\nImputing...")
    feature_matrix = impute(feature_matrix)

    # ── 8. Save ───────────────────────────────────────────────────────────────
    os.makedirs(RESULT_DIR, exist_ok=True)
    feature_matrix.to_csv(FEATURE_MATRIX_PATH, index=False)
    print(f"\nFeature matrix saved to: {FEATURE_MATRIX_PATH}")
    print(f"Final shape: {feature_matrix.shape}")
    print(f"Columns: {feature_matrix.shape[1]} features for {feature_matrix.shape[0]} patients")

    # ── 9. Summary report ─────────────────────────────────────────────────────
    feat_cols = [c for c in feature_matrix.columns if c not in ["file_id", TARGET_COL, PH_COL]]
    branch_counts = {
        "Branch 1 — Summary":    sum(1 for c in feat_cols if c.startswith("sum__")),
        "Branch 2 — Decel":      sum(1 for c in feat_cols if c.startswith("dec__")),
        "Branch 3 — Accel":      sum(1 for c in feat_cols if c.startswith("acc__")),
        "Branch 4 — Clinical":   sum(1 for c in feat_cols if c.startswith("clin__")),
    }
    print("\nFeatures per branch:")
    for branch, count in branch_counts.items():
        print(f"  {branch}: {count} features")

    target = feature_matrix[TARGET_COL]
    features = feature_matrix.drop(columns=["file_id", TARGET_COL, PH_COL])

    return features, target, feature_matrix


# ══════════════════════════════════════════════════════════════════════════════
# RUN STANDALONE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    features, target, full_matrix = build_feature_matrix()
    print("\nDone. Ready to pass to branches.py")