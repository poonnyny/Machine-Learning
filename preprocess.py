# preprocess.py
# Step 2: Clean data and build EEG feature table
# Input : results/eeg_raw.csv
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd

IN_PATH = os.path.join("results", "eeg_raw.csv")
OUT_PATH = os.path.join("results", "eeg_features.csv")

EEG_BASE_COLS = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
META_COLS = ["record_id", "subject_id", "session_id", "age", "gender", "time_of_day", "valence", "arousal", "stress", "label"]


if __name__ == "__main__":
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(f"ไม่พบไฟล์ {IN_PATH} กรุณารัน load_data.py ก่อน")

    df = pd.read_csv(IN_PATH)
    missing_eeg = [c for c in EEG_BASE_COLS if c not in df.columns]
    if missing_eeg:
        raise ValueError(f"ขาดคอลัมน์ EEG ที่จำเป็น: {missing_eeg}")

    # Convert EEG base columns to numeric and impute missing values with column median if any
    for col in EEG_BASE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    feat_df = pd.DataFrame()
    for col in META_COLS:
        if col in df.columns:
            feat_df[col] = df[col]

    # Core EEG features from dataset
    feat_df["eeg_mean"] = df["eeg_mean"]
    feat_df["eeg_std"] = df["eeg_std"]
    feat_df["eeg_max"] = df["eeg_max"]
    feat_df["eeg_min"] = df["eeg_min"]

    # Derived amplitude / dispersion indicators from EEG summary statistics
    feat_df["eeg_ptp"] = df["eeg_max"] - df["eeg_min"]
    feat_df["eeg_abs_skew_proxy"] = (df["eeg_max"] + df["eeg_min"]) / (np.abs(df["eeg_min"]) + 1e-9)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    feat_df.to_csv(OUT_PATH, index=False)
    print(f"Prepared {len(feat_df)} feature rows -> {OUT_PATH}")
    print("Feature columns:", ["eeg_mean", "eeg_std", "eeg_max", "eeg_min", "eeg_ptp", "eeg_abs_skew_proxy"])