# load_data.py
# Step 1: Load EEG-Dataset/eeg_dataset.csv and save unified table to results/eeg_raw.csv

import glob
import os
import pandas as pd

DATA_DIR = "EEG-Dataset"
OUT_DIR = "results"


def find_dataset_csv(data_dir=DATA_DIR):
    if not os.path.isdir(data_dir):
        return None
    csv_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        return None
    for fp in csv_files:
        if os.path.basename(fp).lower() == "eeg_dataset.csv":
            return fp
    return csv_files[0]


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = find_dataset_csv(DATA_DIR)
    if csv_path is None:
        raise FileNotFoundError(f"ไม่พบไฟล์ .csv ในโฟลเดอร์ '{DATA_DIR}'")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"ไฟล์ {csv_path} ไม่มีข้อมูล")

    df = df.copy()
    df["record_id"] = [f"{os.path.basename(csv_path)}#row{i}" for i in range(len(df))]
    # Default target label for clustering evaluation (can be stress, valence, or arousal)
    if "stress" in df.columns:
        df["label"] = df["stress"]
    elif "valence" in df.columns:
        df["label"] = df["valence"]
    elif "arousal" in df.columns:
        df["label"] = df["arousal"]
    else:
        df["label"] = 0

    out_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out_path, index=False)

    print(f"Loaded {len(df)} records from {csv_path} -> {out_path}")
    print("Columns:", list(df.columns))
    print("\nLabel (stress) distribution:")
    print(df["label"].value_counts().sort_index())