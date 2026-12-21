## =============================================================
## load_data.py
## Step 1 : Load EEG dataset file(s) from data_ folder
## Supports: .csv, .txt (whitespace/semicolon/comma), .npy
## Can run alone : python load_data.py
## =============================================================

import os
import glob
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")

CANDIDATE_PATTERNS = [
    "*.csv",
    "*.txt",
    "*.npy",
]


def find_dataset_file(data_dir=DATA_DIR):
    for pat in CANDIDATE_PATTERNS:
        files = sorted(glob.glob(os.path.join(data_dir, pat)))
        if files:
            return files[0]
    raise FileNotFoundError(
        f"No EEG dataset file found in {data_dir}. "
        "Place the downloaded Kaggle file (e.g., eeg_dataset.csv) inside data_/."
    )


def _detect_sep(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        sample = f.readline()
    if ";" in sample:
        return ";"
    if "\t" in sample:
        return "\t"
    return ","


def load_data(file_path=None):
    if file_path is None:
        file_path = find_dataset_file()
    print("Loading EEG data from :", file_path)

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext == ".txt":
        sep = _detect_sep(file_path)
        df = pd.read_csv(file_path, sep=sep, header=None)
        df.columns = [f"ch_{i}" for i in range(df.shape[1])]
    elif ext == ".npy":
        arr = np.load(file_path, allow_pickle=True)
        if arr.ndim == 1:
            df = pd.DataFrame({"signal": arr})
        else:
            df = pd.DataFrame(arr, columns=[f"f_{i}" for i in range(arr.shape[1])])
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    print("Data shape :", df.shape)
    return df


def data_summary(df):
    summary = pd.DataFrame()
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["missing_%"] = (df.isna().mean() * 100).round(3)
    num_df = df.select_dtypes(include=[np.number])
    summary["mean"] = num_df.mean().round(4)
    summary["std"] = num_df.std().round(4)
    summary["min"] = num_df.min()
    summary["max"] = num_df.max()
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = load_data()

    print("\n--- First 5 rows ---")
    print(df.head())

    summary = data_summary(df)
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()