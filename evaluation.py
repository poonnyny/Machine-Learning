# evaluation.py
# Step 4: Evaluate clustering results against target columns in eeg_dataset.csv
# Input : results/cluster_result.csv
# Output: results/evaluation.csv

import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)

RESULTS_DIR = "results"


def evaluate_pair(df, cluster_col, target_col):
    y_true = df[target_col]
    y_pred = df[cluster_col]

    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)

    mapping = {}
    for c in sorted(y_pred.unique()):
        majority = y_true[y_pred == c].mode()
        if not majority.empty:
            mapping[c] = majority.iloc[0]

    y_mapped = y_pred.map(mapping)
    acc = accuracy_score(y_true, y_mapped)
    prec = precision_score(y_true, y_mapped, average="macro", zero_division=0)
    rec = recall_score(y_true, y_mapped, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_mapped, average="macro", zero_division=0)

    print(f"\n=== Crosstab: {cluster_col} vs {target_col} ===")
    print(pd.crosstab(y_pred, y_true))

    return {
        "cluster_col": cluster_col,
        "target_col": target_col,
        "ari": round(ari, 4),
        "nmi": round(nmi, 4),
        "mapped_accuracy": round(acc, 4),
        "mapped_macro_precision": round(prec, 4),
        "mapped_macro_recall": round(rec, 4),
        "mapped_macro_f1": round(f1, 4),
    }


if __name__ == "__main__":
    in_path = os.path.join(RESULTS_DIR, "cluster_result.csv")
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ {in_path} กรุณารัน k_mean.py ก่อน")

    df = pd.read_csv(in_path)
    cluster_cols = [c for c in ["cluster_k4", "cluster_k2"] if c in df.columns]
    target_cols = [c for c in ["stress", "valence", "arousal"] if c in df.columns]
    if not target_cols and "label" in df.columns:
        target_cols = ["label"]

    rows = []
    for c_col in cluster_cols:
        for t_col in target_cols:
            rows.append(evaluate_pair(df, c_col, t_col))

    eval_df = pd.DataFrame(rows)
    out_path = os.path.join(RESULTS_DIR, "evaluation.csv")
    eval_df.to_csv(out_path, index=False)
    print("\nSaved ->", out_path)
    print(eval_df.to_string(index=False))