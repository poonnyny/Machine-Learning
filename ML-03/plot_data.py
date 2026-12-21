## =============================================================
## plot_data.py
## Step 2 : Plot EDA graphs for EEG dataset
## Can run alone : python plot_data.py
## =============================================================

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR
from preprocess import detect_target_column, clean_data

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = load_data()
    target_col = detect_target_column(df)
    clean_df, feat_cols = clean_data(df, target_col)

    # 1. Class distribution
    plt.figure(figsize=(7, 4))
    clean_df[target_col].astype(str).value_counts().plot(kind="bar", color="steelblue")
    plt.title(f"Class distribution ({target_col})")
    plt.ylabel("Count")
    save_fig("02_class_distribution.png")

    # 2. Correlation heatmap (จำกัดสูงสุด 15 คอลัมน์แรกเพื่อให้อ่านออก)
    cols_corr = feat_cols[:15]
    if len(cols_corr) >= 2:
        plt.figure(figsize=(10, 8))
        sns.heatmap(clean_df[cols_corr].corr(), cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Feature correlation heatmap (top 15 features)")
        save_fig("02_correlation.png")

    # 3. Histogram (สูงสุด 12 คอลัมน์แรก)
    cols_hist = feat_cols[:12]
    if cols_hist:
        clean_df[cols_hist].hist(bins=30, figsize=(14, 8), color="teal", edgecolor="black")
        plt.suptitle("EEG feature histograms (first 12 features)")
        save_fig("02_histogram.png")


if __name__ == "__main__":
    main()