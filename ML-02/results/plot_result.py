# plot_result.py
# Step 6: Plot Elbow, Silhouette, and PCA cluster scatter plots
# Input : results/elbow_result.csv, results/cluster_result.csv
# Output: figures/elbow_silhouette.png, figures/pca_k4.png, figures/pca_k2.png

import os
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = "results"
FIG_DIR = "figures"


def plot_elbow_and_silhouette(elbow_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(elbow_df["k"], elbow_df["inertia"], marker="o")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(elbow_df["k"], elbow_df["silhouette"], marker="s")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "elbow_silhouette.png"), dpi=150)
    plt.close()


def plot_pca(res_df, cluster_col, filename, title):
    plt.figure(figsize=(7, 5))
    for c in sorted(res_df[cluster_col].unique()):
        sub = res_df[res_df[cluster_col] == c]
        plt.scatter(sub["pc1"], sub["pc2"], label=f"Cluster {c}", alpha=0.7, s=22)

    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    elbow_df = pd.read_csv(os.path.join(RESULTS_DIR, "elbow_result.csv"))
    res_df = pd.read_csv(os.path.join(RESULTS_DIR, "cluster_result.csv"))

    plot_elbow_and_silhouette(elbow_df)
    if "cluster_k4" in res_df.columns:
        plot_pca(res_df, "cluster_k4", "pca_k4.png", "K-Means Clustering (k=4) - EEG Dataset")
    if "cluster_k2" in res_df.columns:
        plot_pca(res_df, "cluster_k2", "pca_k2.png", "K-Means Clustering (k=2) - EEG Dataset")
    print("Saved plots to ->", FIG_DIR)