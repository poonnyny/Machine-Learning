import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from prepare_data import ROOT


def save_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "_plot_result" / name, dpi=150, bbox_inches="tight")
    plt.close()


def plot_results(df, results, tuning, distributions, matrices):
    ## Delivery coordinate scatter sample.
    sample = df.sample(min(len(df), 5000), random_state=42)
    plt.figure(figsize=(8, 6))
    plt.scatter(sample["Delivery_location_longitude"], sample["Delivery_location_latitude"], s=6, alpha=0.4)
    plt.xlabel("Delivery longitude")
    plt.ylabel("Delivery latitude")
    plt.title("Delivery drop-off coordinates (sample)")
    save_plot("delivery_coordinates.png")

    ## K selection curves.
    plt.figure(figsize=(9, 5))
    for name, group in tuning.groupby("experiment", sort=False):
        plt.plot(group["k"], group["validation_macro_f1"] * 100, marker="o", label=name)
    plt.xlabel("Number of neighbors (K)")
    plt.ylabel("Validation macro F1 (%)")
    plt.ylim(0, 100)
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
    plt.title("K selection within each Food Delivery experiment")
    plt.xticks(tuning["k"].unique())
    plt.legend()
    save_plot("k_comparison.png")

    ## KNN vs baseline comparison.
    x = np.arange(len(results))
    plt.figure(figsize=(10, 5))
    knn_bars = plt.bar(x - 0.18, results["test_macro_f1"] * 100, 0.36, label="KNN")
    base_bars = plt.bar(x + 0.18, results["baseline_macro_f1"] * 100, 0.36, label="Most frequent baseline")
    plt.bar_label(knn_bars, fmt="%.1f%%", padding=3)
    plt.bar_label(base_bars, fmt="%.1f%%", padding=3)
    plt.xticks(x, results["experiment"], rotation=12)
    plt.ylim(0, 100)
    plt.ylabel("Test macro F1 (%)")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
    plt.title("KNN vs baseline across delivery labeling tasks")
    plt.legend()
    save_plot("experiment_comparison.png")

    ## Row-normalized confusion matrices.
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, (classes, matrix)) in zip(axes.flat, matrices.items()):
        totals = matrix.sum(axis=1, keepdims=True)
        pct = np.divide(matrix * 100.0, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)
        hm = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        cbar = fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Actual class (%)")
        cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        for r in range(len(classes)):
            for c in range(len(classes)):
                color = "white" if pct[r, c] > 50 else "black"
                ax.text(c, r, f"{pct[r, c]:.1f}%", ha="center", va="center", color=color)
        ax.set_xticks(range(len(classes)), classes, rotation=20)
        ax.set_yticks(range(len(classes)), classes)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{name}\nRow-normalized (%)")
    save_plot("confusion_matrices.png")

    ## Class distribution across splits.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, name in zip(axes.flat, results["experiment"]):
        counts = distributions.loc[distributions["experiment"] == name]
        table = counts.pivot(index="split", columns="class", values="count")
        table = table.reindex(index=["train", "validation", "test"], columns=matrices[name][0])
        (table.div(table.sum(axis=1), axis=0) * 100).plot.bar(stacked=True, ax=ax, rot=0)
        ax.set(title=name, ylabel="Class distribution (%)", xlabel="", ylim=(0, 100))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.legend(fontsize=7)
    save_plot("class_distribution.png")


def plot_flowchart():
    steps = [
        "Read Food Delivery CSV (_data/train.csv)",
        "Clean missing values, coordinates and duplicates",
        "Compute Haversine distance_km from pickup/drop lat-lon",
        "Chronological split: 60% train / 20% validation / 20% test",
        "Create delivery time/distance label schemes",
        "Tune K with median imputer + OneHotEncoder + StandardScaler + KNN",
        "Select best K using validation macro F1",
        "Evaluate KNN and baseline on test split",
        "Export CSV summaries, predictions and PNG plots",
    ]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, step in enumerate(steps):
        y = 0.95 - i * 0.108
        ax.text(0.5, y, step, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.7", facecolor="#e4f1fb", edgecolor="#336699"))
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.078), xytext=(0.5, y - 0.03),
                        arrowprops=dict(arrowstyle="->", color="#336699"))
    save_plot("workflow.png")