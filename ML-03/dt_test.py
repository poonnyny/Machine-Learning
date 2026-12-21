## =============================================================
## dt_test.py
## Step 6 : Test the models on the test set (data the model never saw)
##          and compare baseline vs tuned model
## Can run alone : python dt_test.py
## =============================================================

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

from load_data import CSV_DIR
from preprocess import load_train_test
from decision_tree import PLOT_DIR, BASE_MODEL_FILE
from fine_tune import BEST_MODEL_FILE


def load_model(path, name):
    if not os.path.exists(path):
        print(name, "model not found -> train it first")
        if path == BASE_MODEL_FILE:
            import decision_tree
            decision_tree.main()
        else:
            import fine_tune
            fine_tune.main()
    return joblib.load(path)


def test_model(model, X_test, y_test, class_names, name):
    y_pred = model.predict(X_test)
    labels = list(range(len(class_names)))

    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
    }

    print("\n=====", name, "=====")
    print(classification_report(
        y_test, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0
    ))

    report = classification_report(
        y_test, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.round(4).to_csv(
        os.path.join(CSV_DIR, f"06_report_{name}.csv")
    )

    pred = pd.DataFrame({"actual": y_test.values, "predict": y_pred}, index=y_test.index)
    pred.to_csv(os.path.join(CSV_DIR, f"06_prediction_{name}.csv"))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion matrix - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"06_confusion_matrix_{name}.png"), dpi=120)
    plt.close()

    return result


def plot_compare(compare):
    metrics = ["accuracy", "precision", "recall", "f1"]
    ax = compare.set_index("model")[metrics].T.plot(
        kind="bar", figsize=(8, 5), color=["gray", "seagreen"]
    )
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.title("Baseline vs Tuned Decision Tree (test set)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_compare_models.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    _, X_test, _, y_test = load_train_test()
    from preprocess import CLASS_NAMES

    base_model = load_model(BASE_MODEL_FILE, "baseline")
    best_model = load_model(BEST_MODEL_FILE, "tuned")

    results = [
        test_model(base_model, X_test, y_test, CLASS_NAMES, "baseline"),
        test_model(best_model, X_test, y_test, CLASS_NAMES, "tuned"),
    ]

    compare = pd.DataFrame(results).round(4)
    compare.to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)
    plot_compare(compare)

    print("\n--- Compare models ---")
    print(compare.to_string(index=False))


if __name__ == "__main__":
    main()