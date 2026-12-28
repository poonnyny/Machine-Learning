import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, ROOT

K_VALUES = [3, 5, 7, 11, 15, 21]


def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def run_experiments(df):
    train = df.loc[df["split"] == "train"]
    validation = df.loc[df["split"] == "validation"]
    test = df.loc[df["split"] == "test"]

    t_train = train["time_taken_min"]
    d_train = train["distance_km"]

    experiments = {
        "time_binary_median": ("time_taken_min", ["Fast", "Slow"], t_train.quantile([0.5]).tolist()),
        "time_three_quantiles": ("time_taken_min", ["Fast", "Moderate", "Slow"], t_train.quantile([1 / 3, 2 / 3]).tolist()),
        "time_fixed_cuts": ("time_taken_min", ["Fast", "Moderate", "Slow"], [20.0, 35.0]),
        "distance_three_quantiles": ("distance_km", ["Short", "Medium", "Long"], d_train.quantile([1 / 3, 2 / 3]).tolist()),
    }

    results = []
    tuning = []
    thresholds = []
    distributions = []
    predictions = pd.DataFrame({
        "time_taken_min": test["time_taken_min"].values,
        "distance_km": test["distance_km"].values,
    }, index=test.index)
    matrices = {}

    for name, (target_col, classes, cuts) in experiments.items():
        labels = pd.cut(
            df[target_col],
            [-np.inf] + cuts + [np.inf],
            labels=classes,
            right=False,
        ).astype(str)

        y_train = labels.loc[train.index]
        y_val = labels.loc[validation.index]
        y_test = labels.loc[test.index]

        for i, cut in enumerate(cuts):
            thresholds.append({"experiment": name, "boundary": i + 1, "threshold": cut})

        for split in ["train", "validation", "test"]:
            counts = labels.loc[df["split"] == split].value_counts()
            for label in classes:
                distributions.append({
                    "experiment": name,
                    "split": split,
                    "class": label,
                    "count": int(counts.get(label, 0)),
                })

        best_score = -1.0
        best_k = None
        best_model = None

        for k in K_VALUES:
            model = Pipeline([
                ("prep", build_preprocessor()),
                ("knn", KNeighborsClassifier(n_neighbors=k, weights="uniform", metric="euclidean", n_jobs=-1)),
            ])
            model.fit(train[FEATURES], y_train)
            val_pred = model.predict(validation[FEATURES])
            score = f1_score(y_val, val_pred, labels=classes, average="macro", zero_division=0)
            tuning.append({
                "experiment": name,
                "k": k,
                "validation_macro_f1": score,
                "validation_accuracy": accuracy_score(y_val, val_pred),
            })
            if score > best_score:
                best_score, best_k, best_model = score, k, model

        test_pred = best_model.predict(test[FEATURES])
        baseline = Pipeline([
            ("prep", build_preprocessor()),
            ("dummy", DummyClassifier(strategy="most_frequent")),
        ])
        baseline.fit(train[FEATURES], y_train)
        base_pred = baseline.predict(test[FEATURES])

        results.append({
            "experiment": name,
            "classes": len(classes),
            "best_k": best_k,
            "validation_macro_f1": best_score,
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_macro_f1": f1_score(y_test, test_pred, labels=classes, average="macro", zero_division=0),
            "test_weighted_f1": f1_score(y_test, test_pred, labels=classes, average="weighted", zero_division=0),
            "baseline_accuracy": accuracy_score(y_test, base_pred),
            "baseline_macro_f1": f1_score(y_test, base_pred, labels=classes, average="macro", zero_division=0),
        })

        report = classification_report(y_test, test_pred, labels=classes, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(ROOT / "_evaluation" / f"{name}_report.csv")

        matrix = confusion_matrix(y_test, test_pred, labels=classes)
        pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("actual").to_csv(
            ROOT / "_evaluation" / f"{name}_confusion_matrix.csv"
        )

        predictions[f"{name}_actual"] = y_test.values
        predictions[f"{name}_predicted"] = test_pred
        matrices[name] = (classes, matrix)
        print(f"{name}: K={best_k}, test accuracy={accuracy_score(y_test, test_pred):.4f}")

    results_df = pd.DataFrame(results)
    tuning_df = pd.DataFrame(tuning)
    dist_df = pd.DataFrame(distributions)

    results_df.to_csv(ROOT / "_evaluation" / "experiment_summary.csv", index=False)
    tuning_df.to_csv(ROOT / "_evaluation" / "k_comparison.csv", index=False)
    pd.DataFrame(thresholds).to_csv(ROOT / "_evaluation" / "label_thresholds.csv", index=False)
    dist_df.to_csv(ROOT / "_evaluation" / "class_distribution.csv", index=False)
    predictions.to_csv(ROOT / "_result" / "test_predictions.csv", index=False)
    return results_df, tuning_df, dist_df, matrices