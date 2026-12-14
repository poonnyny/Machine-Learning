# k_mean.py
# Step 3: K-Means clustering on standardized EEG features
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv

import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

OUT_DIR = "results"
K_MAIN = 4
RANDOM_STATE = 42

FEATURE_COLS = [
    "eeg_mean",
    "eeg_std",
    "eeg_max",
    "eeg_min",
    "eeg_ptp",
    "eeg_abs_skew_proxy",
]


def load_features():
    csv_path = os.path.join(OUT_DIR, "eeg_features.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ {csv_path} กรุณารัน preprocess.py ก่อน")

    df = pd.read_csv(csv_path)
    cols = [c for c in FEATURE_COLS if c in df.columns]
    if not cols:
        raise ValueError("ไม่พบคอลัมน์ฟีเจอร์ใน eeg_features.csv")
    return df, cols


def run_elbow(X, k_min=2, k_max=10):
    max_k = min(k_max, len(X) - 1)
    rows = []
    for k in range(k_min, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        rows.append([k, km.inertia_, sil])
        print(f"k = {k} | inertia = {km.inertia_:.2f} | silhouette = {sil:.4f}")
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df, feature_cols = load_features()
    print(f"Use {len(feature_cols)} features: {feature_cols}")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    print(f"\n--- Train K-Means k = {K_MAIN} ---")
    km4 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k4 = km4.fit_predict(X)

    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    meta_cols = [c for c in ["record_id", "subject_id", "session_id", "age", "gender", "time_of_day", "valence", "arousal", "stress", "label"] if c in df.columns]
    result = df[meta_cols].copy()
    result["cluster_k4"] = cluster_k4
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    centers = scaler.inverse_transform(km4.cluster_centers_)
    centers_df = pd.DataFrame(centers, columns=feature_cols)
    centers_df.insert(0, "cluster", range(K_MAIN))
    centers_df.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nCluster size (k=4):")
    print(result["cluster_k4"].value_counts().sort_index())
    print("\nCluster size (k=2):")
    print(result["cluster_k2"].value_counts().sort_index())
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")