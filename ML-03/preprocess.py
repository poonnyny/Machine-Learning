## =============================================================
## preprocess.py
## Step 3 : Clean EEG data, detect target/features, encode labels,
##          and split into train / test set (stratified)
## Can run alone : python preprocess.py
## =============================================================

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from load_data import load_data, CSV_DIR

TEST_SIZE = 0.2
RANDOM_STATE = 42

# ตั้งค่าชื่อคอลัมน์เป้าหมายเองได้ หากระบบตรวจไม่เจออัตโนมัติ
TARGET_OVERRIDE = os.environ.get("EEG_TARGET_COL", "").strip()
TARGET_CANDIDATES = [
    "label", "Label", "target", "Target",
    "stress", "Stress", "emotion", "Emotion", "class", "Class", "state", "State"
]

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")
META_FILE = os.path.join(CSV_DIR, "03_meta.csv")

FEATURES = []
CLASS_NAMES = []


def detect_target_column(df):
    if TARGET_OVERRIDE and TARGET_OVERRIDE in df.columns:
        return TARGET_OVERRIDE
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            return col
    # fallback: ใช้คอลัมน์สุดท้ายหากมีจำนวนคลาสไม่มาก (2-10 คลาส)
    last_col = df.columns[-1]
    if df[last_col].nunique(dropna=True) <= 10:
        return last_col
    raise ValueError(
        "Cannot detect EEG target column automatically. "
        "Set environment variable EEG_TARGET_COL=<column_name>."
    )


def clean_data(df, target_col):
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=[target_col])

    # แปลงคอลัมน์ฟีเจอร์ที่เป็นตัวเลขให้ปลอดภัย และเติมค่าว่างด้วย median
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = []
    for c in feature_cols:
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().sum() > 0:
            df[c] = converted.fillna(converted.median())
            numeric_cols.append(c)
        else:
            # กรณีเป็นข้อความ/หมวดหมู่ เช่น gender หรือ time_of_day
            df[c] = df[c].fillna("missing").astype("category").cat.codes
            numeric_cols.append(c)

    print("Dropped rows with missing target :", before - len(df))
    print("Usable feature count             :", len(numeric_cols))
    return df, numeric_cols


def preprocess(df):
    global FEATURES, CLASS_NAMES

    target_col = detect_target_column(df)
    df, feature_cols = clean_data(df, target_col)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(df[target_col].astype(str))
    class_names = [str(c) for c in encoder.classes_]

    X = df[feature_cols].copy()
    y = pd.Series(y_encoded, index=df.index, name="target")

    # ตรวจว่ามีคลาสที่มีตัวอย่างน้อยกว่า 2 หรือไม่ (หากมีจะ stratify ไม่ได้)
    vc = y.value_counts()
    stratify_arg = y if (vc.min() >= 2 and len(vc) > 1) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_arg,
    )

    FEATURES = list(feature_cols)
    CLASS_NAMES = class_names

    meta = pd.DataFrame({
        "target_col": [target_col],
        "n_features": [len(FEATURES)],
        "classes": ["|".join(CLASS_NAMES)],
    })
    return df, X_train, X_test, y_train, y_test, meta, feature_cols, class_names


def load_train_test():
    global FEATURES, CLASS_NAMES
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE) and os.path.exists(META_FILE)):
        main()

    meta = pd.read_csv(META_FILE)
    CLASS_NAMES = str(meta["classes"].iloc[0]).split("|")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    FEATURES = [c for c in train.columns if c != "target"]

    return train[FEATURES], test[FEATURES], train["target"], test["target"]


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = load_data()
    df, X_train, X_test, y_train, y_test, meta, feat_cols, class_names = preprocess(df)

    meta.to_csv(META_FILE, index=False)
    pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1).to_csv(
        TRAIN_FILE, index=False
    )
    pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1).to_csv(
        TEST_FILE, index=False
    )

    count = pd.DataFrame({
        "train": y_train.value_counts().reindex(range(len(class_names)), fill_value=0),
        "test": y_test.value_counts().reindex(range(len(class_names)), fill_value=0),
    })
    count.index = class_names
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nTarget column :", meta["target_col"].iloc[0])
    print("Classes       :", class_names)
    print("Train size    :", X_train.shape)
    print("Test size     :", X_test.shape)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()