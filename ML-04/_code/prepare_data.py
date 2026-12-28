from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = [
    "distance_km",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
    "Vehicle_condition",
    "multiple_deliveries",
]
CATEGORICAL_FEATURES = [
    "Weatherconditions",
    "Road_traffic_density",
    "Type_of_vehicle",
    "Festival",
    "City",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def haversine_km(lat1, lon1, lat2, lon2):
    radius_km = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def parse_time_taken(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_data():
    ## Read raw delivery records and normalize missing markers.
    path = ROOT / "_data" / "train.csv"
    df = pd.read_csv(path, na_values=["NaN", "nan", "", "?", "None"])
    raw_rows = len(df)

    df.columns = [c.strip() for c in df.columns]
    df["time_taken_min"] = parse_time_taken(df["Time_taken(min)"])

    for col in [
        "Restaurant_latitude", "Restaurant_longitude",
        "Delivery_location_latitude", "Delivery_location_longitude",
        "Vehicle_condition", "multiple_deliveries",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})
            df[col] = df[col].str.replace(r"^conditions\s+", "", regex=True, flags=re.IGNORECASE)
        else:
            df[col] = "Unknown"

    df.isna().sum().rename("missing_rows").to_csv(ROOT / "_evaluation" / "missing_values.csv")

    ## Drop rows missing target or valid coordinates, then remove exact duplicates.
    valid_coords = (
        df["Restaurant_latitude"].between(-90, 90)
        & df["Delivery_location_latitude"].between(-90, 90)
        & df["Restaurant_longitude"].between(-180, 180)
        & df["Delivery_location_longitude"].between(-180, 180)
    )
    duplicates = int(df.duplicated().sum())
    df = df.loc[df["time_taken_min"].notna() & valid_coords].drop_duplicates().copy()

    df["distance_km"] = haversine_km(
        df["Restaurant_latitude"], df["Restaurant_longitude"],
        df["Delivery_location_latitude"], df["Delivery_location_longitude"],
    )

    if "Order_Date" in df.columns:
        order_dt = pd.to_datetime(df["Order_Date"], format="%d-%m-%Y", errors="coerce")
        df["order_date"] = order_dt
        df = df.sort_values(["order_date", "ID"] if "ID" in df.columns else ["order_date"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    ## Chronological split (60 / 20 / 20) to avoid leakage.
    n = len(df)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    df["split"] = "test"
    df.loc[:train_end - 1, "split"] = "train"
    df.loc[train_end:val_end - 1, "split"] = "validation"

    df.to_csv(ROOT / "_result" / "prepared_deliveries.csv", index=False)

    quality = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": duplicates,
        "retained_rows": len(df),
        "excluded_rows": raw_rows - len(df),
    }
    pd.Series(quality, name="value").to_csv(ROOT / "_evaluation" / "data_quality.csv")

    splits = df.groupby("split").agg(rows=("time_taken_min", "count"), mean_distance_km=("distance_km", "mean"))
    splits.to_csv(ROOT / "_evaluation" / "data_splits.csv")
    return df