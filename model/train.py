"""Train comparable Linear Regression and Random Forest models from uber.csv."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from features import FEATURE_COLUMNS, add_time_features

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "model" / "artifacts"


def prepare_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["fare_amount", "pickup_longitude", "pickup_latitude",
                "dropoff_longitude", "dropoff_latitude", "pickup_datetime"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    if "passenger_count" not in df:
        df["passenger_count"] = 1
    df = df.drop_duplicates(subset=required).copy()
    df = add_time_features(df)
    df["fare_amount"] = pd.to_numeric(df["fare_amount"], errors="coerce")
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS + ["fare_amount"])
    # Reject invalid coordinates, zero-length trips, and obvious target/data errors.
    valid_geo = (df.pickup_latitude.between(-90, 90) & df.dropoff_latitude.between(-90, 90)
                 & df.pickup_longitude.between(-180, 180) & df.dropoff_longitude.between(-180, 180))
    df = df[valid_geo & df.distance_km.between(0.05, 250) & df.fare_amount.between(0.5, 500)
            & df.passenger_count.between(1, 6)]
    if len(df) < 50:
        raise ValueError(f"Only {len(df)} usable rows remain; provide at least 50 valid trips.")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "uber.csv"))
    parser.add_argument("--trees", type=int, default=100)
    args = parser.parse_args()
    df = prepare_data(Path(args.dataset))
    X, y = df[FEATURE_COLUMNS], df.fare_amount
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=args.trees, random_state=42,
                                               n_jobs=-1, min_samples_leaf=2),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    scores = {"rows_used": len(df), "features": FEATURE_COLUMNS, "target_units": "same as fare_amount"}
    for name, estimator in models.items():
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        scores[name] = {
            "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
            "r2": round(float(r2_score(y_test, predictions)), 4),
        }
        joblib.dump({"model": estimator, "features": FEATURE_COLUMNS,
                     "target_units": "same as fare_amount"}, ARTIFACTS / f"{name}.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
