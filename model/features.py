"""Shared feature engineering for training and live predictions."""
from __future__ import annotations

import math
from datetime import datetime

import pandas as pd

FEATURE_COLUMNS = [
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "distance_km",
    "hour",
    "weekday",
    "month",
    "passenger_count",
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates, in kilometres."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))


def trip_features(pickup_latitude, pickup_longitude, dropoff_latitude,
                  dropoff_longitude, passenger_count, ride_time) -> dict:
    when = datetime.fromisoformat(ride_time)
    return {
        "pickup_longitude": float(pickup_longitude),
        "pickup_latitude": float(pickup_latitude),
        "dropoff_longitude": float(dropoff_longitude),
        "dropoff_latitude": float(dropoff_latitude),
        "distance_km": haversine_km(float(pickup_latitude), float(pickup_longitude),
                                    float(dropoff_latitude), float(dropoff_longitude)),
        "hour": when.hour,
        "weekday": when.weekday(),
        "month": when.month,
        "passenger_count": int(passenger_count),
    }


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["pickup_datetime"] = pd.to_datetime(frame["pickup_datetime"], errors="coerce", utc=True)
    frame["hour"] = frame["pickup_datetime"].dt.hour
    frame["weekday"] = frame["pickup_datetime"].dt.weekday
    frame["month"] = frame["pickup_datetime"].dt.month
    frame["distance_km"] = frame.apply(
        lambda r: haversine_km(r.pickup_latitude, r.pickup_longitude,
                               r.dropoff_latitude, r.dropoff_longitude), axis=1
    )
    return frame
