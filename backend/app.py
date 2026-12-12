from __future__ import annotations

import json
import os
import sqlite3
import sys
from functools import lru_cache
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from features import FEATURE_COLUMNS, trip_features  # noqa: E402

app = Flask(__name__, static_folder=str(ROOT / "frontend"), static_url_path="/static")
DB_PATH = Path(os.environ.get("FARE_DB_PATH", ROOT / "backend" / "instance" / "history.sqlite3"))
MODEL_PATH = ROOT / "model" / "artifacts"

PLACES = {
    "Charminar (Hyderabad)": (17.3616, 78.4747), "Hitech City (Hyderabad)": (17.4435, 78.3772),
    "Gachibowli (Hyderabad)": (17.4401, 78.3489), "Banjara Hills (Hyderabad)": (17.4156, 78.4347),
    "Jubilee Hills (Hyderabad)": (17.4326, 78.4071), "Secunderabad Station": (17.4337, 78.5016),
    "Rajiv Gandhi Airport (Shamshabad)": (17.2403, 78.4294), "Tank Bund / Hussain Sagar": (17.4239, 78.4738),
    "Begumpet (Hyderabad)": (17.4399, 78.4983), "Madhapur (Hyderabad)": (17.4486, 78.3908),
    "Kukatpally (Hyderabad)": (17.4948, 78.3996), "LB Nagar (Hyderabad)": (17.3457, 78.5522),
    "Ameerpet (Hyderabad)": (17.4375, 78.4483), "Nampally Station (Hyderabad)": (17.3918, 78.4690),
    "Golconda Fort": (17.3833, 78.4011), "Uppal (Hyderabad)": (17.4058, 78.5591),
    "Financial District (Hyderabad)": (17.4175, 78.3400), "RK Beach (Vizag)": (17.7146, 83.3233),
    "Visakhapatnam Railway Station": (17.7219, 83.2894), "Visakhapatnam Airport": (17.7211, 83.2245),
    "MVP Colony (Vizag)": (17.7387, 83.3322), "Gajuwaka (Vizag)": (17.6868, 83.2093),
    "Madhurawada (Vizag)": (17.8041, 83.3777), "Rushikonda Beach (Vizag)": (17.7825, 83.3850),
    "Simhachalam Temple (Vizag)": (17.7662, 83.2506), "Dwaraka Nagar (Vizag)": (17.7285, 83.3043),
    "Jagadamba Junction (Vizag)": (17.7092, 83.3009), "Kailasagiri (Vizag)": (17.7480, 83.3420),
    "Siripuram (Vizag)": (17.7208, 83.3123),
}
CITY_BOUNDS = {
    "Hyderabad": (17.15, 17.60, 78.20, 78.70),
    "Visakhapatnam": (17.50, 17.90, 83.10, 83.50),
}


def city_for(lat, lon):
    for city, (south, north, west, east) in CITY_BOUNDS.items():
        if south <= lat <= north and west <= lon <= east:
            return city
    return None


def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL,
        pickup_name TEXT, drop_name TEXT, pickup_lat REAL NOT NULL, pickup_lon REAL NOT NULL,
        drop_lat REAL NOT NULL, drop_lon REAL NOT NULL, distance_km REAL NOT NULL,
        passengers INTEGER NOT NULL, ride_time TEXT NOT NULL, rf_fare REAL NOT NULL,
        lr_fare REAL NOT NULL, estimate_type TEXT NOT NULL)""")
    conn.commit()
    return conn


@lru_cache(maxsize=2)
def load_model(name):
    path = MODEL_PATH / f"{name}.joblib"
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if bundle.get("features") != FEATURE_COLUMNS:
        raise RuntimeError(f"{name} artifact feature schema does not match the application.")
    return bundle["model"]


def predict(f):
    data = np.array([[f[c] for c in FEATURE_COLUMNS]], dtype=float)
    rf, lr = load_model("random_forest"), load_model("linear")
    if rf is not None and lr is not None:
        fare = float(rf.predict(data)[0])
        linear = float(lr.predict(data)[0])
        tree_values = [float(tree.predict(data)[0]) for tree in rf.estimators_]
        low, high = np.percentile(tree_values, [10, 90]).tolist()
        return max(0, fare), max(0, linear), max(0, float(low)), max(0, float(high)), "trained model"
    # A plainly disclosed local demo fallback; it is not a learned prediction.
    # Keep a modest baseline so the full UI works before the user supplies uber.csv.
    fare = 55 + f["distance_km"] * 13.5
    linear = 45 + f["distance_km"] * 12.0
    return fare, linear, fare * 0.82, fare * 1.18, "demo rate-card fallback"


@app.get("/")
def home():
    return send_from_directory(ROOT / "frontend", "index.html")


@app.get("/<page>")
def pages(page):
    if page in {"dashboard", "history", "about"}:
        return send_from_directory(ROOT / "frontend", f"{page}.html")
    return jsonify(error="Page not found"), 404


@app.get("/health")
def health():
    trained = (MODEL_PATH / "random_forest.joblib").exists() and (MODEL_PATH / "linear.joblib").exists()
    return jsonify(status="ok", model="RandomForestRegressor + LinearRegression" if trained else "demo fallback",
                   trained=trained)


@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True) or {}
    try:
        required = ["pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"]
        values = {key: float(body[key]) for key in required}
        passengers = int(body.get("passenger_count", 1))
        if not 1 <= passengers <= 6:
            raise ValueError("Passenger count must be between 1 and 6.")
        if not (-90 <= values["pickup_latitude"] <= 90 and -90 <= values["dropoff_latitude"] <= 90
                and -180 <= values["pickup_longitude"] <= 180 and -180 <= values["dropoff_longitude"] <= 180):
            raise ValueError("Pickup and dropoff must be valid latitude and longitude coordinates.")
        pcity = city_for(values["pickup_latitude"], values["pickup_longitude"])
        dcity = city_for(values["dropoff_latitude"], values["dropoff_longitude"])
        if not pcity or not dcity:
            raise ValueError("Choose pickup and dropoff points inside Hyderabad or Visakhapatnam.")
        if pcity != dcity:
            raise ValueError("Choose pickup and dropoff points in the same city.")
        ride_time = body.get("datetime") or datetime.now().astimezone().isoformat(timespec="minutes")
        f = trip_features(*[values[k] for k in required], passengers, ride_time)
        fare, linear, low, high, estimate_type = predict(f)
        distance = f["distance_km"]
        response = {"fare": round(fare, 2), "linear_fare": round(linear, 2),
                    "low": round(low, 2), "high": round(high, 2),
                    "distance_km": round(distance, 2), "distance_mi": round(distance * .621371, 2),
                    "per_km": round(fare / distance, 2) if distance else 0,
                    "estimate_type": estimate_type,
                    "features": {"hour": f["hour"], "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][f["weekday"]]},
                    "explanation": "Historical-data model" if estimate_type == "trained model" else "Demo estimate: train with uber.csv for model predictions."}
        conn = db()
        conn.execute("INSERT INTO predictions (created,pickup_name,drop_name,pickup_lat,pickup_lon,drop_lat,drop_lon,distance_km,passengers,ride_time,rf_fare,lr_fare,estimate_type) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"), body.get("pickup_name"), body.get("dropoff_name"),
                      values["pickup_latitude"], values["pickup_longitude"], values["dropoff_latitude"], values["dropoff_longitude"],
                      distance, passengers, ride_time.replace("T", " "), fare, linear, estimate_type))
        conn.commit(); conn.close()
        return jsonify(response)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify(error=str(exc) or "Enter valid trip details."), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction service could not load the model."), 500


@app.post("/api/hourly")
def api_hourly():
    body = request.get_json(silent=True) or {}
    try:
        base = api_hourly_features(body)
        hours = list(range(24))
        fares = []
        for hour in hours:
            f = dict(base); f["hour"] = hour
            fares.append(round(predict(f)[0], 2))
        return jsonify(hours=hours, fares=fares)
    except Exception as exc:
        return jsonify(error=str(exc)), 400


def api_hourly_features(body):
    return trip_features(body["pickup_latitude"], body["pickup_longitude"], body["dropoff_latitude"],
                         body["dropoff_longitude"], int(body.get("passenger_count", 1)), body["datetime"])


@app.get("/api/history")
def api_history():
    conn = db(); rows = [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 100")]; conn.close()
    return jsonify(rows)


@app.delete("/api/history")
def clear_history():
    conn = db(); conn.execute("DELETE FROM predictions"); conn.commit(); conn.close()
    return jsonify(ok=True)


@app.delete("/api/history/<int:prediction_id>")
def delete_history(prediction_id):
    conn = db(); conn.execute("DELETE FROM predictions WHERE id=?", (prediction_id,)); conn.commit(); conn.close()
    return jsonify(ok=True)


@app.get("/api/stats")
def api_stats():
    conn = db(); rows = [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 500")]; conn.close()
    if not rows:
        return jsonify(total_rides=0, avg_fare=0, median_fare=0, avg_distance=0,
                       note="Insights are based on estimates saved in this browser instance.")
    fares = [r["rf_fare"] for r in rows]; distances = [r["distance_km"] for r in rows]
    return jsonify(total_rides=len(rows), avg_fare=round(float(np.mean(fares)), 2),
                   median_fare=round(float(np.median(fares)), 2), avg_distance=round(float(np.mean(distances)), 2),
                   note="Insights summarize saved predictions, not the original training dataset.")


@app.get("/api/places")
def api_places():
    return jsonify({name: list(coord) for name, coord in PLACES.items()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
