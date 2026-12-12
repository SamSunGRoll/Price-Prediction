# FareSense · Uber fare prediction project

A Flask and vanilla JavaScript application based on the supplied fare-prediction report, example model code, and the linked reference website. It includes a trip estimator, map point selection, model comparison, saved prediction history, and a small activity dashboard.

## Project layout

```text
frontend/                 Responsive pages and browser-side interactions
backend/app.py            Flask API, model loading, and SQLite prediction history
model/features.py         Shared distance and time feature engineering
model/train.py            Dataset cleaning, training, evaluation, and model export
model/artifacts/          Generated models and metrics (model files are git-ignored)
```

## Tools and versions

In simple terms, the frontend is the part you see in the browser, the backend handles requests, and the model code learns from trip data.

| Part | Tool | Version used or allowed |
|---|---|---|
| Frontend | HTML, CSS, and JavaScript | Browser standards; no frontend framework or package install |
| Map | Leaflet | 1.9.4 (loaded from a CDN) |
| Backend | Python | Python 3.12 or newer recommended |
| Backend web framework | Flask | 3.x (`>=3.0, <4.0`) |
| Prediction history | SQLite | Included with Python; no separate database package or server |
| Data preparation | pandas | `>=2.1, <4.0` |
| Number calculations | NumPy | `>=1.26, <3.0` |
| Machine learning | scikit-learn | `>=1.4, <2.0` |
| Saving/loading models | joblib | `>=1.3, <2.0` |

The Python package ranges in this table match `requirements.txt`. They describe which versions pip may install; this repository does not yet have a locked list of the exact versions installed on a machine. The map tiles come from OpenStreetMap, and the map library and font are loaded from external websites.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python backend/app.py
```

Open <http://127.0.0.1:5000>. The map tiles and font are served by their public providers, so those visual elements need an internet connection. Place a compatible `uber.csv` at the project root to train the models.

## Train the models

```bash
python model/train.py
# Or provide a dataset path and a different tree count:
python model/train.py /path/to/uber.csv --trees 100
```

The CSV must contain `fare_amount`, `pickup_datetime`, `pickup_longitude`, `pickup_latitude`, `dropoff_longitude`, and `dropoff_latitude`; `passenger_count` is optional and defaults to 1. Cleaning removes duplicates, invalid or missing values, invalid coordinates, zero or implausible distances, fares outside 0.5–500, and passenger counts outside 1–6. The script uses a reproducible 80/20 split (`random_state=42`), trains Linear Regression and Random Forest on the same explicit feature list, and writes MAE, RMSE, and R² results to `model/artifacts/metrics.json`.

Feature columns, in model order: pickup longitude and latitude, dropoff longitude and latitude, Haversine distance in kilometres, pickup hour, weekday, month, and passenger count. Training and API prediction import the same feature builder.

The report's example did not specify `feature_columns` or provide its training dataset/model artifact. The report's recorded scores (Linear Regression R² ≈ 0.728; Random Forest R² ≈ 0.795) are presented as historical claims only; this repository does not claim to reproduce them. Fare units at inference follow `fare_amount` in the training CSV. For rupee estimates, use suitable rupee-labelled training data.

Before a model has been trained, the prediction screen remains usable with a clearly labelled **demo rate-card fallback**. It is a fixed illustrative formula, not a machine-learning output. The fallback is intended for checking the application flow. Once both saved models exist, the API uses the trained models. Health state is available at `/health`.

## Storage

SQLite is only used for prediction history. The app creates `backend/instance/history.sqlite3` on first use; that directory is git-ignored. No separate database server is required. The training dataset, model binaries, and locally generated history are also excluded from Git. Add the actual data source and applicable dataset licence before sharing or deploying a dataset.

## API

- `POST /api/predict` — estimate both models/fallback, return distance and feature details, and save the result.
- `POST /api/hourly` — estimate a trip at each hour of the day.
- `GET /api/places` — supported named pickup/dropoff locations.
- `GET /api/history`, `DELETE /api/history`, `DELETE /api/history/<id>` — local prediction history.
- `GET /api/stats` — summary of saved estimates (not training-data statistics).
- `GET /health` — app and model readiness.

## Limitations

Distance is straight-line Haversine distance, not road distance. Traffic, tolls, route choice, surge and current Uber fare rules are not modeled. The city interface is limited to Hyderabad and Visakhapatnam, and estimates are educational approximations rather than official Uber quotations. A model trained on a different city, currency, or fare distribution may produce unsuitable estimates.
