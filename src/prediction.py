"""Load the saved pipeline and make demand predictions (+ calculation-based waste estimate)."""
from __future__ import annotations

import json
import math

import joblib
import numpy as np
import pandas as pd

from src import DATA_PATH, META_PATH, MODEL_PATH
from src.data_generator import CATEGORY_MAP
from src.preprocessing import FEATURES, add_model_features, file_hash
from src.train_model import train


def model_is_stale(data_path=DATA_PATH, model_path=MODEL_PATH, meta_path=META_PATH) -> bool:
    if not (model_path.exists() and meta_path.exists()):
        return True
    try:
        return json.loads(meta_path.read_text()).get("data_hash") != file_hash(data_path)
    except (json.JSONDecodeError, OSError):
        return True


def ensure_model(data_path=DATA_PATH, model_path=MODEL_PATH, meta_path=META_PATH) -> bool:
    """Retrain if model is missing or the dataset changed. Returns True if retrained."""
    if model_is_stale(data_path, model_path, meta_path):
        train(data_path, model_path, meta_path)
        return True
    return False


def load_model(model_path=MODEL_PATH, meta_path=META_PATH):
    return joblib.load(model_path), json.loads(meta_path.read_text())


def build_feature_row(history: pd.DataFrame, item: str, date, attendance: float,
                      is_holiday: bool, special_event: str, weather: str) -> tuple[pd.DataFrame, dict]:
    """Build one model input row using only history strictly before `date`."""
    date = pd.Timestamp(date)
    h = history[(history["food_item"] == item) & (history["date"] < date)].sort_values("date")
    prev_day = float(h["quantity_sold"].iloc[-1]) if len(h) else np.nan
    week = h[h["date"] >= date - pd.Timedelta(days=7)]
    prev_week = float(week["quantity_sold"].mean()) if len(week) else np.nan
    note = {}
    if len(week) == 0 and len(h):
        # date lies beyond the data: fall back to the latest available week of history
        last7 = h[h["date"] >= h["date"].max() - pd.Timedelta(days=6)]
        prev_week = float(last7["quantity_sold"].mean())
        note["lag_source"] = (f"No sales recorded in the 7 days before {date.date()}; "
                              f"lag features use the latest history (up to {h['date'].max().date()}).")
    cat = h["category"].iloc[-1] if len(h) else CATEGORY_MAP.get(item, "Other")
    row = pd.DataFrame([{
        "date": date, "food_item": item, "category": cat, "attendance": float(attendance),
        "previous_day_sales": prev_day, "previous_week_sales": prev_week, "weather": weather,
        "is_holiday": int(bool(is_holiday)), "special_event": special_event or "No Event",
    }])
    note.update({"previous_day_sales": prev_day, "previous_week_sales": prev_week, "category": cat})
    return add_model_features(row), note


def predict_with_interval(pipe, X: pd.DataFrame) -> dict:
    """Point prediction + spread of the individual trees (10th-90th percentile)."""
    point = pipe.predict(X[FEATURES])
    Xt = pipe.named_steps["prep"].transform(X[FEATURES])
    trees = np.stack([t.predict(Xt) for t in pipe.named_steps["model"].estimators_])
    return {"prediction": np.maximum(point, 0),
            "p10": np.maximum(np.percentile(trees, 10, axis=0), 0),
            "p90": np.maximum(np.percentile(trees, 90, axis=0), 0)}


def recommended_preparation(pred: float, buffer_pct: float) -> int:
    return int(math.ceil(round(max(pred, 0) * (1 + buffer_pct / 100.0), 6)))


def estimate_waste(planned: float, pred: float, p10: float, p90: float) -> dict:
    """Calculation-based leftover estimate (NOT a trained model).

    expected leftover = max(0, planned - predicted demand); range uses the tree interval.
    A shortfall is reported when predicted demand exceeds the planned quantity.
    """
    exp = max(0.0, planned - pred)
    return {"expected_leftover": exp,
            "leftover_low": max(0.0, planned - p90), "leftover_high": max(0.0, planned - p10),
            "expected_waste_pct": 100 * exp / planned if planned > 0 else 0.0,
            "expected_shortfall": max(0.0, pred - planned)}


def predict_day(pipe, history: pd.DataFrame, date, attendance: float, is_holiday: bool,
                special_event: str, weather: str, items: list[str] | None = None) -> pd.DataFrame:
    """Predict every item for a date (used for 'next-day demand')."""
    items = items or sorted(history["food_item"].unique())
    rows = [build_feature_row(history, i, date, attendance, is_holiday, special_event, weather)[0]
            for i in items]
    X = pd.concat(rows, ignore_index=True)
    out = predict_with_interval(pipe, X)
    return pd.DataFrame({"food_item": items, "predicted_demand": out["prediction"],
                         "p10": out["p10"], "p90": out["p90"]})


def next_service_day(history: pd.DataFrame) -> pd.Timestamp:
    """First day after the data that is a weekday the canteen has historically operated on."""
    open_days = set(history["date"].dt.dayofweek.unique())
    d = history["date"].max() + pd.Timedelta(days=1)
    while d.dayofweek not in open_days:
        d += pd.Timedelta(days=1)
    return d


def typical_context(history: pd.DataFrame, date) -> dict:
    """Reasonable defaults for a date taken from history (same weekday)."""
    date = pd.Timestamp(date)
    same = history[history["date"].dt.dayofweek == date.dayofweek]
    same = same[same["is_holiday"] == 0]
    att = same.groupby("date")["attendance"].first().tail(8).median() if len(same) else \
        history["attendance"].median()
    w = history[history["date"].dt.month == date.month]["weather"]
    weather = w.mode().iloc[0] if len(w) else history["weather"].mode().iloc[0]
    return {"attendance": int(att) if pd.notna(att) else 1000, "weather": weather}
