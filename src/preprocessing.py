"""Loading, validation, cleaning and feature engineering."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import DATA_PATH
from src.data_generator import ALL_COLUMNS, CATEGORY_MAP, REQUIRED_COLUMNS, add_history_features

NUM_FEATURES = ["attendance", "previous_day_sales", "previous_week_sales", "month",
                "day_of_month", "is_weekend", "is_holiday", "has_event"]
CAT_FEATURES = ["day_of_week", "food_item", "category", "weather", "special_event"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "quantity_sold"

FEATURE_LABELS = {
    "attendance": "Student attendance", "previous_day_sales": "Previous day sales",
    "previous_week_sales": "Previous week avg sales", "month": "Month",
    "day_of_month": "Day of month", "is_weekend": "Weekend flag", "is_holiday": "Holiday flag",
    "has_event": "Special event flag", "day_of_week": "Day of week", "food_item": "Food item",
    "category": "Category", "weather": "Weather", "special_event": "Event type",
}

_FALSE = {"", "0", "none", "no event", "no", "false", "nan", "n", "null"}
_TRUE = {"1", "yes", "true", "y"}


def file_hash(path: Path = DATA_PATH) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest() if Path(path).exists() else ""


def _norm_flag(s: pd.Series) -> pd.Series:
    v = s.astype(str).str.strip().str.lower()
    return (v.isin(_TRUE) | pd.to_numeric(s, errors="coerce").fillna(0).gt(0)).astype(int)


def _norm_event(s: pd.Series) -> pd.Series:
    v = s.fillna("No Event").astype(str).str.strip()
    low = v.str.lower()
    v = v.where(~low.isin(_FALSE), "No Event")
    return v.where(~low.isin(_TRUE), "Event")


def validate_dataset(raw: pd.DataFrame) -> tuple[list[str], list[str], pd.DataFrame | None]:
    """Return (errors, warnings, cleaned_df). cleaned_df is None when errors exist."""
    errors, warnings = [], []
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing)
                      + ". Required: " + ", ".join(REQUIRED_COLUMNS) + ".")
        return errors, warnings, None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        warnings.append(f"{bad_dates} row(s) had invalid dates and were removed.")
        df = df.dropna(subset=["date"])

    for c in ["attendance", "quantity_prepared", "quantity_sold"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    nan_q = int(df[["quantity_prepared", "quantity_sold"]].isna().any(axis=1).sum())
    if nan_q:
        warnings.append(f"{nan_q} row(s) had non-numeric/missing quantities and were removed.")
        df = df.dropna(subset=["quantity_prepared", "quantity_sold"])

    neg = int((df[["attendance", "quantity_prepared", "quantity_sold"]] < 0).any(axis=1).sum())
    if neg:
        warnings.append(f"{neg} row(s) contained negative values and were removed.")
        df = df[~(df[["attendance", "quantity_prepared", "quantity_sold"]] < 0).any(axis=1)]

    over = int((df["quantity_sold"] > df["quantity_prepared"]).sum())
    if over:
        warnings.append(f"{over} row(s) had quantity_sold > quantity_prepared; sold was capped at prepared.")
        df["quantity_sold"] = df[["quantity_sold", "quantity_prepared"]].min(axis=1)

    if "leftover_quantity" in df.columns:
        lo = pd.to_numeric(df["leftover_quantity"], errors="coerce")
        mismatch = int((lo != df["quantity_prepared"] - df["quantity_sold"]).sum())
        if mismatch:
            warnings.append(f"{mismatch} leftover value(s) did not equal prepared - sold and were recomputed.")
    df["leftover_quantity"] = df["quantity_prepared"] - df["quantity_sold"]

    df["food_item"] = df["food_item"].astype(str).str.strip()
    dups = int(df.duplicated(subset=["date", "food_item"]).sum())
    if dups:
        warnings.append(f"{dups} duplicate (date, food_item) row(s) removed (kept first).")
        df = df.drop_duplicates(subset=["date", "food_item"])

    # optional columns -> derive / default
    df["day_of_week"] = df["date"].dt.day_name()
    if "category" not in df.columns:
        df["category"] = df["food_item"].map(CATEGORY_MAP).fillna("Other")
        warnings.append("'category' not found - derived from food item names (unknown items -> 'Other').")
    df["category"] = df["category"].fillna("Other").astype(str)
    if "weather" not in df.columns:
        df["weather"] = "Unknown"
        warnings.append("'weather' not found - set to 'Unknown'.")
    df["weather"] = df["weather"].fillna("Unknown").astype(str)
    df["is_holiday"] = _norm_flag(df["is_holiday"]) if "is_holiday" in df.columns else 0
    df["special_event"] = _norm_event(df["special_event"]) if "special_event" in df.columns else "No Event"

    df = df.sort_values(["date", "food_item"])
    has_lags = {"previous_day_sales", "previous_week_sales"} <= set(df.columns)
    if not has_lags:
        warnings.append("Lag features missing - computed from history (no future data used).")
        df = add_history_features(df.drop(columns=[c for c in ["previous_day_sales", "previous_week_sales"]
                                                   if c in df.columns]))
    for c in ["previous_day_sales", "previous_week_sales"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if len(df) < 100:
        errors.append(f"Only {len(df)} valid rows after cleaning - at least 100 are needed to train a model.")
    if df["date"].nunique() < 14:
        errors.append("Dataset must span at least 14 distinct dates for a chronological train/test split.")
    if errors:
        return errors, warnings, None

    for c in ["quantity_prepared", "quantity_sold", "leftover_quantity"]:
        df[c] = df[c].round().astype(int)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return errors, warnings, df[ALL_COLUMNS].reset_index(drop=True)


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["special_event"] = df["special_event"].fillna("No Event").astype(str)
    df["weather"] = df["weather"].fillna("Unknown").astype(str)
    return df.sort_values(["date", "food_item"]).reset_index(drop=True)


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Date-derived + flag features. Only uses the row's own date -> no leakage."""
    out = df.copy()
    d = pd.to_datetime(out["date"])
    out["day_of_week"] = d.dt.day_name()
    out["month"] = d.dt.month
    out["day_of_month"] = d.dt.day
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    out["is_holiday"] = pd.to_numeric(out["is_holiday"], errors="coerce").fillna(0).astype(int)
    out["special_event"] = out["special_event"].fillna("No Event").astype(str)
    out["has_event"] = (out["special_event"] != "No Event").astype(int)
    for c in CAT_FEATURES:
        out[c] = out[c].astype(str)
    for c in NUM_FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().sum()
    return pd.DataFrame({"column": m.index, "missing": m.values,
                         "missing_%": np.round(100 * m.values / max(len(df), 1), 2)})
