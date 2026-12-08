"""Train, evaluate and persist the Random Forest demand pipeline."""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src import DATA_PATH, META_PATH, MODEL_PATH
from src.preprocessing import (CAT_FEATURES, FEATURES, NUM_FEATURES, TARGET,
                               add_model_features, build_preprocessor, file_hash, load_dataset)

TEST_FRACTION = 0.2


def chronological_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    """Split by date: the last `test_fraction` of distinct dates form the test set."""
    dates = np.sort(df["date"].unique())
    cutoff = dates[int(len(dates) * (1 - test_fraction))]
    return df[df["date"] < cutoff].copy(), df[df["date"] >= cutoff].copy(), pd.Timestamp(cutoff)


def _aggregate_importance(pipe: Pipeline) -> dict:
    names = pipe.named_steps["prep"].get_feature_names_out()
    imps = pipe.named_steps["model"].feature_importances_
    agg = {f: 0.0 for f in FEATURES}
    for n, v in zip(names, imps):
        kind, rest = n.split("__", 1)
        if kind == "num":
            agg[rest] += float(v)
        else:  # longest original categorical name that prefixes the encoded name
            match = max((c for c in CAT_FEATURES if rest.startswith(c + "_")), key=len)
            agg[match] += float(v)
    return dict(sorted(agg.items(), key=lambda kv: -kv[1]))


def make_pipeline(seed: int = 42) -> Pipeline:
    model = RandomForestRegressor(n_estimators=200, max_depth=18, min_samples_leaf=2,
                                  random_state=seed, n_jobs=-1)
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def train(data_path=DATA_PATH, model_path=MODEL_PATH, meta_path=META_PATH) -> dict:
    df = add_model_features(load_dataset(data_path))
    train_df, test_df, cutoff = chronological_split(df)

    pipe = make_pipeline()
    pipe.fit(train_df[FEATURES], train_df[TARGET])
    pred = pipe.predict(test_df[FEATURES])
    y = test_df[TARGET].to_numpy(dtype=float)

    # naive baseline for honest comparison: "sell what we sold last time"
    naive = test_df["previous_day_sales"].fillna(train_df[TARGET].median()).to_numpy(dtype=float)

    metrics = {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
        "baseline_MAE": float(mean_absolute_error(y, naive)),
        "baseline_RMSE": float(np.sqrt(mean_squared_error(y, naive))),
        "baseline_R2": float(r2_score(y, naive)),
        "MAPE_%": float(np.mean(np.abs(y - pred) / np.maximum(y, 1)) * 100),
    }
    residual_sd = {item: float(np.std(y[m] - pred[m])) for item in test_df["food_item"].unique()
                   for m in [test_df["food_item"].to_numpy() == item]}

    test_records = pd.DataFrame({
        "date": test_df["date"].dt.strftime("%Y-%m-%d"), "food_item": test_df["food_item"],
        "actual": y, "predicted": np.round(pred, 2),
        "quantity_prepared": test_df["quantity_prepared"], "leftover_quantity": test_df["leftover_quantity"],
    }).to_dict(orient="records")

    meta = {
        "model_type": "RandomForestRegressor (scikit-learn Pipeline: imputation + one-hot encoding)",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_hash": file_hash(data_path),
        "dataset_rows": int(len(df)), "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
        "train_period": [str(train_df["date"].min().date()), str(train_df["date"].max().date())],
        "test_period": [str(cutoff.date()), str(test_df["date"].max().date())],
        "features": FEATURES, "numeric_features": NUM_FEATURES, "categorical_features": CAT_FEATURES,
        "hyperparameters": {k: v for k, v in pipe.named_steps["model"].get_params().items()
                            if k in ("n_estimators", "max_depth", "min_samples_leaf", "random_state")},
        "metrics": metrics, "feature_importance": _aggregate_importance(pipe),
        "residual_sd_by_item": residual_sd, "test_predictions": test_records,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path, compress=3)
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    m = train()
    print(json.dumps({k: m[k] for k in ("dataset_rows", "train_rows", "test_rows", "metrics")}, indent=2))
