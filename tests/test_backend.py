"""Backend tests. Run:  python tests/test_backend.py   (or pytest)"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import DATA_PATH, META_PATH, MODEL_PATH
from src.data_generator import generate_dataset
from src.prediction import (build_feature_row, estimate_waste, load_model, next_service_day,
                            predict_day, predict_with_interval, recommended_preparation)
from src.preprocessing import load_dataset, validate_dataset
from src.recommendations import dataset_alerts, prediction_advice
from src.train_model import chronological_split, train
from src.waste_analysis import backtest_savings, by_item, summary_kpis, trend, waste_pct


def test_dataset_constraints():
    d = generate_dataset()
    assert 1500 <= len(d) <= 3500
    assert (d.quantity_sold <= d.quantity_prepared).all()
    assert (d.leftover_quantity == d.quantity_prepared - d.quantity_sold).all()
    assert (d.select_dtypes("number").fillna(0) >= 0).all().all()
    pd.to_datetime(d["date"])
    assert d["food_item"].nunique() == 12


def test_no_leakage_in_lags():
    d = generate_dataset()
    d["date"] = pd.to_datetime(d["date"])
    for item, g in d.groupby("food_item"):
        g = g.sort_values("date").reset_index(drop=True)
        assert g["previous_day_sales"].iloc[1:].equals(g["quantity_sold"].shift(1).iloc[1:])
        i = 20
        win = g[(g.date < g.date[i]) & (g.date >= g.date[i] - pd.Timedelta(days=7))]
        if len(win):
            assert abs(win.quantity_sold.mean() - g.previous_week_sales[i]) < 0.06
        else:
            assert pd.isna(g.previous_week_sales[i])


def test_chronological_split():
    df = load_dataset()
    tr, te, cut = chronological_split(df)
    assert tr["date"].max() < te["date"].min()


def test_train_save_load_predict():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        meta = train(DATA_PATH, t / "m.pkl", t / "m.json")
        pipe, m2 = load_model(t / "m.pkl", t / "m.json")
        assert m2["metrics"]["R2"] == meta["metrics"]["R2"]
        h = load_dataset()
        X, _ = build_feature_row(h, "Tea", next_service_day(h), 1300, False, "No Event", "Rainy")
        out = predict_with_interval(pipe, X)
        assert out["p10"][0] <= out["prediction"][0] * 1.5 and out["prediction"][0] > 0
        assert out["p10"][0] <= out["p90"][0]
        day = predict_day(pipe, h, next_service_day(h), 1300, False, "No Event", "Sunny")
        assert len(day) == 12


def test_saved_model_matches_meta():
    pipe, meta = load_model()
    t = pd.DataFrame(meta["test_predictions"])
    assert abs(np.mean(np.abs(t.actual - t.predicted)) - meta["metrics"]["MAE"]) < 0.05


def test_prediction_responds_to_inputs():
    pipe, _ = load_model()
    h = load_dataset()
    d = next_service_day(h)
    lo = predict_with_interval(pipe, build_feature_row(h, "Veg Meals", d, 600, False, "No Event", "Sunny")[0])
    hi = predict_with_interval(pipe, build_feature_row(h, "Veg Meals", d, 1600, False, "No Event", "Sunny")[0])
    assert hi["prediction"][0] > lo["prediction"][0]


def test_waste_math():
    assert recommended_preparation(100, 10) == 110
    e = estimate_waste(120, 100, 90, 110)
    assert e["expected_leftover"] == 20 and abs(e["expected_waste_pct"] - 100 * 20 / 120) < 1e-9
    assert estimate_waste(80, 100, 90, 110)["expected_shortfall"] == 20
    assert waste_pct(200, 30) == 15 and waste_pct(0, 0) == 0
    df = load_dataset()
    k = summary_kpis(df)
    assert k["prepared"] == k["sold"] + k["leftover"]
    assert abs(by_item(df)["leftover"].sum() - k["leftover"]) < 1e-6
    for f in "DWM":
        assert trend(df, f)["leftover_quantity"].sum() == k["leftover"]
    _, meta = load_model()
    bt = backtest_savings(meta["test_predictions"], 10)
    assert bt["model_leftover"] >= 0 and bt["records"] == meta["test_rows"]


def test_csv_validation():
    errs, _, c = validate_dataset(pd.DataFrame({"date": ["2025-01-01"], "food_item": ["Tea"]}))
    assert c is None and "Missing required column" in errs[0] and "attendance" in errs[0]
    d = generate_dataset()[["date", "food_item", "attendance", "quantity_prepared", "quantity_sold"]].copy()
    errs, w, c = validate_dataset(d)
    assert not errs and c is not None and len(c) == len(d)       # minimal CSV works, lags derived
    bad = d.copy()
    bad.loc[0, "quantity_sold"] = bad.loc[0, "quantity_prepared"] + 50
    bad.loc[1, "date"] = "not-a-date"
    bad.loc[2, "quantity_prepared"] = -5
    errs, w, c = validate_dataset(bad)
    assert not errs and (c["quantity_sold"] <= c["quantity_prepared"]).all() and len(w) >= 3
    errs, _, c = validate_dataset(d.head(20))
    assert c is None and errs


def test_uploaded_data_trains():
    d = generate_dataset(seed=7)[["date", "food_item", "attendance", "quantity_prepared", "quantity_sold"]]
    _, _, clean = validate_dataset(d)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        clean.to_csv(t / "d.csv", index=False)
        m = train(t / "d.csv", t / "m.pkl", t / "m.json")
        assert m["metrics"]["R2"] > 0.5


def test_recommendations():
    df = load_dataset()
    al = dataset_alerts(df)
    assert al and all({"level", "title", "message"} <= a.keys() for a in al)
    adv = prediction_advice(10_000, df[df.food_item == "Tea"], 20_000)
    assert any("High demand" in a["title"] for a in adv)


if __name__ == "__main__":
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                f(); print("PASS", n)
            except Exception as e:  # noqa
                fails += 1; print("FAIL", n, repr(e))
    sys.exit(1 if fails else 0)
