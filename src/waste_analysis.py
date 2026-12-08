"""Food-waste analytics computed from recorded data."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def waste_pct(prepared: float, leftover: float) -> float:
    return float(100 * leftover / prepared) if prepared else 0.0


def summary_kpis(df: pd.DataFrame) -> dict:
    p, s, l = (float(df[c].sum()) for c in ("quantity_prepared", "quantity_sold", "leftover_quantity"))
    return {"prepared": p, "sold": s, "leftover": l, "waste_pct": waste_pct(p, l),
            "sell_through_pct": float(100 * s / p) if p else 0.0,
            "days": int(df["date"].nunique()), "items": int(df["food_item"].nunique())}


def by_item(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("food_item").agg(prepared=("quantity_prepared", "sum"), sold=("quantity_sold", "sum"),
                                    leftover=("leftover_quantity", "sum"), days=("date", "nunique"),
                                    category=("category", "first")).reset_index()
    g["waste_pct"] = 100 * g["leftover"] / g["prepared"].replace(0, np.nan)
    g["avg_daily_sold"] = g["sold"] / g["days"]
    return g.fillna({"waste_pct": 0}).sort_values("leftover", ascending=False)


def trend(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """freq: 'D' daily, 'W' weekly, 'M' monthly."""
    rule = {"D": "D", "W": "W-MON", "M": "MS"}[freq]
    t = (df.set_index("date")[["quantity_prepared", "quantity_sold", "leftover_quantity"]]
         .resample(rule, label="left", closed="left").sum())
    t = t[t["quantity_prepared"] > 0].reset_index()
    t["waste_pct"] = 100 * t["leftover_quantity"] / t["quantity_prepared"]
    return t


def by_weekday(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    g = df.groupby("day_of_week")[["quantity_prepared", "quantity_sold", "leftover_quantity"]].sum()
    g = g.reindex([d for d in order if d in g.index]).reset_index()
    g["waste_pct"] = 100 * g["leftover_quantity"] / g["quantity_prepared"]
    return g


def backtest_savings(test_records: list[dict], buffer_pct: float) -> dict:
    """Estimate (not measured) leftover if staff had prepared model-recommended quantities
    during the held-out test period. Actual sales are capped by what was prepared, so the
    shortfall figure is a lower bound."""
    t = pd.DataFrame(test_records)
    if t.empty:
        return {}
    rec = np.ceil(t["predicted"].clip(lower=0) * (1 + buffer_pct / 100))
    sim_left = (rec - t["actual"]).clip(lower=0)
    shortfall = (t["actual"] - rec).clip(lower=0)
    hist_left = float(t["leftover_quantity"].sum())
    hist_prep = float(t["quantity_prepared"].sum())
    sim_left_sum = float(sim_left.sum())
    return {
        "period": f"{t['date'].min()} to {t['date'].max()}", "records": int(len(t)),
        "historical_leftover": hist_left, "historical_prepared": hist_prep,
        "historical_waste_pct": waste_pct(hist_prep, hist_left),
        "model_prepared": float(rec.sum()), "model_leftover": sim_left_sum,
        "model_waste_pct": waste_pct(float(rec.sum()), sim_left_sum),
        "estimated_food_saved": hist_left - sim_left_sum,
        "reduction_pct": float(100 * (hist_left - sim_left_sum) / hist_left) if hist_left else 0.0,
        "shortfall_units": float(shortfall.sum()),
        "shortfall_rate_pct": float(100 * (shortfall > 0).mean()),
    }


def fmt_int(x: float) -> str:
    return f"{int(round(x)):,}" if x is not None and not (isinstance(x, float) and math.isnan(x)) else "—"
