"""Rule-based recommendation engine. Every message is derived from dataset values."""
from __future__ import annotations

import pandas as pd

from src.waste_analysis import by_item, waste_pct

HIGH_WASTE_PCT = 15.0      # item flagged above this waste %
RELATIVE_FACTOR = 1.3      # or above 1.3x overall waste %
RECENT_DAYS = 14


def _alert(level: str, title: str, msg: str, item: str | None = None) -> dict:
    return {"level": level, "title": title, "message": msg, "item": item}


def dataset_alerts(df: pd.DataFrame, limit: int = 8) -> list[dict]:
    alerts = []
    overall = waste_pct(df["quantity_prepared"].sum(), df["leftover_quantity"].sum())
    items = by_item(df)
    for _, r in items.iterrows():
        if r["waste_pct"] > max(HIGH_WASTE_PCT, overall * RELATIVE_FACTOR):
            alerts.append(_alert("danger", f"Food waste alert: {r['food_item']}",
                                 f"{r['waste_pct']:.1f}% of prepared {r['food_item']} was left over "
                                 f"(overall: {overall:.1f}%). Review preparation quantity for this item.",
                                 r["food_item"]))

    end = df["date"].max()
    recent = df[df["date"] > end - pd.Timedelta(days=RECENT_DAYS)]
    prior = df[(df["date"] <= end - pd.Timedelta(days=RECENT_DAYS)) &
               (df["date"] > end - pd.Timedelta(days=RECENT_DAYS * 5))]
    for item, g in recent.groupby("food_item"):
        last = g.sort_values("date").tail(5)
        if len(last) >= 3 and (last["leftover_quantity"] / last["quantity_prepared"].clip(lower=1) > 0.20).all():
            alerts.append(_alert("warn", f"Excess preparation: {item}",
                                 f"Leftover exceeded 20% in each of the last {len(last)} servings of {item}. "
                                 "Consider reducing the next batch.", item))
        p = prior[prior["food_item"] == item]
        if len(p) >= 5 and len(g) >= 3:
            r_avg, p_avg = g["quantity_sold"].mean(), p["quantity_sold"].mean()
            if p_avg > 0 and r_avg > 1.2 * p_avg:
                alerts.append(_alert("info", f"Rising demand: {item}",
                                     f"Average sales in the last {RECENT_DAYS} days ({r_avg:.0f}) are "
                                     f"{100*(r_avg/p_avg-1):.0f}% above the previous 8 weeks ({p_avg:.0f}).", item))
        sold_out = (g["leftover_quantity"] == 0).mean()
        if len(g) >= 4 and sold_out >= 0.5:
            alerts.append(_alert("info", f"Frequent sell-outs: {item}",
                                 f"{item} sold out on {sold_out:.0%} of recent serving days - demand may be "
                                 "higher than recorded sales.", item))
    if not alerts:
        alerts.append(_alert("ok", "All systems nominal",
                             f"No item exceeds the waste thresholds. Overall waste is {overall:.1f}%."))
    order = {"danger": 0, "warn": 1, "info": 2, "ok": 3}
    return sorted(alerts, key=lambda a: order[a["level"]])[:limit]


def prediction_advice(pred: float, item_hist: pd.DataFrame, planned: float | None = None) -> list[dict]:
    out = []
    if item_hist.empty:
        return [_alert("info", "No history", "No historical records for this item; use the prediction cautiously.")]
    avg = item_hist["quantity_sold"].mean()
    w = waste_pct(item_hist["quantity_prepared"].sum(), item_hist["leftover_quantity"].sum())
    if pred > 1.15 * avg:
        out.append(_alert("warn", "High demand expected",
                          f"Predicted {pred:.0f} vs historical average {avg:.0f} sold per serving day. "
                          "Consider increasing preparation."))
    elif pred < 0.85 * avg:
        out.append(_alert("info", "Lower demand expected",
                          f"Predicted {pred:.0f} vs historical average {avg:.0f}. Prepare a smaller batch."))
    else:
        out.append(_alert("ok", "Normal demand", f"Predicted {pred:.0f}, close to the historical average of {avg:.0f}."))
    if w > HIGH_WASTE_PCT:
        out.append(_alert("danger", "Historically high waste item",
                          f"This item averaged {w:.1f}% waste. Avoid over-preparing beyond the recommendation."))
    if planned is not None and planned > 0 and planned > pred * 1.25:
        out.append(_alert("warn", "Excess preparation detected",
                          f"Planned quantity {planned:.0f} is {100*(planned/pred-1) if pred else 0:.0f}% above predicted "
                          "demand. Consider reducing the batch."))
    return out
