"""Synthetic but realistic Indian college-canteen sales generator.

Rules enforced:
  * quantity_sold <= quantity_prepared, leftover = prepared - sold, no negatives
  * previous_day_sales / previous_week_sales are computed only from rows
    strictly BEFORE the current date (no future leakage)
  * canteen closed on Sundays; reduced menu on holidays
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import DATA_PATH

# name: (category, purchases per present student, serving days [0=Mon..5=Sat])
MENU = {
    "Idli":            ("Breakfast",   0.085, [0, 1, 2, 3, 4, 5]),
    "Dosa":            ("Breakfast",   0.075, [0, 1, 2, 3, 4, 5]),
    "Veg Meals":       ("Main Course", 0.120, [0, 1, 2, 3, 4, 5]),
    "Chicken Biryani": ("Main Course", 0.095, [0, 2, 4, 5]),
    "Veg Biryani":     ("Main Course", 0.055, [1, 3, 5]),
    "Fried Rice":      ("Main Course", 0.060, [1, 3, 5]),
    "Chapati":         ("Main Course", 0.070, [0, 1, 2, 3, 4, 5]),
    "Parotta":         ("Main Course", 0.065, [0, 2, 4]),
    "Samosa":          ("Snacks",      0.080, [0, 1, 2, 3, 4, 5]),
    "Sandwich":        ("Snacks",      0.050, [0, 1, 2, 3, 4]),
    "Tea":             ("Beverages",   0.160, [0, 1, 2, 3, 4, 5]),
    "Coffee":          ("Beverages",   0.120, [0, 1, 2, 3, 4, 5]),
}
HOLIDAY_MENU = {"Idli", "Dosa", "Veg Meals", "Tea", "Coffee", "Samosa"}
CATEGORY_MAP = {k: v[0] for k, v in MENU.items()}
WEATHERS = ["Sunny", "Cloudy", "Rainy", "Hot"]
EVENTS = ["Tech Fest", "Cultural Fest", "Sports Day", "Exam Week", "Placement Drive"]

# Weather probabilities by month (South-Indian pattern: summer Mar-May, monsoons Jun-Nov)
WEATHER_P = {
    1: [.55, .35, .05, .05], 2: [.55, .30, .05, .10], 3: [.35, .15, .05, .45],
    4: [.25, .10, .05, .60], 5: [.25, .10, .10, .55], 6: [.25, .30, .35, .10],
    7: [.20, .35, .40, .05], 8: [.20, .35, .40, .05], 9: [.25, .35, .35, .05],
    10: [.25, .30, .45, .00], 11: [.20, .30, .50, .00], 12: [.45, .40, .15, .00],
}
WEATHER_ITEM_EFFECT = {  # (weather, category or item) -> multiplier
    ("Rainy", "Tea"): 1.30, ("Rainy", "Coffee"): 1.25, ("Rainy", "Samosa"): 1.30,
    ("Hot", "Tea"): 0.80, ("Hot", "Coffee"): 0.80, ("Hot", "Sandwich"): 1.15,
    ("Hot", "Chicken Biryani"): 0.90, ("Cloudy", "Tea"): 1.08,
}
EVENT_EFFECT = {"Tech Fest": 1.35, "Cultural Fest": 1.45, "Sports Day": 1.20,
                "Exam Week": 0.85, "Placement Drive": 1.10}
POPULARITY_DRIFT = {"Chicken Biryani": 0.10, "Sandwich": 0.15, "Veg Biryani": -0.10}

REQUIRED_COLUMNS = ["date", "food_item", "attendance", "quantity_prepared", "quantity_sold"]
ALL_COLUMNS = ["date", "day_of_week", "food_item", "category", "attendance",
               "previous_day_sales", "previous_week_sales", "quantity_prepared",
               "quantity_sold", "leftover_quantity", "weather", "is_holiday", "special_event"]


def _holidays(start: pd.Timestamp, end: pd.Timestamp) -> set:
    fixed = ["01-01", "01-14", "01-15", "01-26", "03-14", "03-31", "04-14", "04-18",
             "05-01", "08-15", "08-27", "10-02", "10-20", "10-21", "11-05", "12-25"]
    days = set()
    for y in range(start.year, end.year + 1):
        days |= {pd.Timestamp(f"{y}-{md}") for md in fixed}
        # semester break: mid-May to early June
        days |= set(pd.date_range(f"{y}-05-17", f"{y}-06-08"))
        # winter break
        days |= set(pd.date_range(f"{y}-12-24", f"{y}-12-31"))
    return {d for d in days if start <= d <= end}


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Leak-free lag features per item, using only strictly earlier dates.

    previous_day_sales  = quantity sold on the item's most recent earlier serving day
    previous_week_sales = mean daily quantity sold over the 7 calendar days before the date
    """
    df = df.sort_values(["food_item", "date"]).copy()
    out = []
    for _, g in df.groupby("food_item", sort=False):
        g = g.copy()
        g["previous_day_sales"] = g["quantity_sold"].shift(1)
        s = g.set_index("date")["quantity_sold"]
        # closed='left' excludes the current day -> no leakage
        roll = s.rolling("7D", closed="left").mean()
        g["previous_week_sales"] = roll.values
        out.append(g)
    res = pd.concat(out).sort_values(["date", "food_item"]).reset_index(drop=True)
    res["previous_week_sales"] = res["previous_week_sales"].round(1)
    return res


def generate_dataset(seed: int = 42, start: str = "2025-12-01", days: int = 365) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)
    dates = pd.date_range(start_ts, periods=days, freq="D")
    holidays = _holidays(dates[0], dates[-1])

    # random special events (multi-day blocks), never on Sundays
    event_on: dict = {}
    for _ in range(9):
        d0 = dates[rng.integers(0, len(dates) - 5)]
        ev = EVENTS[rng.integers(0, len(EVENTS))]
        length = 5 if ev == "Exam Week" else int(rng.integers(1, 3))
        for k in range(length):
            event_on[d0 + pd.Timedelta(days=k)] = ev

    rows = []
    sales_hist: dict[str, list] = {i: [] for i in MENU}
    for d in dates:
        dow = d.dayofweek
        if dow == 6:
            continue  # closed Sunday
        is_hol = d in holidays
        event = "No Event" if is_hol else event_on.get(d, "No Event")
        weather = rng.choice(WEATHERS, p=WEATHER_P[d.month])

        base_att = 1350 if dow < 5 else 650
        season = 1 + 0.06 * np.sin(2 * np.pi * (d.dayofyear - 30) / 365)
        att = base_att * season * rng.normal(1, 0.06)
        if is_hol:
            att *= rng.uniform(0.10, 0.20)
        if weather == "Rainy":
            att *= 0.92
        if event in ("Tech Fest", "Cultural Fest"):
            att *= 1.12
        att = int(max(40, round(att)))

        progress = (d - start_ts).days / max(days, 1)
        for item, (cat, rate, serve_days) in MENU.items():
            if dow not in serve_days or (is_hol and item not in HOLIDAY_MENU):
                continue
            mult = 1 + POPULARITY_DRIFT.get(item, 0) * progress
            mult *= WEATHER_ITEM_EFFECT.get((weather, item), 1.0)
            mult *= EVENT_EFFECT.get(event, 1.0)
            if dow == 0 and cat == "Breakfast":
                mult *= 1.08  # Monday breakfast rush
            if dow == 5 and item == "Chicken Biryani":
                mult *= 1.15  # Saturday biryani special
            demand = max(0.0, att * rate * mult * rng.normal(1, 0.10))

            # staff estimate (imperfect, based only on past info) -> prepared quantity
            hist = sales_hist[item][-6:]
            ref = np.mean(hist) if hist else base_att * rate
            if is_hol:
                ref *= rng.uniform(0.25, 0.45)  # staff guess for low turnout
            prepared = ref * rng.uniform(1.05, 1.40) + rng.normal(0, 3)
            if event != "No Event":
                prepared *= rng.uniform(0.95, 1.25)
            prepared = int(max(5, round(prepared)))
            sold = int(min(prepared, round(demand)))
            sales_hist[item].append(sold)
            rows.append({
                "date": d, "day_of_week": d.day_name(), "food_item": item, "category": cat,
                "attendance": att, "quantity_prepared": prepared, "quantity_sold": sold,
                "leftover_quantity": prepared - sold, "weather": weather,
                "is_holiday": int(is_hol), "special_event": event,
            })

    df = add_history_features(pd.DataFrame(rows))
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df[ALL_COLUMNS]


def save_dataset(df: pd.DataFrame, path=DATA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    data = generate_dataset()
    save_dataset(data)
    print(f"Generated {len(data)} rows -> {DATA_PATH}")
