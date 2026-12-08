from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import EVENTS
from src.prediction import (build_feature_row, estimate_waste, next_service_day, predict_with_interval,
                            recommended_preparation, typical_context)
from src.recommendations import prediction_advice
from src.ui import C, alert_box, chart, get_data, get_model, header, kpi, kpi_row, note, section, setup_page, style_fig
from src.preprocessing import FEATURE_LABELS

setup_page("Demand Prediction", "🤖")
header("AI Food Demand Prediction", "Forecast portions students will buy and how much to prepare.", "// MODULE 02")

df = get_data()
pipe, meta = get_model()
items = sorted(df["food_item"].unique())
weathers = sorted(df["weather"].unique())
events = ["No Event"] + sorted(set(EVENTS) | set(df["special_event"].unique()) - {"No Event"})
default_date = next_service_day(df)

with st.form("predict"):
    c1, c2, c3 = st.columns(3)
    item = c1.selectbox("Food item", items, index=items.index("Veg Meals") if "Veg Meals" in items else 0)
    date = c2.date_input("Prediction date", value=default_date.date(), min_value=df["date"].min().date())
    ctx = typical_context(df, date)
    attendance = c3.number_input("Expected student attendance", min_value=0, max_value=100000,
                                 value=int(ctx["attendance"]), step=10,
                                 help=f"Default = median attendance on recent non-holiday {pd.Timestamp(date):%A}s.")
    c4, c5, c6 = st.columns(3)
    weather = c4.selectbox("Weather", weathers, index=weathers.index(ctx["weather"]) if ctx["weather"] in weathers else 0)
    event = c5.selectbox("Special event", events)
    is_holiday = c6.toggle("Public / college holiday", value=False)
    c7, c8 = st.columns(2)
    buffer = c7.slider("Safety buffer (%)", 0, 40, int(st.session_state["buffer_pct"]),
                       help="Extra preparation on top of the prediction to avoid running out.")
    planned = c8.number_input("Planned preparation (optional, 0 = use recommendation)", min_value=0, value=0, step=5)
    submitted = st.form_submit_button("⚡ Run prediction", type="primary")

if submitted:
    if attendance <= 0:
        st.error("Attendance must be greater than zero.")
    else:
        st.session_state["buffer_pct"] = buffer
        X, info = build_feature_row(df, item, date, attendance, is_holiday, event, weather)
        out = predict_with_interval(pipe, X)
        pred, lo, hi = float(out["prediction"][0]), float(out["p10"][0]), float(out["p90"][0])
        rec = recommended_preparation(pred, buffer)
        plan = planned if planned > 0 else rec
        res = {"timestamp": datetime.now().isoformat(timespec="seconds"), "food_item": item,
               "date": str(date), "attendance": attendance, "weather": weather, "special_event": event,
               "is_holiday": int(is_holiday), "predicted_demand": round(pred, 1), "p10": round(lo, 1),
               "p90": round(hi, 1), "buffer_pct": buffer, "recommended_preparation": rec,
               "planned_preparation": plan, **{f"est_{k}": round(v, 1) for k, v in estimate_waste(plan, pred, lo, hi).items()}}
        st.session_state["last_prediction"] = {"res": res, "info": info, "X": X}
        st.session_state["prediction_log"].append(res)

last = st.session_state.get("last_prediction")
if not last:
    note("Fill in the form and press <b>Run prediction</b>. Defaults are pre-filled from historical data.")
    st.stop()

r, info, X = last["res"], last["info"], last["X"]
item = r["food_item"]
mae_item = meta["residual_sd_by_item"].get(item)
kpi_row([
    kpi("Predicted demand", f"{r['predicted_demand']:.0f}", f"{item} · {pd.Timestamp(r['date']):%a %d %b %Y}", "cyan", "🤖"),
    kpi("Recommended preparation", f"{r['recommended_preparation']}", f"prediction + {r['buffer_pct']}% buffer", "green", "⚙"),
    kpi("Model uncertainty", f"{r['p10']:.0f} – {r['p90']:.0f}", "10th–90th pct. of tree predictions", "purple", "±"),
    kpi("Expected leftover", f"{r['est_expected_leftover']:.0f}",
        f"if {r['planned_preparation']} prepared · {r['est_expected_waste_pct']:.1f}% (calculated)", "magenta", "♻"),
])
note(f"<b>Waste estimate is calculation-based</b>, not a separate ML model: leftover = planned − predicted demand "
     f"(range {r['est_leftover_low']:.0f}–{r['est_leftover_high']:.0f} using the uncertainty band). "
     + (f"Expected shortfall: <b>{r['est_expected_shortfall']:.0f}</b> portions. " if r["est_expected_shortfall"] > 0 else "")
     + (f"Typical test-period error for {item}: ±{mae_item:.1f} portions (residual SD). " if mae_item else "")
     + "The tree spread reflects model disagreement, not a guaranteed confidence interval.")
if "lag_source" in info:
    note(info["lag_source"], "warn")

hist = df[df["food_item"] == item].sort_values("date")
section("Recommendations")
for a in prediction_advice(r["predicted_demand"], hist, r["planned_preparation"]):
    alert_box(a)

section("Historical demand comparison")
c1, c2 = st.columns([3, 2])
with c1:
    h = hist.tail(90)
    fig = go.Figure()
    fig.add_scatter(x=h["date"], y=h["quantity_prepared"], name="Prepared", line=dict(color=C["purple"], width=1.5, dash="dot"))
    fig.add_scatter(x=h["date"], y=h["quantity_sold"], name="Sold", line=dict(color=C["cyan"], width=2))
    fig.add_scatter(x=[pd.Timestamp(r["date"])], y=[r["predicted_demand"]], mode="markers", name="Prediction",
                    marker=dict(color=C["magenta"], size=14, symbol="diamond", line=dict(color="#fff", width=1)),
                    error_y=dict(type="data", symmetric=False, array=[r["p90"] - r["predicted_demand"]],
                                 arrayminus=[r["predicted_demand"] - r["p10"]], color=C["magenta"]))
    fig.add_scatter(x=[pd.Timestamp(r["date"])], y=[r["recommended_preparation"]], mode="markers",
                    name="Recommended prep", marker=dict(color=C["green"], size=11, symbol="triangle-up"))
    fig.update_layout(title=f"{item}: last 90 serving days vs prediction", yaxis_title="Portions")
    chart(style_fig(fig, 380))
with c2:
    dow = pd.Timestamp(r["date"]).day_name()
    s = hist[hist["day_of_week"] == dow].tail(8)
    labels = list(s["date"].dt.strftime("%d %b")) + ["PREDICTED"]
    vals = list(s["quantity_sold"]) + [r["predicted_demand"]]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=[C["purple"]] * len(s) + [C["magenta"]]))
    fig.add_hline(y=hist["quantity_sold"].mean(), line_dash="dot", line_color=C["orange"],
                  annotation_text="overall avg", annotation_font_color=C["orange"])
    fig.update_layout(title=f"Last {len(s)} {dow}s vs prediction", yaxis_title="Portions sold")
    chart(style_fig(fig, 380, legend=False))

section("What influenced this prediction")
c1, c2 = st.columns(2)
with c1:
    base = float(X["previous_week_sales"].iloc[0]) if pd.notna(X["previous_week_sales"].iloc[0]) else None
    typical_att = typical_context(df, r["date"])["attendance"]
    rows = [("Attendance", f"{r['attendance']:,}", f"typical {typical_att:,}"),
            ("Previous day sales", f"{info['previous_day_sales']:.0f}" if pd.notna(info["previous_day_sales"]) else "n/a", "last serving day"),
            ("Previous week avg", f"{base:.1f}" if base is not None else "n/a", "mean daily sales, prior 7 days"),
            ("Weather", r["weather"], ""), ("Event", r["special_event"], ""),
            ("Holiday", "Yes" if r["is_holiday"] else "No", "")]
    st.dataframe(pd.DataFrame(rows, columns=["Feature", "Input value", "Context"]), hide_index=True, width="stretch")
    # local sensitivity: change one input at a time back to a neutral value
    tests = {"Attendance → typical": {"attendance": typical_att},
             "Weather → most common": {"weather": df["weather"].mode().iloc[0]},
             "Event → none": {"special_event": "No Event", "has_event": 0},
             "Holiday → no": {"is_holiday": 0}}
    sens = []
    for name, ch in tests.items():
        Xa = X.copy()
        for k2, v in ch.items():
            Xa[k2] = v
        sens.append((name, float(pipe.predict(Xa[meta["features"]])[0]) - r["predicted_demand"]))
with c2:
    sdf = pd.DataFrame(sens, columns=["change", "delta"])
    fig = go.Figure(go.Bar(x=sdf["delta"], y=sdf["change"], orientation="h",
                           marker_color=[C["green"] if v >= 0 else C["magenta"] for v in sdf["delta"]]))
    fig.update_layout(title="Sensitivity: change in prediction if one input is neutralised", xaxis_title="Δ portions")
    chart(style_fig(fig, 300, legend=False))
fi = pd.Series(meta["feature_importance"]).head(6)
st.caption("Global model drivers (Random Forest importance): " +
           " · ".join(f"{FEATURE_LABELS.get(k, k)} {v:.0%}" for k, v in fi.items()))

section("Prediction log", f"{len(st.session_state['prediction_log'])} prediction(s) this session")
log = pd.DataFrame(st.session_state["prediction_log"])
st.dataframe(log, hide_index=True, width="stretch")
c1, c2 = st.columns([1, 4])
c1.download_button("⬇ Export predictions CSV", log.to_csv(index=False).encode(), "predictions.csv", "text/csv")
if c2.button("Clear log"):
    st.session_state["prediction_log"] = []
    st.session_state.pop("last_prediction", None)
    st.rerun()
