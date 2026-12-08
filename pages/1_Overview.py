import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prediction import next_service_day, predict_day, recommended_preparation, typical_context
from src.recommendations import dataset_alerts
from src.ui import C, alert_box, chart, get_data, get_model, header, kpi, kpi_row, note, section, setup_page, style_fig
from src.waste_analysis import backtest_savings, by_item, fmt_int, summary_kpis, trend

setup_page("Overview", "📊")
header("Overview Dashboard", "Live summary of canteen demand, waste and AI forecasts.", "// MODULE 01")

df = get_data()
pipe, meta = get_model()
k = summary_kpis(df)
buffer = st.session_state["buffer_pct"]

nd = next_service_day(df)
ctx = typical_context(df, nd)
fc = predict_day(pipe, df, nd, ctx["attendance"], False, "No Event", ctx["weather"])
bt = backtest_savings(meta["test_predictions"], buffer)

kpi_row([
    kpi("Total meals prepared", fmt_int(k["prepared"]), f"{k['days']} service days", "cyan", "▣"),
    kpi("Total meals sold", fmt_int(k["sold"]), f"{k['sell_through_pct']:.1f}% sell-through", "green", "✔"),
    kpi("Total leftover food", fmt_int(k["leftover"]), "portions recorded as unsold", "magenta", "♻"),
    kpi("Overall waste", f"{k['waste_pct']:.1f}%", "leftover ÷ prepared", "orange", "⚠"),
])
st.write("")
kpi_row([
    kpi("Predicted next-day demand", fmt_int(fc["predicted_demand"].sum()),
        f"{nd:%a %d %b %Y} · all items", "purple", "🤖"),
    kpi("Recommended preparation", fmt_int(sum(recommended_preparation(v, buffer) for v in fc["predicted_demand"])),
        f"with {buffer}% safety buffer", "cyan", "⚙"),
    kpi("Estimated waste reduction", f"{bt['reduction_pct']:.1f}%",
        "model backtest on test period (estimate)", "green", "↓"),
    kpi("Model accuracy (MAE)", f"{meta['metrics']['MAE']:.1f}", f"portions · R² {meta['metrics']['R2']:.3f}", "orange", "◈"),
])
note(f"Next-day forecast assumes typical conditions for a {nd:%A}: attendance ≈ <b>{ctx['attendance']:,}</b>, "
     f"weather <b>{ctx['weather']}</b>, no holiday/event. Use the Demand Prediction page to change them. "
     f"Waste reduction is an <b>estimate</b> from replaying the held-out period ({bt['period']}) with model "
     "recommendations - not a measured result.")

section("Demand & waste trends", "weekly totals")
w = trend(df, "W")
c1, c2 = st.columns([3, 2])
with c1:
    fig = go.Figure()
    fig.add_scatter(x=w["date"], y=w["quantity_prepared"], name="Prepared", line=dict(color=C["purple"], width=2))
    fig.add_scatter(x=w["date"], y=w["quantity_sold"], name="Sold", line=dict(color=C["cyan"], width=2.5),
                    fill="tonexty", fillcolor="rgba(255,46,147,0.10)")
    fig.update_layout(title="Prepared vs sold (gap = waste)", yaxis_title="Portions")
    chart(style_fig(fig))
with c2:
    fig = go.Figure(go.Bar(x=w["date"], y=w["waste_pct"], marker_color=C["magenta"], name="Waste %"))
    fig.add_hline(y=k["waste_pct"], line_dash="dot", line_color=C["orange"],
                  annotation_text=f"avg {k['waste_pct']:.1f}%", annotation_font_color=C["orange"])
    fig.update_layout(title="Weekly waste %", yaxis_title="% of prepared")
    chart(style_fig(fig, legend=False))

section("Popular items & next-day forecast")
c1, c2 = st.columns(2)
with c1:
    it = by_item(df).sort_values("avg_daily_sold")
    fig = px.bar(it, x="avg_daily_sold", y="food_item", orientation="h", color="category",
                 labels={"avg_daily_sold": "Avg portions sold per serving day", "food_item": ""})
    fig.update_layout(title="Most popular food items")
    chart(style_fig(fig, 400))
with c2:
    f = fc.sort_values("predicted_demand")
    fig = go.Figure(go.Bar(x=f["predicted_demand"], y=f["food_item"], orientation="h", marker_color=C["cyan"],
                           error_x=dict(type="data", symmetric=False, array=f["p90"] - f["predicted_demand"],
                                        arrayminus=f["predicted_demand"] - f["p10"], color=C["magenta"])))
    fig.update_layout(title=f"Forecast for {nd:%a %d %b} (bars = 10th–90th pct. of trees)", xaxis_title="Portions")
    chart(style_fig(fig, 400, legend=False))
note("Items not normally served on that weekday are still forecast here for completeness; check your menu.", "warn")

section("Recent system alerts", "generated from recorded data")
for a in dataset_alerts(df, limit=6):
    alert_box(a)
