import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import FEATURE_LABELS
from src.ui import C, chart, get_model, header, kpi, kpi_row, note, section, setup_page, style_fig

setup_page("Model Performance", "📈")
header("Model Performance", "Real evaluation on a chronological hold-out period - nothing hardcoded.", "// MODULE 05")

pipe, meta = get_model()
m = meta["metrics"]
kpi_row([
    kpi("Model", "Random Forest", f"{meta['hyperparameters'].get('n_estimators')} trees", "cyan", "🌲"),
    kpi("Dataset size", f"{meta['dataset_rows']:,}", "records", "purple", "◉"),
    kpi("Training records", f"{meta['train_rows']:,}", f"{meta['train_period'][0]} → {meta['train_period'][1]}", "green", "▲"),
    kpi("Testing records", f"{meta['test_rows']:,}", f"{meta['test_period'][0]} → {meta['test_period'][1]}", "orange", "▼"),
])
st.write("")
kpi_row([
    kpi("MAE", f"{m['MAE']:.2f}", f"portions · naive baseline {m['baseline_MAE']:.2f}", "cyan", "∣e∣"),
    kpi("RMSE", f"{m['RMSE']:.2f}", f"portions · naive baseline {m['baseline_RMSE']:.2f}", "purple", "√e²"),
    kpi("R²", f"{m['R2']:.3f}", f"naive baseline {m['baseline_R2']:.3f}", "green" if m["R2"] > 0 else "magenta", "R²"),
    kpi("MAPE", f"{m['MAPE_%']:.1f}%", "mean abs. % error", "orange", "%"),
])

if m["R2"] < 0:
    note(f"<b>R² is negative ({m['R2']:.3f})</b>: on the test period the model predicts worse than simply using the "
         "test-period average. This usually means too little data, a shift in demand patterns, or features that don't "
         "explain sales. Treat predictions with caution and collect more history.", "warn")
else:
    gain = 100 * (1 - m["MAE"] / m["baseline_MAE"]) if m["baseline_MAE"] else 0
    note(f"The model explains <b>{m['R2']:.1%}</b> of the variance in daily item sales on unseen future dates, and "
         f"its MAE is <b>{gain:.0f}% lower</b> than a naive 'same as last serving day' forecast. "
         "Metrics are recomputed every time the model is retrained." +
         (" Note: on the bundled synthetic dataset, high scores partly reflect that the data follows the generator's rules; "
          "real canteen data will usually score lower." if meta["dataset_rows"] else ""))

t = pd.DataFrame(meta["test_predictions"])
t["date"] = pd.to_datetime(t["date"])
section("Actual vs predicted")
c1, c2 = st.columns(2)
with c1:
    mx = float(max(t["actual"].max(), t["predicted"].max())) * 1.05
    fig = go.Figure()
    fig.add_scatter(x=t["actual"], y=t["predicted"], mode="markers", name="Test records",
                    marker=dict(color=C["cyan"], size=6, opacity=.55), text=t["food_item"],
                    hovertemplate="%{text}<br>actual %{x}<br>predicted %{y:.1f}<extra></extra>")
    fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", name="Perfect prediction", line=dict(color=C["magenta"], dash="dash"))
    fig.update_layout(title="Per-record: actual vs predicted", xaxis_title="Actual sold", yaxis_title="Predicted")
    chart(style_fig(fig, 420))
with c2:
    d = t.groupby("date")[["actual", "predicted"]].sum().reset_index()
    fig = go.Figure()
    fig.add_scatter(x=d["date"], y=d["actual"], name="Actual", line=dict(color=C["cyan"], width=2))
    fig.add_scatter(x=d["date"], y=d["predicted"], name="Predicted", line=dict(color=C["magenta"], width=2, dash="dot"))
    fig.update_layout(title="Daily total portions: test period", yaxis_title="Portions")
    chart(style_fig(fig, 420))

section("Feature importance & error breakdown")
c1, c2 = st.columns(2)
with c1:
    fi = pd.Series(meta["feature_importance"]).sort_values()
    fig = go.Figure(go.Bar(x=fi.values, y=[FEATURE_LABELS.get(i, i) for i in fi.index], orientation="h",
                           marker=dict(color=fi.values, colorscale=[[0, C["purple"]], [1, C["cyan"]]]),
                           text=[f"{v:.1%}" for v in fi.values], textposition="outside"))
    fig.update_layout(title="Feature importance (one-hot columns summed per feature)", xaxis_tickformat=".0%")
    chart(style_fig(fig, 440, legend=False))
with c2:
    t["abs_err"] = (t["actual"] - t["predicted"]).abs()
    e = t.groupby("food_item")["abs_err"].mean().sort_values()
    fig = go.Figure(go.Bar(x=e.values, y=e.index, orientation="h", marker_color=C["orange"],
                           text=[f"{v:.1f}" for v in e.values], textposition="outside"))
    fig.update_layout(title="MAE by food item (test period)", xaxis_title="Mean absolute error (portions)")
    chart(style_fig(fig, 440, legend=False))

res = t["actual"] - t["predicted"]
fig = go.Figure(go.Histogram(x=res, nbinsx=40, marker_color=C["purple"]))
fig.add_vline(x=0, line_color=C["cyan"], line_dash="dash")
fig.update_layout(title=f"Residual distribution (mean {res.mean():.2f}, SD {res.std():.2f})", xaxis_title="Actual − predicted")
chart(style_fig(fig, 300, legend=False))

with st.expander("Model summary & methodology"):
    st.markdown(f"""
- **Type:** {meta['model_type']}
- **Hyper-parameters:** `{meta['hyperparameters']}`
- **Target:** `quantity_sold` · **Features:** {', '.join(meta['features'])}
- **Split:** chronological - the last 20% of dates are the test set (no shuffling, no future leakage).
- **Lag features** use only earlier dates (`previous_day_sales` = last serving day, `previous_week_sales` = mean over prior 7 days).
- **Note on censoring:** recorded sales cannot exceed preparation, so on sell-out days true demand may be higher than the label.
- **Trained at:** {meta['trained_at']}
""")
