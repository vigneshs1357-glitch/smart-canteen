import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui import C, chart, get_data, get_model, header, kpi, kpi_row, note, section, setup_page, style_fig
from src.waste_analysis import backtest_savings, fmt_int, summary_kpis, trend

setup_page("SDG Impact", "🌍")
header("SDG Impact Tracker", "Recorded waste vs model-estimated savings, aligned with UN SDGs 2 & 12.", "// MODULE 06")

df = get_data()
pipe, meta = get_model()
k = summary_kpis(df)

c1, c2 = st.columns(2)
c1.markdown('<div class="panel sdg-2"><h3>SDG 2 · ZERO HUNGER</h3>End hunger, achieve food security and improved '
            'nutrition. Preparing food that matches real demand keeps more edible food available and reduces the '
            'food a canteen buys only to discard.</div>', unsafe_allow_html=True)
c2.markdown('<div class="panel sdg-12"><h3>SDG 12 · RESPONSIBLE CONSUMPTION & PRODUCTION</h3>Target 12.3 aims to '
            'halve per-capita food waste at retail and consumer levels and reduce food losses along supply chains. '
            'Demand forecasting directly targets over-production in food service.</div>', unsafe_allow_html=True)

section("Actual recorded values", "measured in the dataset")
kpi_row([
    kpi("Total food waste recorded", fmt_int(k["leftover"]), "portions left over", "magenta", "♻"),
    kpi("Meals sold", fmt_int(k["sold"]), "portions purchased by students", "green", "✔"),
    kpi("Recorded waste rate", f"{k['waste_pct']:.1f}%", "leftover ÷ prepared", "orange", "⚠"),
    kpi("Resource utilisation", f"{k['sell_through_pct']:.1f}%", "of prepared food was sold", "cyan", "⚙"),
])

m = trend(df, "M")
base_n = min(3, max(1, len(m) // 3))
base, recent = m.head(base_n), m.tail(base_n)
base_w = 100 * base["leftover_quantity"].sum() / base["quantity_prepared"].sum()
rec_w = 100 * recent["leftover_quantity"].sum() / recent["quantity_prepared"].sum()
fig = go.Figure()
fig.add_bar(x=m["date"], y=m["waste_pct"], name="Monthly waste %", marker_color=C["magenta"], opacity=.8)
fig.add_hline(y=base_w, line_dash="dot", line_color=C["orange"],
              annotation_text=f"baseline (first {base_n} months) {base_w:.1f}%", annotation_font_color=C["orange"])
fig.update_layout(title="Recorded monthly waste % vs historical baseline", yaxis_title="Waste %")
chart(style_fig(fig, 340))
change = rec_w - base_w
note(f"Recorded waste in the last {base_n} month(s) is <b>{rec_w:.1f}%</b> vs a baseline of <b>{base_w:.1f}%</b> in the "
     f"first {base_n} month(s): a change of <b>{change:+.1f} percentage points</b>. This compares actual records only; "
     "it does not imply the AI system caused any change.", "ok" if change <= 0 else "warn")

section("Estimated savings with AI recommendations", "model backtest - estimate, not measured")
buffer = st.slider("Safety buffer used for recommendations (%)", 0, 40, int(st.session_state["buffer_pct"]), key="sdg_buf")
st.session_state["buffer_pct"] = buffer
bt = backtest_savings(meta["test_predictions"], buffer)
kpi_row([
    kpi("Estimated food saved", fmt_int(bt["estimated_food_saved"]), f"portions in test period ({bt['records']} records)", "green", "↓"),
    kpi("Est. waste reduction", f"{bt['reduction_pct']:.1f}%", "vs recorded leftovers in same period", "cyan", "%"),
    kpi("Waste rate: actual → est.", f"{bt['historical_waste_pct']:.1f}% → {bt['model_waste_pct']:.1f}%", "of prepared", "purple", "⇢"),
    kpi("Est. shortfall", fmt_int(bt["shortfall_units"]), f"{bt['shortfall_rate_pct']:.1f}% of records short", "orange", "!"),
])
fig = go.Figure()
fig.add_bar(x=["Recorded (actual)", "With AI recommendation (estimated)"],
            y=[bt["historical_leftover"], bt["model_leftover"]], marker_color=[C["magenta"], C["green"]],
            text=[fmt_int(bt["historical_leftover"]), fmt_int(bt["model_leftover"])], textposition="outside")
fig.update_layout(title=f"Leftover portions in test period {bt['period']}", yaxis_title="Portions")
chart(style_fig(fig, 320, legend=False))
note("<b>How the estimate works:</b> for each held-out record we replay the day preparing "
     "<i>ceil(prediction × (1 + buffer))</i> portions and compute leftover = max(0, prepared − actual sold). "
     "Because recorded sales can never exceed what was prepared, true demand on sell-out days is unknown, so the "
     "shortfall is a <b>lower bound</b>. A larger buffer lowers shortfall but saves less food.", "warn")

with st.expander("Optional: convert portions to weight (your assumption)"):
    g = st.number_input("Average portion weight (grams)", min_value=0, value=0, step=25,
                        help="Leave 0 to skip. No default is assumed because portion sizes vary by item.")
    if g > 0:
        st.markdown(f"- Recorded waste ≈ **{k['leftover'] * g / 1000:,.0f} kg**  \n"
                    f"- Estimated saving in test period ≈ **{bt['estimated_food_saved'] * g / 1000:,.0f} kg**  \n"
                    "_Based on your portion weight; no environmental (CO₂, water) impact is claimed without supporting data._")
