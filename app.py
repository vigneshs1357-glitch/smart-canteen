"""SMART CANTEEN AI - entry point.  Run:  streamlit run app.py"""
import streamlit as st

from src.ui import get_data, get_model, kpi, kpi_row, note, section, setup_page
from src.waste_analysis import fmt_int, summary_kpis

setup_page("Command Center", "🍱")

st.markdown("""
<div class="hero">
  <h1>SMART CANTEEN <span>AI</span></h1>
  <div class="sub">FOOD INTELLIGENCE SYSTEM · SYSTEM STATUS: ONLINE</div>
  <p>Machine-learning food demand forecasting and food-waste analytics for college canteens.
  A Random Forest model learns from historical sales, attendance, weather, holidays and events to
  predict how many portions students will buy - so the kitchen prepares what is needed, not more.</p>
</div>""", unsafe_allow_html=True)

df = get_data()
pipe, meta = get_model()
k = summary_kpis(df)
m = meta["metrics"]
kpi_row([
    kpi("Records analysed", fmt_int(len(df)), f"{k['days']} service days · {k['items']} items", "cyan", "◉"),
    kpi("Data period", f"{df['date'].min():%b %Y} → {df['date'].max():%b %Y}", "chronological history", "purple", "◷"),
    kpi("Recorded waste", f"{k['waste_pct']:.1f}%", f"{fmt_int(k['leftover'])} portions left over", "magenta", "♻"),
    kpi("Model test R²", f"{m['R2']:.3f}", f"MAE {m['MAE']:.1f} portions on held-out data", "green", "◈"),
])

section("Modules")
c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("pages/1_Overview.py", label="Overview Dashboard", icon="📊")
    st.page_link("pages/2_Demand_Prediction.py", label="AI Demand Prediction", icon="🤖")
with c2:
    st.page_link("pages/3_Waste_Analytics.py", label="Food Waste Analytics", icon="♻️")
    st.page_link("pages/4_Data_Management.py", label="Data Management", icon="🗂️")
with c3:
    st.page_link("pages/5_Model_Performance.py", label="Model Performance", icon="📈")
    st.page_link("pages/6_SDG_Impact.py", label="SDG Impact Tracker", icon="🌍")

section("How it works")
a, b, c = st.columns(3)
a.markdown('<div class="panel"><h3>01 · DEMAND MODEL</h3>Random Forest regressor predicts '
           '<b>quantity_sold</b> from attendance, lagged sales, item, weekday, month, weather, '
           'holidays and events. Evaluated on a chronological hold-out period.</div>', unsafe_allow_html=True)
b.markdown('<div class="panel"><h3>02 · WASTE ESTIMATE</h3>Expected leftover = planned preparation − '
           'predicted demand. This is a transparent <b>calculation</b>, not a second ML model, '
           'because leftover is fully determined by preparation and demand.</div>', unsafe_allow_html=True)
c.markdown('<div class="panel"><h3>03 · RECOMMENDATIONS</h3>Rule-based alerts built from recorded data: '
           'high-waste items, repeated over-preparation, rising demand and frequent sell-outs. '
           'Preparation = prediction × (1 + configurable safety buffer).</div>', unsafe_allow_html=True)
note("Data shown is a <b>synthetic sample dataset</b> unless you upload your own CSV on the Data Management page.")
