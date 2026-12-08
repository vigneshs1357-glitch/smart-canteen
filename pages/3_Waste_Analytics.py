import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import C, chart, get_data, header, kpi, kpi_row, note, section, setup_page, style_fig
from src.waste_analysis import by_item, by_weekday, fmt_int, summary_kpis, trend

setup_page("Waste Analytics", "♻️")
header("Food Waste Analytics", "Prepared vs sold, leftovers and waste trends from recorded data.", "// MODULE 03")

df = get_data()
with st.container():
    c1, c2, c3 = st.columns([2, 3, 2])
    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    rng = c1.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    all_items = sorted(df["food_item"].unique())
    sel_items = c2.multiselect("Food items", all_items, default=all_items)
    cats = sorted(df["category"].unique())
    sel_cats = c3.multiselect("Categories", cats, default=cats)

if not isinstance(rng, (list, tuple)) or len(rng) != 2:
    st.info("Select both a start and an end date.")
    st.stop()
f = df[(df["date"] >= pd.Timestamp(rng[0])) & (df["date"] <= pd.Timestamp(rng[1]))
       & df["food_item"].isin(sel_items) & df["category"].isin(sel_cats)]
if f.empty:
    st.warning("No records match the selected filters.")
    st.stop()

k = summary_kpis(f)
items = by_item(f)
worst = items.sort_values("waste_pct", ascending=False).iloc[0]
kpi_row([
    kpi("Prepared", fmt_int(k["prepared"]), f"{k['days']} days · {k['items']} items", "cyan", "▣"),
    kpi("Sold", fmt_int(k["sold"]), f"{k['sell_through_pct']:.1f}% sell-through", "green", "✔"),
    kpi("Leftover", fmt_int(k["leftover"]), "portions unsold", "magenta", "♻"),
    kpi("Waste %", f"{k['waste_pct']:.1f}%", "leftover ÷ prepared", "orange", "⚠"),
    kpi("Most wasted (rate)", str(worst["food_item"]), f"{worst['waste_pct']:.1f}% waste", "purple", "✖"),
])

section("Waste trends")
t1, t2, t3 = st.tabs(["DAILY", "WEEKLY", "MONTHLY"])
for tab, freq, label in [(t1, "D", "Daily"), (t2, "W", "Weekly"), (t3, "M", "Monthly")]:
    with tab:
        t = trend(f, freq)
        fig = go.Figure()
        fig.add_bar(x=t["date"], y=t["leftover_quantity"], name="Leftover", marker_color=C["magenta"], opacity=.8)
        fig.add_scatter(x=t["date"], y=t["waste_pct"], name="Waste %", yaxis="y2",
                        line=dict(color=C["cyan"], width=2), mode="lines+markers" if freq != "D" else "lines")
        fig.update_layout(title=f"{label} leftover portions & waste %", yaxis_title="Leftover portions",
                          yaxis2=dict(title="Waste %", overlaying="y", side="right", showgrid=False))
        chart(style_fig(fig, 380), key=f"trend_{freq}")

section("Food-wise comparison")
c1, c2 = st.columns(2)
with c1:
    s = items.sort_values("prepared", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=s["food_item"], y=s["prepared"], name="Prepared", marker_color=C["purple"])
    fig.add_bar(x=s["food_item"], y=s["sold"], name="Sold", marker_color=C["cyan"])
    fig.add_bar(x=s["food_item"], y=s["leftover"], name="Leftover", marker_color=C["magenta"])
    fig.update_layout(barmode="group", title="Prepared vs sold vs leftover", yaxis_title="Portions")
    chart(style_fig(fig, 400))
with c2:
    s = items.sort_values("waste_pct")
    fig = go.Figure(go.Bar(x=s["waste_pct"], y=s["food_item"], orientation="h",
                           marker=dict(color=s["waste_pct"], colorscale=[[0, C["green"]], [.5, C["orange"]], [1, C["magenta"]]]),
                           text=s["waste_pct"].map("{:.1f}%".format), textposition="outside"))
    fig.add_vline(x=k["waste_pct"], line_dash="dot", line_color=C["cyan"], annotation_text="overall")
    fig.update_layout(title="Most wasted items (waste % of prepared)", xaxis_title="Waste %")
    chart(style_fig(fig, 400, legend=False))

c1, c2 = st.columns(2)
with c1:
    wd = by_weekday(f)
    fig = go.Figure(go.Bar(x=wd["day_of_week"], y=wd["waste_pct"], marker_color=C["orange"],
                           text=wd["waste_pct"].map("{:.1f}%".format), textposition="outside"))
    fig.update_layout(title="Waste % by weekday", yaxis_title="Waste %")
    chart(style_fig(fig, 360, legend=False))
with c2:
    hm = f.groupby(["food_item", "day_of_week"])[["leftover_quantity", "quantity_prepared"]].sum()
    hm = (100 * hm["leftover_quantity"] / hm["quantity_prepared"]).unstack()
    order = [d for d in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"] if d in hm.columns]
    fig = px.imshow(hm[order].round(1), color_continuous_scale=[[0, "#0B0B1C"], [.5, C["purple"]], [1, C["magenta"]]],
                    aspect="auto", labels=dict(color="Waste %"), text_auto=".0f")
    fig.update_layout(title="Waste % heatmap: item × weekday")
    chart(style_fig(fig, 360, legend=False))

section("Item table")
show = items[["food_item", "category", "days", "prepared", "sold", "leftover", "waste_pct", "avg_daily_sold"]].copy()
show[["waste_pct", "avg_daily_sold"]] = show[["waste_pct", "avg_daily_sold"]].round(1)
st.dataframe(show, hide_index=True, width="stretch")
st.download_button("⬇ Download filtered waste summary", show.to_csv(index=False).encode(), "waste_summary.csv", "text/csv")
note("All figures on this page are <b>recorded values</b> from the dataset - no model estimates are used here.", "ok")
