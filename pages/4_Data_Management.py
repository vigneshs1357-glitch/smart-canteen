import shutil

import pandas as pd
import streamlit as st

from src import DATA_PATH
from src.data_generator import ALL_COLUMNS, REQUIRED_COLUMNS, generate_dataset, save_dataset
from src.preprocessing import missing_report, validate_dataset
from src.train_model import train
from src.ui import clear_caches, get_data, header, kpi, kpi_row, note, section, setup_page

setup_page("Data Management", "🗂️")
header("Data Management", "Upload, explore, validate, export and retrain.", "// MODULE 04")

df = get_data()
kpi_row([
    kpi("Records", f"{len(df):,}", "active dataset", "cyan", "◉"),
    kpi("Date range", f"{df['date'].min():%d %b %y} → {df['date'].max():%d %b %y}", f"{df['date'].nunique()} days", "purple", "◷"),
    kpi("Food items", str(df["food_item"].nunique()), f"{df['category'].nunique()} categories", "green", "🍱"),
    kpi("Missing cells", f"{int(df.isna().sum().sum()):,}", "mostly first-day lag values", "orange", "∅"),
])
if "dm_msg" in st.session_state:
    st.success(st.session_state.pop("dm_msg"))


def activate(new_df: pd.DataFrame, msg: str) -> None:
    if DATA_PATH.exists():
        shutil.copy(DATA_PATH, DATA_PATH.with_name("canteen_sales_backup.csv"))
    save_dataset(new_df)
    with st.spinner("Retraining Random Forest on the new dataset..."):
        meta = train()
    clear_caches()
    st.session_state["dm_msg"] = f"{msg} Model retrained: R² {meta['metrics']['R2']:.3f}, MAE {meta['metrics']['MAE']:.2f}."
    st.rerun()


tab_up, tab_ex, tab_val, tab_exp, tab_tr = st.tabs(["UPLOAD", "EXPLORE", "VALIDATE", "EXPORT", "RETRAIN"])

with tab_up:
    note("Required columns: <b>" + ", ".join(REQUIRED_COLUMNS) + "</b>. Optional (derived if absent): "
         "category, weather, is_holiday, special_event, previous_day_sales, previous_week_sales, leftover_quantity.")
    up = st.file_uploader("Upload canteen sales CSV", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception as e:  # noqa: BLE001 - show any parse problem to the user
            st.error(f"Could not read the file as CSV: {e}")
            raw = None
        if raw is not None:
            errors, warns, clean = validate_dataset(raw)
            for e in errors:
                st.error(e)
            for w in warns:
                st.warning(w)
            if clean is not None:
                st.success(f"Validation passed: {len(clean):,} clean rows ready.")
                st.dataframe(clean.head(50), hide_index=True, width="stretch")
                if st.button("✔ Use this dataset & retrain model", type="primary"):
                    activate(clean, f"Uploaded dataset '{up.name}' is now active.")
    st.download_button("⬇ Download CSV template", pd.DataFrame(columns=ALL_COLUMNS).to_csv(index=False).encode(),
                       "canteen_template.csv", "text/csv")

with tab_ex:
    c1, c2, c3 = st.columns([2, 2, 2])
    q = c1.text_input("Search (any column)", placeholder="e.g. Biryani, Rainy, Tech Fest")
    items = c2.multiselect("Food item", sorted(df["food_item"].unique()))
    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    rng = c3.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="dm_rng")
    v = df.copy()
    if items:
        v = v[v["food_item"].isin(items)]
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        v = v[(v["date"] >= pd.Timestamp(rng[0])) & (v["date"] <= pd.Timestamp(rng[1]))]
    if q:
        mask = v.astype(str).apply(lambda col: col.str.contains(q, case=False, regex=False)).any(axis=1)
        v = v[mask]
    st.caption(f"{len(v):,} matching records")
    st.dataframe(v, hide_index=True, width="stretch", height=420)
    st.download_button("⬇ Download filtered records", v.to_csv(index=False).encode(), "filtered_records.csv", "text/csv")

with tab_val:
    if st.button("Run validation on active dataset"):
        out = df.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        errors, warns, _ = validate_dataset(out)
        for e in errors:
            st.error(e)
        for w in warns:
            st.warning(w)
        if not errors and not warns:
            st.success("Dataset is valid: no missing required columns, no negatives, sold ≤ prepared, "
                       "leftover = prepared − sold, no duplicates.")
    checks = pd.DataFrame([
        ("quantity_sold ≤ quantity_prepared", int((df["quantity_sold"] > df["quantity_prepared"]).sum())),
        ("leftover = prepared − sold", int((df["leftover_quantity"] != df["quantity_prepared"] - df["quantity_sold"]).sum())),
        ("no negative quantities", int((df[["quantity_prepared", "quantity_sold", "leftover_quantity"]] < 0).any(axis=1).sum())),
        ("unique (date, food_item)", int(df.duplicated(["date", "food_item"]).sum())),
    ], columns=["Rule", "Violations"])
    checks["Status"] = checks["Violations"].map(lambda x: "✔ PASS" if x == 0 else "✖ FAIL")
    st.dataframe(checks, hide_index=True, width="stretch")
    st.markdown("**Missing values per column**")
    st.dataframe(missing_report(df), hide_index=True, width="stretch")
    st.caption("Lag features are blank for each item's first serving days because no earlier history exists; "
               "the model imputes them with the training median.")

with tab_exp:
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    st.download_button("⬇ Download full dataset (CSV)", out.to_csv(index=False).encode(), "canteen_sales.csv", "text/csv")
    log = pd.DataFrame(st.session_state["prediction_log"])
    if log.empty:
        st.info("No predictions yet this session - run some on the Demand Prediction page to export them.")
    else:
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("⬇ Export prediction results (CSV)", log.to_csv(index=False).encode(), "predictions.csv", "text/csv")

with tab_tr:
    note("The model also retrains <b>automatically</b> whenever the dataset file changes (detected by file hash).")
    c1, c2 = st.columns(2)
    if c1.button("⟳ Retrain model now", type="primary"):
        with st.spinner("Training Random Forest..."):
            meta = train()
        clear_caches()
        st.success(f"Retrained on {meta['train_rows']:,} rows, tested on {meta['test_rows']:,}: "
                   f"MAE {meta['metrics']['MAE']:.2f}, RMSE {meta['metrics']['RMSE']:.2f}, R² {meta['metrics']['R2']:.3f}")
    seed = c2.number_input("Random seed for sample data", min_value=0, value=42, step=1)
    if c2.button("↺ Regenerate sample dataset"):
        activate(generate_dataset(seed=int(seed)), f"Generated a new sample dataset (seed {seed}).")
