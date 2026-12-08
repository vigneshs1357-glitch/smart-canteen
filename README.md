# SMART CANTEEN AI — Food Demand & Food-Waste Prediction System
SDG 2 (Zero Hunger) · SDG 12 (Responsible Consumption and Production)

A Streamlit app with a cyberpunk dashboard that forecasts canteen food demand with a Random Forest model and analyses food waste.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Python 3.11+. The dataset and model are included; if either is missing/outdated the app regenerates/retrains automatically.
Optional: `python -m src.data_generator` (regenerate data), `python -m src.train_model` (retrain), `python tests/test_backend.py` (run tests).

## Structure
```
app.py                  home / command center
pages/1_Overview.py … 6_SDG_Impact.py
src/data_generator.py   synthetic Indian-canteen data (leak-free lag features)
src/preprocessing.py    CSV validation, cleaning, feature engineering, sklearn preprocessor
src/train_model.py      chronological split, Random Forest, metrics, joblib save
src/prediction.py       load model, predict, uncertainty band, calculation-based waste estimate
src/waste_analysis.py   KPIs, trends, backtest savings estimate
src/recommendations.py  rule-based alerts from real data
src/ui.py               shared theme/cached loaders;  assets/style.css = cyberpunk CSS
data/canteen_sales.csv  models/demand_pipeline.pkl (+ model_meta.json)
```

## Dataset
~3,000 rows, 12 items, Dec 2025–Nov 2026, Sunday closed. Columns: date, day_of_week, food_item, category, attendance, previous_day_sales, previous_week_sales, quantity_prepared, quantity_sold, leftover_quantity, weather, is_holiday, special_event. Enforced: sold ≤ prepared, leftover = prepared − sold, no negatives, lags use only strictly earlier dates. **It is synthetic**, so scores are optimistic compared with real data.

## ML methodology
- Target `quantity_sold`; features: attendance, previous-day and previous-week sales, month, day of month, weekend, holiday, event flag, day of week, item, category, weather, event type.
- sklearn Pipeline (median/most-frequent imputation, one-hot) + RandomForestRegressor(200 trees), saved whole with joblib.
- Chronological split: last 20% of dates = test. Metrics (MAE, RMSE, R², MAPE) plus a naive "same as last serving day" baseline are computed on the test set and stored in `models/model_meta.json`; nothing is hardcoded. Negative R² is explained on the page if it occurs.
- Uncertainty = 10th–90th percentile of individual tree predictions (model disagreement, not a formal confidence interval).
- **Waste estimate is a calculation**, not a model: leftover = max(0, planned − predicted demand). Recorded sales are capped by preparation, so true demand on sell-out days is censored.
- Estimated savings on the SDG page are a backtest on the test period, clearly labelled as an estimate, separate from recorded waste.

## Using the app
- **Upload data:** Data Management → UPLOAD. Required: date, food_item, attendance, quantity_prepared, quantity_sold. Others are derived/defaulted; problems are listed in plain language. Click “Use this dataset & retrain”.
- **Train:** Data Management → RETRAIN (also automatic when the data file changes).
- **Predict:** Demand Prediction → choose item, date, attendance, weather, event/holiday, safety buffer → Run prediction. Export the session log as CSV.
