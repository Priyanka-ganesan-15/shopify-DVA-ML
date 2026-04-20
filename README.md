# Shopify Ecommerce EDA + ML Lab

A comprehensive Streamlit app for ecommerce exploratory analysis, predictive modeling, and forecasting.

## Pages

- Introduction: executive KPIs, high-level trends, and business framing.
- Understand the Data: deep exploratory analysis with diagnostics and drilldowns.
- Predictions Forecasts Models: supervised ML, forecasting, and scenario simulations.

## Stack

- pandas, numpy for data handling
- plotly for interactive visualizations
- scikit-learn + xgboost for modeling
- prophet + statsmodels (ARIMA) for forecasting
- streamlit for app UI

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Data

Expected dataset path:

- `data/shopify_sales_dataset_ml_eda.csv`

## Notes

- Forecasting quality depends on monthly history depth and selected filters.
- If Prophet fails to install in constrained environments, ARIMA remains available.
- The modeling page applies leakage-safe feature exclusions by task.
