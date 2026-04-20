import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import APP_TITLE
from src.data_loader import load_data
from src.features import add_derived_features, apply_filters, compute_kpis, monthly_aggregates
from src.ui import render_sidebar_filters, render_theme

st.set_page_config(page_title=f"Real World ML Strategy | {APP_TITLE}", page_icon="clipboard", layout="wide")
render_theme()

st.title("Real-World ML Strategy")
st.caption("Comprehensive strategy to translate data insights into measurable business outcomes.")

raw_df = load_data()
df = add_derived_features(raw_df)
filters = render_sidebar_filters(df, key_prefix="strategy")
view_df = apply_filters(df, filters)

if view_df.empty:
    st.warning("No rows match the active filters. Expand filters to generate strategy documentation.")
    st.stop()

kpis = compute_kpis(view_df)
monthly = monthly_aggregates(view_df).sort_values("order_date")

st.subheader("Business Baseline from Current Data Slice")
b1, b2, b3, b4, b5 = st.columns(5)
b1.metric("Orders", f"{int(kpis['total_orders']):,}")
b2.metric("Revenue", f"${kpis['total_revenue']:,.0f}")
b3.metric("Profit", f"${kpis['total_profit']:,.0f}")
b4.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%")
b5.metric("Profit Margin", f"{kpis['profit_margin_pct']:.2f}%")

trend = px.line(
    monthly,
    x="order_date",
    y=["revenue", "orders", "return_rate"],
    markers=True,
    title="Business Dynamics: Revenue, Orders, and Return Rate",
    color_discrete_sequence=["#1d3557", "#2a9d8f", "#e76f51"],
)
trend.update_layout(template="plotly_white")
st.plotly_chart(trend, use_container_width=True)

st.subheader("Priority Opportunities")
return_hotspot = (
    view_df.groupby("product_category", observed=True)["is_returned"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .head(3)
    .reset_index(name="return_rate_pct")
)
margin_champions = (
    view_df.groupby("traffic_source", observed=True)
    .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
    .assign(margin_pct=lambda x: (x["profit"] / x["revenue"]) * 100)
    .sort_values("margin_pct", ascending=False)
    .head(3)
    .reset_index()
)

left, right = st.columns(2)
with left:
    st.markdown("### Highest Return-Risk Categories")
    st.dataframe(return_hotspot, use_container_width=True, hide_index=True)
with right:
    st.markdown("### Highest Margin Traffic Sources")
    st.dataframe(margin_champions, use_container_width=True, hide_index=True)

st.subheader("ML Program Blueprint")
blueprint = pd.DataFrame(
    [
        {
            "Use Case": "Return Risk Prediction",
            "Target": "is_returned",
            "Model Family": "Logistic Regression, Random Forest, XGBoost",
            "Decision Trigger": "High-risk orders routed to intervention",
            "Primary KPI": "Return rate reduction",
        },
        {
            "Use Case": "Profit Prediction",
            "Target": "profit",
            "Model Family": "Linear Regression, RF Regressor, XGBoost",
            "Decision Trigger": "Discount guardrails before checkout offers",
            "Primary KPI": "Profit margin increase",
        },
        {
            "Use Case": "Demand Forecasting",
            "Target": "monthly revenue and order volume",
            "Model Family": "Prophet and ARIMA",
            "Decision Trigger": "Inventory and campaign planning cycles",
            "Primary KPI": "Forecast error reduction",
        },
        {
            "Use Case": "Policy Simulation",
            "Target": "simulated revenue and profit deltas",
            "Model Family": "Scenario engine and sensitivity analysis",
            "Decision Trigger": "Pre-launch pricing/shipping tests",
            "Primary KPI": "Safer rollout decisions",
        },
    ]
)
st.dataframe(blueprint, use_container_width=True, hide_index=True)

st.subheader("Implementation Strategy")
st.markdown(
    """
### Phase 1: Foundation (Week 1-2)
- Finalize feature store schema and leakage-safe feature contracts.
- Define monitoring metrics and alert thresholds.
- Add validation checks for data freshness and categorical drift.

### Phase 2: Pilot Models (Week 3-4)
- Pilot return prediction in one category-country segment.
- Deploy profit prediction as a decision support tool for discount approvals.
- Validate model outputs with business owners before automation.

### Phase 3: Scale and Operations (Week 5-8)
- Expand models to all categories and countries.
- Add scheduled retraining and champion-challenger comparison.
- Integrate forecasts into inventory and marketing weekly planning loops.

### Phase 4: Governance and Continuous Improvement
- Add fairness, bias, and calibration checks.
- Create model cards and decision audit trails.
- Run quarterly impact reviews against baseline KPIs.
"""
)

st.subheader("Real-World Risk Register")
risk_register = pd.DataFrame(
    [
        {
            "Risk": "Target leakage",
            "Impact": "Inflated offline metrics and poor production results",
            "Mitigation": "Enforce strict pre-outcome feature policy in pipelines",
        },
        {
            "Risk": "Data drift by country/channel",
            "Impact": "Degrading model accuracy",
            "Mitigation": "Track drift metrics and retrain on triggered thresholds",
        },
        {
            "Risk": "Over-optimization for one KPI",
            "Impact": "Revenue-profit imbalance",
            "Mitigation": "Use multi-objective scorecards in decisioning",
        },
        {
            "Risk": "Operational non-adoption",
            "Impact": "Low business impact despite good model metrics",
            "Mitigation": "Human-in-the-loop workflows and clear override controls",
        },
    ]
)
st.dataframe(risk_register, use_container_width=True, hide_index=True)

st.subheader("Document Export")
ml_program_doc = f"""
# Ecommerce ML Program Documentation

## Baseline
- Orders: {int(kpis['total_orders']):,}
- Revenue: ${kpis['total_revenue']:,.2f}
- Profit: ${kpis['total_profit']:,.2f}
- Return Rate: {kpis['return_rate_pct']:.2f}%
- Profit Margin: {kpis['profit_margin_pct']:.2f}%

## Program Goals
1. Reduce avoidable returns through risk scoring.
2. Improve profit quality through discount decision support.
3. Increase planning reliability with monthly forecasts.
4. Enable safer policy changes through scenario simulation.

## Delivery Plan
- Foundation, pilot, scale, and governance phases as defined in-app.
- Monitoring with drift, fairness, calibration, and business KPI tracking.
- Quarterly reviews for model and policy impact.
"""

st.download_button(
    "Download full ML strategy program doc",
    data=ml_program_doc.encode("utf-8"),
    file_name="real_world_ml_strategy.md",
    mime="text/markdown",
)
