import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import APP_TITLE
from src.data_loader import load_data
from src.features import add_derived_features, apply_filters, compute_kpis, monthly_aggregates
from src.modeling import (
    _model_catalog,
    confusion_matrix_frame,
    run_arima_forecast,
    run_prophet_forecast,
    run_scenario_simulation,
    train_and_evaluate,
)
from src.ui import render_sidebar_filters, render_theme

st.set_page_config(page_title=f"Predictions Forecasts Models | {APP_TITLE}", page_icon="chart_with_upwards_trend", layout="wide")
render_theme()

st.title("Predictions, Forecasts, and Models")
st.caption("Train models, compare performance, and run business what-if experiments.")

raw_df = load_data()
df = add_derived_features(raw_df)
filters = render_sidebar_filters(df, key_prefix="models")
view_df = apply_filters(df, filters)

if view_df.empty:
    st.warning("No data available under current filters.")
    st.stop()

if len(view_df) < 80:
    st.warning("Modeling quality may be unstable with very small filtered data. Consider broader filters.")

main_tab, forecast_tab, experiment_tab, strategy_tab = st.tabs(
    ["Supervised Models", "Forecasting", "Scenario Experiments", "ML Strategy Docs"]
)

with main_tab:
    st.subheader("Classification and Regression Workbench")

    task = st.selectbox(
        "Task",
        options=["Return Prediction (Classification)", "Profit Prediction (Regression)"],
        index=0,
    )

    task_key = "classification" if "Classification" in task else "regression"
    model_options = list(_model_catalog(task_key).keys())

    col1, col2, col3 = st.columns(3)
    with col1:
        model_name = st.selectbox("Model", options=model_options, index=0)
    with col2:
        test_size = st.slider("Test split", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    with col3:
        run_button = st.button("Train / Evaluate", type="primary")

    if run_button:
        with st.spinner("Training model..."):
            artifacts = train_and_evaluate(view_df, task=task_key, model_name=model_name, test_size=test_size)

        metric_cols = st.columns(5 if task_key == "classification" else 3)
        if task_key == "classification":
            metric_cols[0].metric("Accuracy", f"{artifacts.metrics['accuracy']:.3f}")
            metric_cols[1].metric("Precision", f"{artifacts.metrics['precision']:.3f}")
            metric_cols[2].metric("Recall", f"{artifacts.metrics['recall']:.3f}")
            metric_cols[3].metric("F1", f"{artifacts.metrics['f1']:.3f}")
            metric_cols[4].metric("ROC-AUC", f"{artifacts.metrics['roc_auc']:.3f}")

            cm_df = confusion_matrix_frame(artifacts.y_test, artifacts.y_pred)
            st.subheader("Confusion Matrix")
            st.dataframe(cm_df, use_container_width=True)

            if artifacts.y_proba is not None:
                roc_df = pd.DataFrame({"probability": artifacts.y_proba, "actual": artifacts.y_test})
                fig_hist = px.histogram(
                    roc_df,
                    x="probability",
                    color=roc_df["actual"].astype(str),
                    nbins=25,
                    barmode="overlay",
                    title="Predicted Return Probability Distribution",
                    color_discrete_sequence=["#2d6a4f", "#d00000"],
                )
                fig_hist.update_layout(template="plotly_white")
                st.plotly_chart(fig_hist, use_container_width=True)
        else:
            metric_cols[0].metric("MAE", f"{artifacts.metrics['mae']:.3f}")
            metric_cols[1].metric("RMSE", f"{artifacts.metrics['rmse']:.3f}")
            metric_cols[2].metric("R2", f"{artifacts.metrics['r2']:.3f}")

            pred_df = pd.DataFrame({"actual": artifacts.y_test, "predicted": artifacts.y_pred})
            fig_actual = px.scatter(
                pred_df,
                x="actual",
                y="predicted",
                title="Actual vs Predicted Profit",
                trendline="ols",
                color_discrete_sequence=["#0c7c59"],
            )
            fig_actual.update_layout(template="plotly_white")
            st.plotly_chart(fig_actual, use_container_width=True)

            pred_df["residual"] = pred_df["actual"] - pred_df["predicted"]
            fig_res = px.histogram(
                pred_df,
                x="residual",
                nbins=30,
                title="Residual Distribution",
                color_discrete_sequence=["#6a4c93"],
            )
            fig_res.update_layout(template="plotly_white")
            st.plotly_chart(fig_res, use_container_width=True)

        st.subheader("Feature Importance (Top 20)")
        if artifacts.feature_importance.empty:
            st.info("Feature importance is unavailable for this model type.")
        else:
            fig_imp = px.bar(
                artifacts.feature_importance.sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                title="Model Feature Importance",
                color="importance",
                color_continuous_scale="Tealgrn",
            )
            fig_imp.update_layout(template="plotly_white")
            st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Generalization Diagnostics")
        if task_key == "classification":
            d1, d2, d3 = st.columns(3)
            d1.metric("Train F1", f"{artifacts.train_metrics['f1']:.3f}")
            d2.metric("Test F1", f"{artifacts.metrics['f1']:.3f}")
            d3.metric("F1 Gap (Train - Test)", f"{artifacts.generalization_gap['f1_gap']:.3f}")

            st.caption(
                f"Train ROC-AUC: {artifacts.train_metrics['roc_auc']:.3f} | "
                f"Test ROC-AUC: {artifacts.metrics['roc_auc']:.3f} | "
                f"Gap: {artifacts.generalization_gap['roc_auc_gap']:.3f}"
            )

            if artifacts.generalization_gap["f1_gap"] > 0.12:
                st.warning(
                    "Overfitting signal detected: train F1 is materially higher than test F1. "
                    "Try larger test split, fewer filters, or a simpler model."
                )
            else:
                st.success("Generalization looks acceptable for this run (low train-test F1 gap).")
        else:
            d1, d2, d3 = st.columns(3)
            d1.metric("Train R2", f"{artifacts.train_metrics['r2']:.3f}")
            d2.metric("Test R2", f"{artifacts.metrics['r2']:.3f}")
            d3.metric("R2 Gap (Train - Test)", f"{artifacts.generalization_gap['r2_gap']:.3f}")

            st.caption(
                f"Train RMSE: {artifacts.train_metrics['rmse']:.3f} | "
                f"Test RMSE: {artifacts.metrics['rmse']:.3f} | "
                f"RMSE Ratio (Test/Train): {artifacts.generalization_gap['rmse_ratio']:.3f}"
            )

            if artifacts.generalization_gap["r2_gap"] > 0.15 or artifacts.generalization_gap["rmse_ratio"] > 1.35:
                st.warning(
                    "Overfitting signal detected: train and test regression performance diverge. "
                    "Try simpler models or broader data coverage in filters."
                )
            else:
                st.success("Generalization looks acceptable for this run (limited train-test divergence).")

with forecast_tab:
    st.subheader("Time-Series Forecasting")
    target = st.selectbox("Forecast target", options=["revenue", "order_volume"], index=0)
    horizon = st.slider("Forecast horizon (months)", min_value=3, max_value=12, value=6)
    model_choice = st.selectbox("Forecast model", options=["Prophet", "ARIMA"], index=0)

    run_forecast = st.button("Run Forecast", type="primary")

    if run_forecast:
        temp_df = view_df.copy()
        if target == "order_volume":
            temp_df["order_volume"] = 1
            target_column = "order_volume"
        else:
            target_column = "revenue"

        with st.spinner("Running forecast..."):
            if model_choice == "Prophet":
                result = run_prophet_forecast(temp_df, target=target_column, horizon=horizon)
            else:
                result = run_arima_forecast(temp_df, target=target_column, horizon=horizon)

        if "error" in result:
            st.error(result["error"])
        else:
            metrics = result["metrics"]
            c1, c2 = st.columns(2)
            c1.metric("Backtest MAE", f"{metrics['mae']:.2f}")
            c2.metric("Backtest RMSE", f"{metrics['rmse']:.2f}")

            forecast_df = result["forecast"]
            actual_df = result["actual"]

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=actual_df["ds"],
                    y=actual_df["actual"],
                    mode="lines+markers",
                    name="Actual",
                    line=dict(color="#1b4965", width=2),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["ds"],
                    y=forecast_df["yhat"],
                    mode="lines",
                    name="Forecast",
                    line=dict(color="#f95738", width=3),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["ds"].tolist() + forecast_df["ds"].tolist()[::-1],
                    y=forecast_df["yhat_upper"].tolist() + forecast_df["yhat_lower"].tolist()[::-1],
                    fill="toself",
                    fillcolor="rgba(249,87,56,0.18)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    showlegend=True,
                    name="95% CI",
                )
            )
            fig_fc.update_layout(
                title=f"{target_column.replace('_', ' ').title()} Forecast ({model_choice})",
                template="plotly_white",
                margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

with experiment_tab:
    st.subheader("What-If Business Simulation")
    st.caption("Apply policy shifts to estimate directional revenue and profit impact.")

    c1, c2 = st.columns(2)
    with c1:
        discount_delta = st.slider("Discount change (percentage points)", min_value=-20.0, max_value=20.0, value=0.0, step=1.0)
        shipping_delta = st.slider("Shipping cost change (%)", min_value=-40.0, max_value=40.0, value=0.0, step=1.0)
    with c2:
        traffic_source = st.selectbox("Traffic source to boost", options=["None"] + sorted(view_df["traffic_source"].astype(str).unique().tolist()))
        traffic_boost = st.slider("Traffic boost (%)", min_value=0.0, max_value=40.0, value=10.0, step=1.0)

    if st.button("Run Scenario", type="primary"):
        sim = run_scenario_simulation(
            view_df,
            discount_delta_pct=discount_delta,
            shipping_delta_pct=shipping_delta,
            traffic_boost_source=traffic_source,
            traffic_boost_pct=traffic_boost,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Base Revenue", f"${sim['base_revenue']:,.0f}")
        m2.metric("Sim Revenue", f"${sim['sim_revenue']:,.0f}", delta=f"{sim['delta_revenue_pct']:.2f}%")
        m3.metric("Base Profit", f"${sim['base_profit']:,.0f}")
        m4.metric("Sim Profit", f"${sim['sim_profit']:,.0f}", delta=f"{sim['delta_profit_pct']:.2f}%")

        comp = pd.DataFrame(
            {
                "Metric": ["Revenue", "Profit"],
                "Base": [sim["base_revenue"], sim["base_profit"]],
                "Scenario": [sim["sim_revenue"], sim["sim_profit"]],
            }
        )
        comp_melted = comp.melt(id_vars="Metric", value_vars=["Base", "Scenario"], var_name="Series", value_name="Value")
        fig_comp = px.bar(
            comp_melted,
            x="Metric",
            y="Value",
            color="Series",
            barmode="group",
            title="Base vs Scenario Comparison",
            color_discrete_sequence=["#335c67", "#9e2a2b"],
        )
        fig_comp.update_layout(template="plotly_white")
        st.plotly_chart(fig_comp, use_container_width=True)

st.subheader("Modeling Notes")
st.markdown(
    """
- Leakage control: target-derived fields are removed from features before training.
- Class imbalance: classification pipelines use balanced class weights where supported.
- Forecast caveat: performance is limited by available monthly history and sudden regime shifts.
"""
)

with strategy_tab:
    st.subheader("Real-World ML Strategy Documentation")

    kpis = compute_kpis(view_df)
    monthly = monthly_aggregates(view_df).sort_values("order_date")
    avg_monthly_revenue = float(monthly["revenue"].mean()) if not monthly.empty else 0.0
    return_rate = kpis["return_rate_pct"]

    top_return_country = (
        view_df.groupby("customer_country", observed=True)["is_returned"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .head(1)
    )
    top_margin_channel = (
        view_df.groupby("traffic_source", observed=True)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
        .assign(margin_pct=lambda x: (x["profit"] / x["revenue"]) * 100)
        .sort_values("margin_pct", ascending=False)
        .head(1)
    )

    strategy_doc = f"""
## ML Strategy for Ecommerce Operations

### Problem Context
The business processes order-level ecommerce transactions and needs to improve profit quality, reduce returns, and forecast demand reliably.

### Current Baseline from Data Slice
- Total orders analyzed: {int(kpis['total_orders']):,}
- Total revenue: ${kpis['total_revenue']:,.2f}
- Total profit: ${kpis['total_profit']:,.2f}
- Return rate baseline: {return_rate:.2f}%
- Average monthly revenue: ${avg_monthly_revenue:,.2f}
- Highest return-risk country: {top_return_country.index[0]} ({float(top_return_country.iloc[0]):.2f}%)
- Best margin channel: {top_margin_channel.index[0]} ({float(top_margin_channel['margin_pct'].iloc[0]):.2f}% margin)

### Use Case 1: Return Risk Prediction
- Goal: predict probability of return before fulfillment.
- Target: is_returned.
- Business action: route high-risk orders to enhanced confirmation or support workflow.
- KPI impact: reduce avoidable returns and reverse logistics costs.

### Use Case 2: Profit Prediction
- Goal: estimate expected order profit before discount/offer approval.
- Target: profit.
- Business action: prevent low-margin promotions and prioritize profitable order mix.
- KPI impact: increase profit margin with controlled discounting.

### Use Case 3: Revenue and Order Forecasting
- Goal: project monthly revenue and order volume.
- Targets: monthly revenue and monthly order counts.
- Business action: improve inventory, staffing, and campaign planning.
- KPI impact: fewer stockouts/overstock events and better campaign timing.

### Use Case 4: Policy Simulation
- Goal: evaluate discount/shipping/channel changes before rollout.
- Business action: choose policy with best projected revenue-profit tradeoff.
- KPI impact: faster decision cycles and safer experimentation.

### Productionization Roadmap
1. Define SLAs: prediction latency, refresh cadence, and ownership.
2. Build data contract checks and feature pipelines.
3. Launch champion/challenger model monitoring.
4. Add drift detection for category/country/channel shifts.
5. Integrate feedback loops from returns and realized profit outcomes.

### Governance and Risk Controls
- Leakage prevention: keep post-outcome fields excluded from training.
- Fairness checks: compare error rates across countries/channels.
- Human override: allow operators to override model suggestions with reason codes.
- Monitoring: track precision/recall for returns and RMSE for forecasts over time.

### Recommended Next 30 Days
1. Pilot return-risk model in one country-category segment.
2. Run margin guardrails with profit prediction on discount approvals.
3. Deploy monthly forecast dashboard for inventory planning meetings.
4. Instrument A/B tests for any policy change recommended by simulation.
"""

    st.markdown(strategy_doc)
    st.download_button(
        "Download ML strategy documentation",
        data=strategy_doc.encode("utf-8"),
        file_name="ml_strategy_documentation.md",
        mime="text/markdown",
    )
