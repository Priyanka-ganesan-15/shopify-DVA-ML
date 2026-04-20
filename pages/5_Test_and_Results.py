import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import APP_TITLE
from src.data_loader import load_data
from src.features import add_derived_features, apply_filters, compute_kpis
from src.modeling import benchmark_forecasting_models, benchmark_supervised_models
from src.ui import render_sidebar_filters, render_theme

st.set_page_config(page_title=f"Test and Results | {APP_TITLE}", page_icon="test_tube", layout="wide")
render_theme()

st.title("ML Test Bench and Results")
st.caption("Strategy-driven model testing with documented results for business and technical stakeholders.")

raw_df = load_data()
df = add_derived_features(raw_df)
filters = render_sidebar_filters(df, key_prefix="testbench")
view_df = apply_filters(df, filters)

if view_df.empty:
    st.warning("No rows available for testing under current filters.")
    st.stop()

kpis = compute_kpis(view_df)

st.subheader("Test Configuration")
c1, c2, c3 = st.columns(3)
with c1:
    test_size = st.slider("Supervised test split", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
with c2:
    horizon = st.slider("Forecast horizon (months)", min_value=3, max_value=12, value=6)
with c3:
    run_all = st.button("Run Full Test Suite", type="primary")

st.info(
    "This suite benchmarks all configured classification, regression, and forecasting models and produces a downloadable result document."
)

if run_all:
    with st.spinner("Running supervised and forecasting benchmarks..."):
        supervised = benchmark_supervised_models(view_df, test_size=test_size)
        forecast = benchmark_forecasting_models(view_df, horizon=horizon)

    cls_df = supervised["classification"].copy()
    reg_df = supervised["regression"].copy()

    st.subheader("Classification Benchmark: Return Risk")
    st.dataframe(cls_df, use_container_width=True, hide_index=True)
    cls_ok = cls_df.dropna(subset=["f1"]).copy()
    if not cls_ok.empty:
        fig_cls = px.bar(
            cls_ok.sort_values("f1", ascending=False),
            x="model",
            y="f1",
            color="roc_auc",
            title="Classification Model Ranking (F1 and ROC-AUC)",
            color_continuous_scale="Viridis",
        )
        fig_cls.update_layout(template="plotly_white")
        st.plotly_chart(fig_cls, use_container_width=True)
        best_cls = cls_ok.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
    else:
        best_cls = None
        st.warning("No successful classification benchmark result available.")

    st.subheader("Regression Benchmark: Profit Prediction")
    st.dataframe(reg_df, use_container_width=True, hide_index=True)
    reg_ok = reg_df.dropna(subset=["rmse"]).copy()
    if not reg_ok.empty:
        fig_reg = px.bar(
            reg_ok.sort_values("rmse", ascending=True),
            x="model",
            y="rmse",
            color="r2",
            title="Regression Model Ranking (RMSE and R2)",
            color_continuous_scale="Teal",
        )
        fig_reg.update_layout(template="plotly_white")
        st.plotly_chart(fig_reg, use_container_width=True)
        best_reg = reg_ok.sort_values(["rmse", "mae"], ascending=True).iloc[0]
    else:
        best_reg = None
        st.warning("No successful regression benchmark result available.")

    st.subheader("Forecasting Benchmark: Revenue and Order Volume")
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    fc_ok = forecast[forecast["status"] == "ok"].copy()
    if not fc_ok.empty:
        fig_fc = px.bar(
            fc_ok.sort_values(["target", "rmse"], ascending=[True, True]),
            x="model",
            y="rmse",
            color="target",
            barmode="group",
            title="Forecast RMSE by Model and Target",
            color_discrete_sequence=["#1d3557", "#e76f51"],
        )
        fig_fc.update_layout(template="plotly_white")
        st.plotly_chart(fig_fc, use_container_width=True)

    st.subheader("Result Summary for ML Strategy")

    summary_lines = [
        "# ML Test Results Documentation",
        "",
        "## Data Slice Context",
        f"- Orders evaluated: {int(kpis['total_orders']):,}",
        f"- Revenue baseline: ${kpis['total_revenue']:,.2f}",
        f"- Profit baseline: ${kpis['total_profit']:,.2f}",
        f"- Return rate baseline: {kpis['return_rate_pct']:.2f}%",
        "",
        "## Test Protocol",
        f"- Supervised split: {test_size:.2f} test proportion",
        f"- Forecast horizon: {horizon} months",
        "- Evaluation families: classification, regression, and time-series forecasting",
        "",
        "## Supervised Benchmark Results",
    ]

    if best_cls is not None:
        summary_lines += [
            f"- Champion classification model: {best_cls['model']}",
            f"- F1: {float(best_cls['f1']):.4f}",
            f"- ROC-AUC: {float(best_cls['roc_auc']):.4f}",
            "- Recommended deployment use: return-risk scoring at order handling stage",
        ]
    else:
        summary_lines += ["- Classification benchmark encountered errors for all models."]

    if best_reg is not None:
        summary_lines += [
            f"- Champion regression model: {best_reg['model']}",
            f"- RMSE: {float(best_reg['rmse']):.4f}",
            f"- R2: {float(best_reg['r2']):.4f}",
            "- Recommended deployment use: margin-aware discount decision support",
        ]
    else:
        summary_lines += ["- Regression benchmark encountered errors for all models."]

    summary_lines += ["", "## Forecast Benchmark Results"]
    if fc_ok.empty:
        summary_lines += ["- Forecasting benchmark returned no successful model runs."]
    else:
        for target in ["revenue", "order_volume"]:
            subset = fc_ok[fc_ok["target"] == target]
            if subset.empty:
                summary_lines.append(f"- No successful forecast for {target}.")
                continue
            winner = subset.sort_values("rmse", ascending=True).iloc[0]
            summary_lines.append(
                f"- Best {target} forecaster: {winner['model']} (RMSE={float(winner['rmse']):.4f}, MAE={float(winner['mae']):.4f})"
            )

    summary_lines += [
        "",
        "## Strategy Decision",
        "- Promote champion models to a pilot workflow with human review.",
        "- Track quality metrics weekly and compare against baseline KPIs.",
        "- Retrain when drift or KPI degradation is detected.",
    ]

    result_doc = "\n".join(summary_lines)
    st.markdown(result_doc)

    st.download_button(
        "Download test results report",
        data=result_doc.encode("utf-8"),
        file_name="ml_test_results.md",
        mime="text/markdown",
    )

    st.download_button(
        "Download classification table",
        data=cls_df.to_csv(index=False).encode("utf-8"),
        file_name="classification_benchmark.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download regression table",
        data=reg_df.to_csv(index=False).encode("utf-8"),
        file_name="regression_benchmark.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download forecast table",
        data=forecast.to_csv(index=False).encode("utf-8"),
        file_name="forecast_benchmark.csv",
        mime="text/csv",
    )
else:
    st.markdown(
        """
### What this page delivers
- Automated benchmark across all configured supervised models.
- Forecast model comparison for both revenue and order volume.
- Auto-generated result documentation aligned to the ML strategy page.
- Downloadable report and benchmark CSV artifacts for stakeholders.
"""
    )
