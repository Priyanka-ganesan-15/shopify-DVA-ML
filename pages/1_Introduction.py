import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import APP_TITLE
from src.data_loader import load_data
from src.features import add_derived_features, apply_filters, compute_kpis, monthly_aggregates
from src.plots import dual_axis_monthly_chart
from src.ui import render_sidebar_filters, render_theme

st.set_page_config(page_title=f"Introduction | {APP_TITLE}", page_icon="sparkles", layout="wide")
render_theme()

st.title("Introduction")
st.caption("Executive overview of ecommerce performance, scope, and objectives.")

raw_df = load_data()
df = add_derived_features(raw_df)
filters = render_sidebar_filters(df, key_prefix="intro")
view_df = apply_filters(df, filters)

if view_df.empty:
    st.warning("No data available for the selected filters. Expand your filter selection.")
    st.stop()

kpis = compute_kpis(view_df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Revenue", f"${kpis['total_revenue']:,.0f}")
col2.metric("Total Orders", f"{kpis['total_orders']:,.0f}")
col3.metric("Profit Margin", f"{kpis['profit_margin_pct']:.2f}%")
col4.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%")

monthly_df = monthly_aggregates(view_df)
st.plotly_chart(
    dual_axis_monthly_chart(monthly_df, "Revenue and Orders Over Time"),
    use_container_width=True,
)

insight_a, insight_b = st.columns(2)

with insight_a:
    st.subheader("Category Revenue Mix")
    cat_agg = (
        view_df.groupby("product_category", observed=True)["revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig_cat = px.pie(
        cat_agg,
        names="product_category",
        values="revenue",
        hole=0.45,
        color_discrete_sequence=px.colors.qualitative.Bold,
        title="Revenue Share by Product Category",
    )
    fig_cat.update_layout(template="plotly_white")
    st.plotly_chart(fig_cat, use_container_width=True)

with insight_b:
    st.subheader("Top Country Performance")
    country_agg = (
        view_df.groupby("customer_country", observed=True)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), return_rate=("is_returned", "mean"))
        .sort_values("revenue", ascending=False)
        .head(10)
        .reset_index()
    )
    country_agg["return_rate"] = country_agg["return_rate"] * 100
    st.dataframe(country_agg, use_container_width=True, hide_index=True)

st.subheader("Business Framing")
st.markdown(
    """
- This dataset captures order-level ecommerce outcomes across channels, countries, and categories.
- The app is designed to progress from descriptive analytics to predictive and forecasting experiments.
- The next pages move from diagnosis to action: deep EDA, then model and scenario simulations.
"""
)

st.subheader("Data Snapshot")
preview_cols = [
    "order_date",
    "product_category",
    "customer_country",
    "traffic_source",
    "product_price",
    "discount_percent",
    "quantity",
    "revenue",
    "profit",
    "is_returned",
]
st.dataframe(view_df[preview_cols].sort_values("order_date", ascending=False).head(20), use_container_width=True)
