import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import APP_TITLE, NUMERIC_COLUMNS
from src.data_loader import build_column_dictionary, get_data_quality_report, load_data, summarize_numeric
from src.features import add_derived_features, apply_filters, compute_kpis, monthly_aggregates
from src.plots import (
    box_by_category,
    correlation_heatmap,
    country_map,
    grouped_bar,
    histogram,
    return_rate_heatmap,
    scatter_with_trend,
)
from src.ui import render_sidebar_filters, render_theme

st.set_page_config(page_title=f"Understand the Data | {APP_TITLE}", page_icon="mag", layout="wide")
render_theme()

st.title("Understand the Data")
st.caption("Comprehensive exploratory analysis with interactive slicing and diagnostics.")

raw_df = load_data()
df = add_derived_features(raw_df)
filters = render_sidebar_filters(df, key_prefix="understand")
view_df = apply_filters(df, filters)

if view_df.empty:
    st.warning("No rows after filtering. Relax one or more filters.")
    st.stop()

report = get_data_quality_report(view_df)
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Rows", f"{report.row_count:,}")
col2.metric("Columns", f"{report.column_count}")
col3.metric("Start", str(report.date_min.date()))
col4.metric("End", str(report.date_max.date()))
col5.metric("Missing Cells", f"{report.missing_cells:,}")
col6.metric("Duplicate Rows", f"{report.duplicate_rows:,}")

with st.expander("Column Dictionary", expanded=False):
    st.dataframe(build_column_dictionary(view_df), use_container_width=True, hide_index=True)

with st.expander("Numeric Summary", expanded=False):
    st.dataframe(summarize_numeric(view_df), use_container_width=True)

st.subheader("Time-Series Overview")
monthly_df = monthly_aggregates(view_df)
fig_ts = px.line(
    monthly_df,
    x="order_date",
    y=["revenue", "profit"],
    title="Monthly Revenue and Profit",
    markers=True,
    color_discrete_sequence=["#22577a", "#38a3a5"],
)
fig_ts.update_layout(template="plotly_white")
st.plotly_chart(fig_ts, use_container_width=True)

left, right = st.columns(2)
with left:
    numeric_choice = st.selectbox("Numeric column for distribution", options=NUMERIC_COLUMNS, index=0)
    st.plotly_chart(
        histogram(view_df, numeric_choice, f"Distribution: {numeric_choice}", bins=35),
        use_container_width=True,
    )
with right:
    st.plotly_chart(
        box_by_category(view_df, "product_category", numeric_choice, f"{numeric_choice} by Product Category"),
        use_container_width=True,
    )

st.subheader("Relationship Explorer")
rel1, rel2, rel3 = st.columns(3)
with rel1:
    x_col = st.selectbox("X variable", options=NUMERIC_COLUMNS, index=0, key="rel_x")
with rel2:
    y_col = st.selectbox("Y variable", options=NUMERIC_COLUMNS, index=6, key="rel_y")
with rel3:
    color_col = st.selectbox(
        "Color by",
        options=["None", "product_category", "customer_country", "traffic_source", "payment_method"],
        index=1,
    )

st.plotly_chart(
    scatter_with_trend(view_df, x_col, y_col, None if color_col == "None" else color_col, f"{y_col} vs {x_col}"),
    use_container_width=True,
)

st.subheader("Returns, Pricing, and Geographic Diagnostics")
diag_a, diag_b = st.columns(2)

with diag_a:
    st.plotly_chart(return_rate_heatmap(view_df), use_container_width=True)
with diag_b:
    metric = st.selectbox("Map metric", options=["revenue", "profit"], index=0)
    st.plotly_chart(country_map(view_df, metric=metric, title=f"{metric.title()} by Country"), use_container_width=True)

st.subheader("Category and Channel Performance")
cat_perf = (
    view_df.groupby(["product_category", "traffic_source"], observed=True)
    .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), return_rate=("is_returned", "mean"))
    .reset_index()
)
cat_perf["return_rate"] = cat_perf["return_rate"] * 100

st.plotly_chart(
    grouped_bar(cat_perf, x="product_category", y="revenue", color="traffic_source", title="Revenue by Category and Traffic Source"),
    use_container_width=True,
)

st.plotly_chart(
    grouped_bar(cat_perf, x="product_category", y="return_rate", color="traffic_source", title="Return Rate (%) by Category and Traffic Source"),
    use_container_width=True,
)

st.subheader("Correlation Structure")
numeric_for_corr = [c for c in NUMERIC_COLUMNS if c in view_df.columns]
st.plotly_chart(
    correlation_heatmap(view_df, numeric_for_corr, "Numeric Correlation Heatmap"),
    use_container_width=True,
)

st.subheader("Documented Findings and Recommendations")
kpis = compute_kpis(view_df)

top_category = (
    view_df.groupby("product_category", observed=True)["revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(1)
)
top_country = (
    view_df.groupby("customer_country", observed=True)["revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(1)
)
highest_return_category = (
    view_df.groupby("product_category", observed=True)["is_returned"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .head(1)
)
best_channel = (
    view_df.groupby("traffic_source", observed=True)
    .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
    .assign(margin_pct=lambda x: (x["profit"] / x["revenue"]) * 100)
    .sort_values("margin_pct", ascending=False)
    .head(1)
)

monthly_trend = monthly_df.sort_values("order_date")
first_revenue = float(monthly_trend["revenue"].iloc[0])
last_revenue = float(monthly_trend["revenue"].iloc[-1])
growth_pct = ((last_revenue - first_revenue) / first_revenue * 100) if first_revenue else 0.0
volatility = float(monthly_trend["revenue"].std()) if len(monthly_trend) > 1 else 0.0

doc_markdown = f"""
## Data Analysis Documentation

### 1) Scope and Methodology
- Unit of analysis: order-level ecommerce transactions.
- Time window analyzed: {report.date_min.date()} to {report.date_max.date()}.
- Records analyzed after active filters: {report.row_count:,} rows.
- Features covered: pricing, discounting, channel, geography, rating, returns, revenue, and profit.

### 2) Executive Summary
- Total revenue in current slice: ${kpis['total_revenue']:,.2f}.
- Total profit in current slice: ${kpis['total_profit']:,.2f}.
- Average order value: ${kpis['avg_order_value']:,.2f}.
- Overall return rate: {kpis['return_rate_pct']:.2f}%.
- Overall profit margin: {kpis['profit_margin_pct']:.2f}%.

### 3) Key Findings
- Top revenue category: **{top_category.index[0]}** (${float(top_category.iloc[0]):,.2f}).
- Top revenue country: **{top_country.index[0]}** (${float(top_country.iloc[0]):,.2f}).
- Highest return-risk category: **{highest_return_category.index[0]}** ({float(highest_return_category.iloc[0]):.2f}% returns).
- Best margin channel: **{best_channel.index[0]}** ({float(best_channel['margin_pct'].iloc[0]):.2f}% margin).
- Revenue trend change from first to last month in filtered range: {growth_pct:.2f}%.
- Monthly revenue volatility (std dev): ${volatility:,.2f}.

### 4) Business Interpretation
- High-return categories are likely candidates for quality checks, product content improvements, or policy adjustments.
- High-margin channels should receive budget protection and potentially incremental spend tests.
- If growth is positive but volatility is high, demand planning and inventory buffers are strategic priorities.

### 5) Recommended ML Opportunities
- **Return risk scoring** at order time to reduce avoidable returns.
- **Profit prediction** before discount approval to preserve margin.
- **Revenue/order forecasting** for inventory and marketing planning.
- **Scenario optimization** for discount and shipping policy trade-offs.

### 6) Data Limitations and Risks
- Observational data can hide confounders; causal claims require experiments.
- Current dataset size is suitable for prototype decisions but should be expanded for production-grade robustness.
- Derived fields (revenue/profit/discounted_price) should be excluded from certain training targets to avoid leakage.
"""

st.markdown(doc_markdown)
st.download_button(
    "Download EDA documentation",
    data=doc_markdown.encode("utf-8"),
    file_name="eda_documentation.md",
    mime="text/markdown",
)

st.subheader("Interactive Data Explorer")
sample_size = st.slider("Rows to display", min_value=20, max_value=min(500, len(view_df)), value=min(120, len(view_df)), step=10)
show_cols = st.multiselect("Columns", options=list(view_df.columns), default=list(view_df.columns)[:12])
if show_cols:
    preview = view_df[show_cols].sort_values("order_date", ascending=False).head(sample_size)
    st.dataframe(preview, use_container_width=True)

    csv = preview.to_csv(index=False).encode("utf-8")
    st.download_button("Download preview as CSV", data=csv, file_name="filtered_preview.csv", mime="text/csv")
else:
    st.info("Select at least one column to view table preview.")
