from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def dual_axis_monthly_chart(monthly_df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly_df["order_date"],
            y=monthly_df["orders"],
            name="Orders",
            marker_color="#3f7d58",
            opacity=0.7,
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["order_date"],
            y=monthly_df["revenue"],
            name="Revenue",
            mode="lines+markers",
            line=dict(color="#d06f3b", width=3),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        legend=dict(orientation="h", y=1.12),
        yaxis=dict(title="Revenue"),
        yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return fig


def histogram(df: pd.DataFrame, column: str, title: str, bins: int = 30) -> go.Figure:
    fig = px.histogram(df, x=column, nbins=bins, title=title, color_discrete_sequence=["#1f6f8b"])
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    return fig


def box_by_category(df: pd.DataFrame, category: str, value: str, title: str) -> go.Figure:
    fig = px.box(
        df,
        x=category,
        y=value,
        color=category,
        title=title,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def grouped_bar(df: pd.DataFrame, x: str, y: str, color: str | None, title: str) -> go.Figure:
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        title=title,
        barmode="group",
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    return fig


def scatter_with_trend(df: pd.DataFrame, x: str, y: str, color: str | None, title: str) -> go.Figure:
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        trendline="ols",
        title=title,
        opacity=0.65,
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    return fig


def correlation_heatmap(df: pd.DataFrame, columns: list[str], title: str) -> go.Figure:
    corr = df[columns].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=title,
    )
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    return fig


def return_rate_heatmap(df: pd.DataFrame) -> go.Figure:
    pivot = (
        df.groupby(["product_category", "customer_country"], observed=True)["is_returned"]
        .mean()
        .mul(100)
        .reset_index()
    )
    heat = pivot.pivot(index="product_category", columns="customer_country", values="is_returned")

    fig = px.imshow(
        heat,
        text_auto=".1f",
        color_continuous_scale="YlOrRd",
        title="Return Rate (%) by Category and Country",
    )
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    return fig


def country_map(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    agg = df.groupby("customer_country", observed=True)[metric].sum().reset_index()
    fig = px.choropleth(
        agg,
        locations="customer_country",
        locationmode="country names",
        color=metric,
        color_continuous_scale="Sunsetdark",
        title=title,
    )
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    return fig
