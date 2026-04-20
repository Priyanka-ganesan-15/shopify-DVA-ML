from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["order_year"] = out["order_date"].dt.year
    out["order_month"] = out["order_date"].dt.month
    out["order_month_name"] = out["order_date"].dt.month_name()
    out["order_quarter"] = out["order_date"].dt.quarter
    out["order_weekday"] = out["order_date"].dt.day_name()

    denom = out["revenue"].replace(0, np.nan)
    out["profit_margin_pct"] = (out["profit"] / denom) * 100
    out["profit_margin_pct"] = out["profit_margin_pct"].replace([np.inf, -np.inf], np.nan)

    out["avg_item_value"] = out["revenue"] / out["quantity"].replace(0, np.nan)
    out["return_label"] = out["is_returned"].map({0: "Not Returned", 1: "Returned"})

    return out


def apply_filters(df: pd.DataFrame, filters: Dict[str, Iterable]) -> pd.DataFrame:
    out = df.copy()

    date_start, date_end = filters["date_range"]
    out = out[(out["order_date"] >= pd.Timestamp(date_start)) & (out["order_date"] <= pd.Timestamp(date_end))]

    if filters["categories"]:
        out = out[out["product_category"].isin(filters["categories"])]

    if filters["countries"]:
        out = out[out["customer_country"].isin(filters["countries"])]

    if filters["traffic_sources"]:
        out = out[out["traffic_source"].isin(filters["traffic_sources"])]

    return out


def compute_kpis(df: pd.DataFrame) -> Dict[str, float]:
    total_orders = float(df.shape[0])
    total_revenue = float(df["revenue"].sum())
    total_profit = float(df["profit"].sum())

    return {
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "total_profit": total_profit,
        "avg_order_value": total_revenue / total_orders if total_orders else 0.0,
        "avg_profit": total_profit / total_orders if total_orders else 0.0,
        "profit_margin_pct": (total_profit / total_revenue * 100) if total_revenue else 0.0,
        "return_rate_pct": float(df["is_returned"].mean() * 100) if total_orders else 0.0,
    }


def monthly_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.set_index("order_date")
        .resample("MS")
        .agg(
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "count"),
            avg_rating=("rating", "mean"),
            return_rate=("is_returned", "mean"),
        )
        .reset_index()
    )
    out["return_rate"] = out["return_rate"] * 100
    return out
