from __future__ import annotations

from typing import Dict, List

import pandas as pd
import streamlit as st


THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Manrope:wght@400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

h1, h2, h3 {
    font-family: 'Fraunces', serif !important;
    letter-spacing: 0.2px;
}

.kpi-card {
    background: linear-gradient(145deg, #fff7df 0%, #f6eed8 45%, #eef6ea 100%);
    border: 1px solid #dccf9c;
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
}
</style>
"""


def render_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_sidebar_filters(df: pd.DataFrame, key_prefix: str = "global") -> Dict[str, List[str]]:
    st.sidebar.header("Global Filters")

    min_date = df["order_date"].min().date()
    max_date = df["order_date"].max().date()

    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"{key_prefix}_date_range",
    )

    # date_input may return a single date if user clears one side; normalize it.
    if not isinstance(date_range, tuple):
        date_range = (min_date, max_date)

    categories = st.sidebar.multiselect(
        "Product Categories",
        options=sorted(df["product_category"].astype(str).unique().tolist()),
        default=[],
        key=f"{key_prefix}_categories",
    )

    countries = st.sidebar.multiselect(
        "Countries",
        options=sorted(df["customer_country"].astype(str).unique().tolist()),
        default=[],
        key=f"{key_prefix}_countries",
    )

    traffic_sources = st.sidebar.multiselect(
        "Traffic Sources",
        options=sorted(df["traffic_source"].astype(str).unique().tolist()),
        default=[],
        key=f"{key_prefix}_traffic",
    )

    return {
        "date_range": date_range,
        "categories": categories,
        "countries": countries,
        "traffic_sources": traffic_sources,
    }
