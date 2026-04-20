from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.config import CATEGORICAL_COLUMNS, DATA_PATH, REQUIRED_COLUMNS


@dataclass(frozen=True)
class DataQualityReport:
    row_count: int
    column_count: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    duplicate_rows: int
    missing_cells: int


def _validate_schema(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset schema mismatch. Missing columns: {missing}")


@st.cache_data(show_spinner=False)
def load_data(path: str | None = None) -> pd.DataFrame:
    source = path or str(DATA_PATH)
    df = pd.read_csv(source)
    _validate_schema(df)

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    if df["order_date"].isna().any():
        bad_count = int(df["order_date"].isna().sum())
        raise ValueError(f"Found {bad_count} rows with invalid order_date values.")

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    # Keep binary as integer for model training and easy rate calculations.
    df["is_returned"] = df["is_returned"].astype(int)

    return df


def get_data_quality_report(df: pd.DataFrame) -> DataQualityReport:
    return DataQualityReport(
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        date_min=df["order_date"].min(),
        date_max=df["order_date"].max(),
        duplicate_rows=int(df.duplicated().sum()),
        missing_cells=int(df.isna().sum().sum()),
    )


def build_column_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        sample = df[col].iloc[0]
        rows.append(
            {
                "column": col,
                "dtype": dtype,
                "unique_values": int(df[col].nunique(dropna=True)),
                "example": str(sample),
            }
        )
    return pd.DataFrame(rows)


def summarize_numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include=["number"]).describe().T
