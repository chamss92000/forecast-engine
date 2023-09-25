"""
Feature engineering for the retail demand forecasting pipeline.
Generates calendar, promotional, and behavioral features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


FRENCH_PUBLIC_HOLIDAYS = [
    "01-01", "05-01", "05-08", "07-14", "08-15",
    "11-01", "11-11", "12-25",
]


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    md = dt.dt.strftime("%m-%d")
    df["is_public_holiday"] = md.isin(FRENCH_PUBLIC_HOLIDAYS).astype(int)
    df["days_to_holiday"] = df["is_public_holiday"].rolling(14, min_periods=1).apply(
        lambda x: next((i for i, v in enumerate(x[::-1]) if v == 1), 14), raw=False
    ).fillna(14).astype(int)
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "sales_qty",
    lags: list[int] | None = None,
) -> pd.DataFrame:
    if lags is None:
        lags = [1, 2, 3, 7, 14, 21, 28]
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}d"] = df[target_col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "sales_qty",
    windows: list[int] | None = None,
) -> pd.DataFrame:
    if windows is None:
        windows = [7, 14, 28]
    df = df.copy()
    for w in windows:
        df[f"rolling_mean_{w}d"] = df[target_col].shift(1).rolling(w).mean()
        df[f"rolling_std_{w}d"] = df[target_col].shift(1).rolling(w).std()
        df[f"rolling_max_{w}d"] = df[target_col].shift(1).rolling(w).max()
    return df


def add_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode promotional signals: markdown depth, display type, flyer presence."""
    df = df.copy()
    if "markdown_pct" in df.columns:
        df["has_promo"] = (df["markdown_pct"] > 0).astype(int)
        df["promo_depth_bucket"] = pd.cut(
            df["markdown_pct"].fillna(0),
            bins=[-1, 0, 10, 25, 50, 100],
            labels=[0, 1, 2, 3, 4],
        ).astype(int)
    if "display_type" in df.columns:
        df = pd.get_dummies(df, columns=["display_type"], prefix="display", drop_first=True)
    return df


def build_feature_matrix(df: pd.DataFrame, target_col: str = "sales_qty") -> pd.DataFrame:
    """Full feature engineering pipeline."""
    df = add_calendar_features(df)
    df = add_lag_features(df, target_col=target_col)
    df = add_rolling_features(df, target_col=target_col)
    df = add_promo_features(df)
    return df.dropna()
