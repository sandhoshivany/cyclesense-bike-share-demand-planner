"""Dataset inspection and quality validation utilities."""

from typing import Any, Dict

import pandas as pd

from src.utils.config import REQUIRED_RAW_COLUMNS, TARGET_COLUMN


def build_timestamp_series(df: pd.DataFrame) -> pd.Series:
    """Construct hourly datetime timestamps from dteday and hr columns."""
    return pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"].astype(int), unit="h")


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive data inspection and quality checks."""
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for inspection: {missing_cols}")

    ts = build_timestamp_series(df)
    is_monotonic = bool(ts.is_monotonic_increasing)

    sorted_ts = ts.sort_values()
    full_grid = pd.date_range(start=sorted_ts.min(), end=sorted_ts.max(), freq="h")
    observed_set = pd.DatetimeIndex(sorted_ts.unique())
    missing_timestamps = full_grid.difference(observed_set)

    duplicate_rows = int(df.duplicated().sum())
    duplicate_timestamps = int(ts.duplicated().sum())

    target = df[TARGET_COLUMN]
    target_summary = {
        "count": int(target.count()),
        "mean": float(target.mean()),
        "std": float(target.std()),
        "min": float(target.min()),
        "q25": float(target.quantile(0.25)),
        "median": float(target.median()),
        "q75": float(target.quantile(0.75)),
        "q95": float(target.quantile(0.95)),
        "max": float(target.max()),
        "negative_count": int((target < 0).sum()),
    }

    missing_by_gap = pd.Series(missing_timestamps).to_frame(name="timestamp")
    if not missing_by_gap.empty:
        missing_by_gap["date"] = missing_by_gap["timestamp"].dt.date.astype(str)
        missing_dates_counts = (
            missing_by_gap.groupby("date").size().sort_values(ascending=False).to_dict()
        )
    else:
        missing_dates_counts = {}

    return {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "total_missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "duplicate_timestamps": duplicate_timestamps,
        "unique_values": {col: int(df[col].nunique()) for col in df.columns},
        "date_range": {
            "start": str(sorted_ts.min()),
            "end": str(sorted_ts.max()),
            "calendar_days": int((sorted_ts.max().normalize() - sorted_ts.min().normalize()).days + 1),
            "expected_hourly_rows": int(len(full_grid)),
            "observed_unique_hours": int(len(observed_set)),
            "missing_hourly_timestamps": int(len(missing_timestamps)),
        },
        "missing_hours_by_date": missing_dates_counts,
        "is_chronologically_sorted": is_monotonic,
        "target_summary": target_summary,
        "head_records": df.head(5),
        "tail_records": df.tail(5),
        "statistical_summary": df.describe().T,
    }


def validate_processed_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Verify invariants on the preprocessed hourly dataframe."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Processed dataframe must use a DatetimeIndex.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Processed dataframe index must be strictly chronologically sorted.")
    if df.index.duplicated().any():
        raise ValueError("Processed dataframe index contains duplicate timestamps.")
    if (df[TARGET_COLUMN].dropna() < 0).any():
        raise ValueError("Target column contains negative rental counts.")

    return {
        "valid": True,
        "rows": int(len(df)),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "is_monotonic": True,
        "duplicate_index_count": 0,
        "missing_target_count": int(df[TARGET_COLUMN].isna().sum()),
    }
