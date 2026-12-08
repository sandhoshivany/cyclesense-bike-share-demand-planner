"""Chronological preprocessing and leakage-safe data splitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.data.loader import load_raw_data
from src.data.validation import build_timestamp_series, validate_processed_dataframe
from src.utils.config import (
    PROCESSED_HOUR_CSV,
    PROCESSED_HOUR_PARQUET,
    RAW_HOUR_CSV,
    TARGET_COLUMN,
    TEST_DAYS,
    VALIDATION_DAYS,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ChronologicalSplitInfo:
    """Metadata describing strict chronological train/val/test partitions."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_rows: int
    val_rows: int
    test_rows: int
    pre_test_rows: int
    test_days: int
    val_days: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "train_start": str(self.train_start),
            "train_end": str(self.train_end),
            "val_start": str(self.val_start),
            "val_end": str(self.val_end),
            "test_start": str(self.test_start),
            "test_end": str(self.test_end),
            "train_rows": self.train_rows,
            "val_rows": self.val_rows,
            "test_rows": self.test_rows,
            "pre_test_rows": self.pre_test_rows,
            "test_days": self.test_days,
            "val_days": self.val_days,
        }


def preprocess_raw_data(
    raw_df: pd.DataFrame,
    reindex_hourly: bool = True,
) -> pd.DataFrame:
    """Clean raw UCI hour.csv, build DatetimeIndex, sort, and optionally align to hourly grid.

    When ``reindex_hourly=True``, missing hourly timestamps in the raw dataset are
    inserted onto a regular 1-hour grid with ``is_observed=False`` and
    ``cnt_observed=NaN``. A strictly causal fallback column ``cnt_causal_filled``
    is also created using ONLY past observations (never future interpolation),
    so lag computations and SARIMA stay completely leakage-free.
    """
    df = raw_df.copy()
    df["timestamp"] = build_timestamp_series(df)

    # Sort chronologically and drop duplicate timestamps if present
    df = df.sort_values("timestamp", kind="mergesort")
    dup_count = int(df["timestamp"].duplicated().sum())
    if dup_count > 0:
        logger.warning("Dropping %d duplicate timestamp records (keeping first).", dup_count)
        df = df.drop_duplicates(subset=["timestamp"], keep="first")

    df = df.set_index("timestamp")
    df.index.name = "timestamp"
    df["is_observed"] = True

    if reindex_hourly:
        full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="h")
        full_index.name = "timestamp"
        df = df.reindex(full_index)
        df["is_observed"] = df["is_observed"].eq(True)

        # Deterministic calendar fields can always be reconstructed for missing grid hours
        df["dteday"] = df.index.strftime("%Y-%m-%d")
        df["hr"] = df.index.hour.astype(int)
        # pandas dayofweek: Mon=0..Sun=6 -> UCI weekday: Sun=0, Mon=1..Sat=6
        df["weekday"] = ((df.index.dayofweek + 1) % 7).astype(int)
        df["mnth"] = df.index.month.astype(int)
        df["yr"] = (df.index.year - df.index.year.min()).astype(int)

        # Derive holiday/workingday/season deterministically if missing on a grid gap
        if df["holiday"].isna().any():
            date_holiday = df.groupby("dteday")["holiday"].transform("first").fillna(0)
            df["holiday"] = df["holiday"].fillna(date_holiday).astype(int)
        else:
            df["holiday"] = df["holiday"].astype(int)

        if df["season"].isna().any():
            date_season = df.groupby("dteday")["season"].transform("first").ffill().fillna(1)
            df["season"] = df["season"].fillna(date_season).astype(int)
        else:
            df["season"] = df["season"].astype(int)

        df["workingday"] = np.where(
            (df["weekday"].isin([0, 6])) | (df["holiday"] == 1), 0, 1
        ).astype(int)

        # Preserve raw observed target as cnt, and build causal-only filled series for lags/SARIMA
        # Causal fill uses same-hour 7 days ago -> 1 day ago -> forward fill (never future, never silent 0!)
        causal_series = df[TARGET_COLUMN].copy()
        if causal_series.isna().any():
            lag_168_fill = causal_series.shift(168)
            lag_24_fill = causal_series.shift(24)
            causal_series = causal_series.fillna(lag_168_fill).fillna(lag_24_fill).ffill()
        df["cnt_causal_filled"] = causal_series.astype(float)
    else:
        df["cnt_causal_filled"] = df[TARGET_COLUMN].astype(float)

    validate_processed_dataframe(df)
    return df


def split_chronological(
    df: pd.DataFrame,
    test_days: int = TEST_DAYS,
    val_days: int = VALIDATION_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ChronologicalSplitInfo]:
    """Split hourly dataframe into strict chronological train, validation, and test sets.

    The test set consists of the final ``test_days`` full calendar days.
    The validation set consists of the ``val_days`` full calendar days immediately preceding test.
    The training set consists of all observations strictly before validation.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or not df.index.is_monotonic_increasing:
        raise ValueError("Dataframe must be sorted with a DatetimeIndex before splitting.")

    last_day = df.index.max().normalize()
    test_start = last_day - pd.Timedelta(days=test_days - 1)
    val_end = test_start - pd.Timedelta(hours=1)
    val_start = test_start - pd.Timedelta(days=val_days)
    train_end = val_start - pd.Timedelta(hours=1)

    train_df = df.loc[df.index <= train_end].copy()
    val_df = df.loc[(df.index >= val_start) & (df.index <= val_end)].copy()
    test_df = df.loc[df.index >= test_start].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological splits are empty.")

    # Verify strict temporal separation
    assert train_df.index.max() < val_df.index.min()
    assert val_df.index.max() < test_df.index.min()

    info = ChronologicalSplitInfo(
        train_start=train_df.index.min(),
        train_end=train_df.index.max(),
        val_start=val_df.index.min(),
        val_end=val_df.index.max(),
        test_start=test_df.index.min(),
        test_end=test_df.index.max(),
        train_rows=int(len(train_df)),
        val_rows=int(len(val_df)),
        test_rows=int(len(test_df)),
        pre_test_rows=int(len(train_df) + len(val_df)),
        test_days=int(test_df.index.normalize().nunique()),
        val_days=int(val_df.index.normalize().nunique()),
    )
    return train_df, val_df, test_df, info


def load_and_prepare_data(
    raw_path: Path = RAW_HOUR_CSV,
    save_processed: bool = True,
    reindex_hourly: bool = True,
) -> pd.DataFrame:
    """Load raw UCI data, run preprocessing, and persist processed artifacts."""
    raw_df = load_raw_data(raw_path, download_if_missing=True)
    processed_df = preprocess_raw_data(raw_df, reindex_hourly=reindex_hourly)

    if save_processed:
        PROCESSED_HOUR_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        processed_df.to_parquet(PROCESSED_HOUR_PARQUET)
        try:
            processed_df.to_csv(PROCESSED_HOUR_CSV)
        except PermissionError as exc:
            logger.warning("Skipping CSV overwrite (%s); parquet saved cleanly: %s", PROCESSED_HOUR_CSV, exc)
        logger.info("Saved processed dataset to %s and %s", PROCESSED_HOUR_PARQUET, PROCESSED_HOUR_CSV)

    return processed_df
