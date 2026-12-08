"""Data loading, validation, and preprocessing tests."""

import pandas as pd

from src.data.loader import load_raw_data
from src.data.preprocessing import preprocess_raw_data, split_chronological
from src.data.validation import inspect_dataset
from src.utils.config import REQUIRED_RAW_COLUMNS


def test_raw_dataset_loads_with_required_columns():
    raw_df = load_raw_data(download_if_missing=False)
    assert not raw_df.empty
    assert all(col in raw_df.columns for col in REQUIRED_RAW_COLUMNS)


def test_dataset_inspection_and_ordering():
    raw_df = load_raw_data(download_if_missing=False)
    info = inspect_dataset(raw_df)
    assert info["shape"]["rows"] == len(raw_df)
    assert info["total_missing_values"] == 0
    assert info["is_chronologically_sorted"] is True
    assert info["target_summary"]["negative_count"] == 0


def test_duplicate_handling_and_missing_hour_reindexing():
    raw_df = load_raw_data(download_if_missing=False).head(200).copy()
    # Inject a duplicate row intentionally
    dup_df = pd.concat([raw_df, raw_df.iloc[[5]]], ignore_index=True)
    processed = preprocess_raw_data(dup_df, reindex_hourly=True)
    assert not processed.index.duplicated().any()
    assert processed.index.is_monotonic_increasing
    assert processed["cnt_causal_filled"].isna().sum() == 0


def test_chronological_split_sizes():
    raw_df = load_raw_data(download_if_missing=False)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    train_df, val_df, test_df, info = split_chronological(processed)
    assert info.test_days == 28
    assert info.val_days == 28
    assert len(test_df) == 28 * 24
    assert train_df.index.max() < val_df.index.min()
    assert val_df.index.max() < test_df.index.min()
