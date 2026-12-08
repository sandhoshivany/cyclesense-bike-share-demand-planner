"""Strict future-data leakage prevention tests."""

import numpy as np
import pandas as pd

from src.data.loader import load_raw_data
from src.data.preprocessing import preprocess_raw_data
from src.features.feature_engineering import FeatureConfig, build_features
from src.forecasting.rolling_forecaster import mask_future_observations
from src.utils.config import LEAKY_TARGET_BREAKDOWN_COLUMNS, REALIZED_WEATHER_COLUMNS, TARGET_COLUMN


def test_features_invariant_to_future_target_mutation():
    raw_df = load_raw_data(download_if_missing=False).tail(1500)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    target_day = processed.index.normalize().unique()[-5]
    forecast_origin = target_day - pd.Timedelta(hours=1)

    cfg = FeatureConfig(history_window_days=28, lag_mode="full", include_rolling=True)
    X_clean, _ = build_features(processed, config=cfg, forecast_origin=forecast_origin)

    # Corrupt ALL target observations strictly after forecast_origin (on target_day and later)
    corrupted = processed.copy()
    corrupted.loc[corrupted.index > forecast_origin, TARGET_COLUMN] = 888888.0
    corrupted.loc[corrupted.index > forecast_origin, "cnt_causal_filled"] = 888888.0
    X_corrupted, _ = build_features(corrupted, config=cfg, forecast_origin=forecast_origin)

    day_mask = (X_clean.index >= target_day) & (X_clean.index <= target_day + pd.Timedelta(hours=23))
    assert np.allclose(
        X_clean.loc[day_mask].to_numpy(dtype=float),
        X_corrupted.loc[day_mask].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_no_realized_weather_or_breakdown_columns_in_features():
    raw_df = load_raw_data(download_if_missing=False).tail(900)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    X, cols = build_features(processed, config=FeatureConfig())
    forbidden = set(REALIZED_WEATHER_COLUMNS + LEAKY_TARGET_BREAKDOWN_COLUMNS + [TARGET_COLUMN, "cnt_causal_filled"])
    assert forbidden.isdisjoint(cols)
    assert forbidden.isdisjoint(X.columns)


def test_mask_future_observations_preserves_calendar_and_masks_target_weather():
    raw_df = load_raw_data(download_if_missing=False).tail(300)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    origin = processed.index[-48]
    masked = mask_future_observations(processed, origin)

    future = masked.loc[masked.index > origin]
    assert future[TARGET_COLUMN].isna().all()
    assert future["cnt_causal_filled"].isna().all()
    for col in REALIZED_WEATHER_COLUMNS:
        assert future[col].isna().all()
    assert future["hr"].notna().all()
    assert future["workingday"].notna().all()
