"""Feature engineering correctness tests."""

import numpy as np
import pandas as pd

from src.data.loader import load_raw_data
from src.data.preprocessing import preprocess_raw_data
from src.features.feature_engineering import FeatureConfig, build_features


def test_feature_dimensions_and_cyclical_bounds():
    raw_df = load_raw_data(download_if_missing=False).head(800)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    cfg = FeatureConfig(history_window_days=28, lag_mode="full", include_rolling=True)
    X, cols = build_features(processed, config=cfg)
    assert list(X.columns) == cols
    assert len(X) == len(processed)
    assert X["hr_sin"].between(-1.0, 1.0).all()
    assert X["hr_cos"].between(-1.0, 1.0).all()


def test_lag_values_match_exact_historical_timestamps():
    raw_df = load_raw_data(download_if_missing=False).head(500)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    X, _ = build_features(processed, config=FeatureConfig())

    probe_ts = processed.index[300]
    expected_lag_24 = processed.loc[probe_ts - pd.Timedelta(hours=24), "cnt_causal_filled"]
    expected_lag_168 = processed.loc[probe_ts - pd.Timedelta(hours=168), "cnt_causal_filled"]
    assert np.isclose(X.loc[probe_ts, "lag_24"], expected_lag_24)
    assert np.isclose(X.loc[probe_ts, "lag_168"], expected_lag_168)


def test_rolling_mean_24_uses_previous_day_only():
    raw_df = load_raw_data(download_if_missing=False).head(300)
    processed = preprocess_raw_data(raw_df, reindex_hourly=True)
    X, _ = build_features(processed, config=FeatureConfig())

    # Pick day 5 at 08:00 -> rolling_mean_24 must equal mean of day 4 (00:00..23:00)
    target_ts = processed.index.normalize().unique()[5] + pd.Timedelta(hours=8)
    prev_day = target_ts.normalize() - pd.Timedelta(days=1)
    prev_day_vals = processed.loc[
        (processed.index >= prev_day) & (processed.index < prev_day + pd.Timedelta(days=1)),
        "cnt_causal_filled",
    ]
    assert np.isclose(X.loc[target_ts, "rolling_mean_24"], prev_day_vals.mean())
