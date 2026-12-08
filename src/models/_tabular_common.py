"""Shared leakage-safe helpers for tabular sklearn tree forecasters."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.features.feature_engineering import FeatureConfig, build_features
from src.utils.config import FORECAST_HORIZON_HOURS, TARGET_COLUMN


def prepare_tabular_training_data(
    train_df: pd.DataFrame,
    feature_config: FeatureConfig,
    train_window_days: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, List[str]]:
    """Build leakage-safe X_train, y_train strictly on observed pre-test target rows."""
    train_end = train_df.index.max()
    X_all, feat_cols = build_features(train_df, config=feature_config, forecast_origin=train_end)
    y_all = train_df[TARGET_COLUMN]
    valid_mask = y_all.notna() & X_all.notna().all(axis=1)
    if train_window_days is not None:
        cutoff = train_end - pd.Timedelta(days=int(train_window_days))
        valid_mask = valid_mask & (train_df.index > cutoff)
    X_train = X_all.loc[valid_mask]
    y_train = y_all.loc[valid_mask].astype(float)
    train_valid_df = train_df.loc[valid_mask].copy()
    return X_train, y_train, train_valid_df, list(feat_cols)


def compute_tabular_training_artifacts(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_valid_df: pd.DataFrame,
    feature_names: List[str],
    random_state: int,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, float]]:
    """Compute background sample, pre-test reference stats, and permutation importance."""
    sample_size = min(250, len(X_train))
    background_features = X_train.sample(n=sample_size, random_state=random_state).copy()

    training_stats = {
        "n_samples": int(len(X_train)),
        "train_start": str(X_train.index.min()),
        "train_end": str(X_train.index.max()),
        "target_mean": float(y_train.mean()),
        "target_std": float(y_train.std()),
        "target_q05": float(y_train.quantile(0.05)),
        "target_q95": float(y_train.quantile(0.95)),
        "target_q99": float(y_train.quantile(0.99)),
        "comparable_hour_means": (
            train_valid_df.groupby(["workingday", "hr"])[TARGET_COLUMN].mean().to_dict()
        ),
        "comparable_day_totals": (
            train_valid_df.groupby([train_valid_df.index.normalize(), "workingday"])[TARGET_COLUMN]
            .sum()
            .groupby("workingday")
            .mean()
            .to_dict()
        ),
    }

    tail_n = min(1000, len(X_train))
    perm = permutation_importance(
        estimator,
        X_train.iloc[-tail_n:],
        y_train.iloc[-tail_n:],
        n_repeats=5,
        random_state=random_state,
        n_jobs=1,
    )
    feature_importances = {
        col: float(imp)
        for col, imp in sorted(
            zip(feature_names, perm.importances_mean),
            key=lambda x: x[1],
            reverse=True,
        )
    }
    return background_features, training_stats, feature_importances


def build_tabular_day_features(
    full_df: pd.DataFrame,
    target_date: pd.Timestamp,
    feature_config: FeatureConfig,
    feature_names: List[str],
    weather_override: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build 24-row origin-safe feature matrix for target_date strictly <= D-1 23:00 (plus optional weather scenario)."""
    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    if feature_config.include_rolling or feature_config.include_momentum or feature_config.lag_mode in {"full", "lag_24_48_168_336"}:
        lookback_days = max(35, feature_config.history_window_days + 7)
    elif feature_config.lag_mode in {"lag_168", "lag_24_168", "lag_24_48_168", "multi_lag"}:
        lookback_days = 10
    elif feature_config.lag_mode in {"lag_24", "lag_24_48"}:
        lookback_days = 5
    else:
        lookback_days = 2
    history_slice_start = target_day - pd.Timedelta(days=lookback_days)
    day_end = target_day + pd.Timedelta(hours=FORECAST_HORIZON_HOURS - 1)

    window_df = full_df.loc[(full_df.index >= history_slice_start) & (full_df.index <= day_end)].copy()
    X_window, _ = build_features(
        window_df,
        config=feature_config,
        forecast_origin=forecast_origin,
    )
    X_day = X_window.loc[(X_window.index >= target_day) & (X_window.index <= day_end)].copy()
    if len(X_day) != FORECAST_HORIZON_HOURS:
        raise ValueError(f"Expected 24 hourly rows for {target_day.date()}, got {len(X_day)}")
    if weather_override is not None and not weather_override.empty:
        wx_indexed = weather_override.set_index("hr") if "hr" in weather_override.columns else weather_override
        for wx_col in ["wx_temp", "wx_hum", "wx_windspeed", "wx_weathersit"]:
            if wx_col in X_day.columns and wx_col in wx_indexed.columns:
                X_day[wx_col] = X_day.index.hour.map(wx_indexed[wx_col].to_dict()).astype(float)
    return X_day[feature_names]


def format_tabular_day_predictions(
    X_day: pd.DataFrame,
    preds: np.ndarray,
    target_day: pd.Timestamp,
    forecast_origin: pd.Timestamp,
    model_key: str,
    display_name: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": X_day.index,
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "hr": X_day.index.hour.astype(int),
            "forecast_origin": forecast_origin,
            "model_key": model_key,
            "model_name": display_name,
            "predicted_demand": np.clip(preds, 0.0, None).astype(float),
        }
    )
