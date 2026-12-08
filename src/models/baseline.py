"""Seasonal-naive baseline forecaster (same hour one week earlier)."""

import time
from typing import Dict

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.utils.config import FORECAST_HORIZON_HOURS, TARGET_COLUMN


class SeasonalNaiveBaseline(BaseForecaster):
    """Predicts hour h on day D as observed demand at hour h on day D-7 (lag_168)."""

    model_key = "seasonal_naive"
    display_name = "Seasonal-Naive Baseline (t - 168h)"
    complexity_label = "Minimal (No ML)"

    def __init__(self) -> None:
        super().__init__()
        self.comparable_hour_means: Dict[tuple, float] = {}
        self.global_hour_means: Dict[int, float] = {}

    def fit(self, train_df: pd.DataFrame) -> "SeasonalNaiveBaseline":
        """Compute training-only reference averages for baseline explanations (no ML training)."""
        t0 = time.perf_counter()
        obs = train_df.dropna(subset=[TARGET_COLUMN]).copy()
        self.comparable_hour_means = (
            obs.groupby(["workingday", "hr"])[TARGET_COLUMN].mean().to_dict()
        )
        self.global_hour_means = obs.groupby("hr")[TARGET_COLUMN].mean().to_dict()
        self.train_runtime_sec = float(time.perf_counter() - t0)
        self.is_fitted = True
        return self

    def predict_day(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Generate 24 hourly predictions for target_date using only data <= D-1 23:00."""
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)

        day_start = target_day
        day_end = target_day + pd.Timedelta(hours=FORECAST_HORIZON_HOURS - 1)
        target_hours = pd.date_range(start=day_start, end=day_end, freq="h")

        source_col = "cnt_causal_filled" if "cnt_causal_filled" in full_df.columns else TARGET_COLUMN
        allowed_history = full_df.loc[full_df.index <= forecast_origin, source_col]

        preds = []
        lag_sources = []
        for ts in target_hours:
            lag_ts = ts - pd.Timedelta(hours=168)
            if lag_ts in allowed_history.index and pd.notna(allowed_history.loc[lag_ts]):
                val = float(allowed_history.loc[lag_ts])
                source_used = "lag_168"
            else:
                # Causal fallback if D-7 is before series start
                lag_24_ts = ts - pd.Timedelta(hours=24)
                if lag_24_ts in allowed_history.index and pd.notna(allowed_history.loc[lag_24_ts]):
                    val = float(allowed_history.loc[lag_24_ts])
                    source_used = "lag_24_fallback"
                else:
                    val = float(self.global_hour_means.get(ts.hour, 0.0))
                    source_used = "train_hour_mean_fallback"
            preds.append(max(0.0, val))
            lag_sources.append(source_used)

        return pd.DataFrame(
            {
                "timestamp": target_hours,
                "forecast_date": target_day.strftime("%Y-%m-%d"),
                "hr": target_hours.hour.astype(int),
                "forecast_origin": forecast_origin,
                "model_key": self.model_key,
                "model_name": self.display_name,
                "predicted_demand": np.asarray(preds, dtype=float),
                "lag_source": lag_sources,
            }
        )

    def get_config_summary(self) -> str:
        return "Same hour 7 days earlier (lag 168h)"
