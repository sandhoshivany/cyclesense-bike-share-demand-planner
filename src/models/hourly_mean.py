"""Simple hourly mean reference baseline forecaster (non-ML calendar average)."""

import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.utils.config import FORECAST_HORIZON_HOURS, TARGET_COLUMN


class HourlyMeanBaseline(BaseForecaster):
    """Predicts hour h on day D using training-period mean demand for (workingday, hr)."""

    model_key = "hourly_mean"
    display_name = "Hourly Mean Reference (Non-ML)"
    complexity_label = "Minimal (Historical Hourly Average)"

    def __init__(self) -> None:
        super().__init__()
        self.comparable_hour_means: Dict[Tuple[int, int], float] = {}
        self.global_hour_means: Dict[int, float] = {}
        self.overall_mean: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "HourlyMeanBaseline":
        """Compute historical hourly mean reference averages strictly on observed pre-test rows."""
        t0 = time.perf_counter()
        obs = train_df.dropna(subset=[TARGET_COLUMN]).copy()
        self.comparable_hour_means = (
            obs.groupby(["workingday", "hr"])[TARGET_COLUMN].mean().to_dict()
        )
        self.global_hour_means = obs.groupby("hr")[TARGET_COLUMN].mean().to_dict()
        self.overall_mean = float(obs[TARGET_COLUMN].mean()) if not obs.empty else 0.0
        self.train_runtime_sec = float(time.perf_counter() - t0)
        self.is_fitted = True
        return self

    def predict_day(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Predict 24 hourly rentals on target_date using known workingday schedule and hour."""
        if not self.is_fitted:
            raise RuntimeError("HourlyMeanBaseline must be fitted before calling predict_day.")

        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        day_end = target_day + pd.Timedelta(hours=FORECAST_HORIZON_HOURS - 1)
        target_hours = pd.date_range(start=target_day, end=day_end, freq="h")

        # Workingday is a deterministic calendar input available at D-1 23:00
        cal_slice = full_df.loc[(full_df.index >= target_day) & (full_df.index <= day_end)]
        preds = []
        for ts in target_hours:
            if ts in cal_slice.index and pd.notna(cal_slice.loc[ts, "workingday"]):
                wk = int(cal_slice.loc[ts, "workingday"])
            else:
                wk = 0 if ts.dayofweek in (5, 6) else 1
            val = self.comparable_hour_means.get(
                (wk, ts.hour),
                self.global_hour_means.get(ts.hour, self.overall_mean),
            )
            preds.append(max(0.0, float(val)))

        return pd.DataFrame(
            {
                "timestamp": target_hours,
                "forecast_date": target_day.strftime("%Y-%m-%d"),
                "hr": target_hours.hour.astype(int),
                "forecast_origin": forecast_origin,
                "model_key": self.model_key,
                "model_name": self.display_name,
                "predicted_demand": np.asarray(preds, dtype=float),
            }
        )

    def get_config_summary(self) -> str:
        return "Training mean by (workingday, hour)"
