"""Leakage-safe calendar and historical demand feature engineering.

All historical demand features for target date D are computed strictly from
observations at or before the daily forecast origin (D-1 23:00), guaranteeing
that no actual rentals from the target day D or later can enter model inputs.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.config import REALIZED_WEATHER_COLUMNS, TARGET_COLUMN


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for feature generation (supports hyperparameter tuning)."""

    history_window_days: int = 28
    lag_mode: str = "full"  # 'none', 'lag_24', 'lag_24_48', 'lag_168', 'lag_24_168', 'lag_24_48_168', 'lag_24_48_168_336', 'multi_lag', 'full'
    include_rolling: bool = True
    include_short_rolling: bool = False
    include_momentum: bool = False
    include_interactions: bool = False
    include_weather: bool = False

    def feature_columns(self) -> List[str]:
        cols = [
            "hr",
            "weekday",
            "day_of_month",
            "mnth",
            "season",
            "yr",
            "is_weekend",
            "workingday",
            "holiday",
            "hr_sin",
            "hr_cos",
            "weekday_sin",
            "weekday_cos",
            "mnth_sin",
            "mnth_cos",
        ]
        if self.include_interactions:
            cols.extend(
                [
                    "is_commute_peak",
                    "workingday_morning_rush",
                    "workingday_evening_rush",
                    "weekend_midday",
                    "workingday_hr",
                    "season_workingday",
                    "season_hr_sin",
                    "season_hr_cos",
                ]
            )
        if self.lag_mode == "none":
            pass
        elif self.lag_mode == "lag_24":
            cols.append("lag_24")
        elif self.lag_mode == "lag_24_48":
            cols.extend(["lag_24", "lag_48"])
        elif self.lag_mode == "lag_168":
            cols.append("lag_168")
        elif self.lag_mode == "lag_24_168":
            cols.extend(["lag_24", "lag_168"])
        elif self.lag_mode == "lag_24_48_168":
            cols.extend(["lag_24", "lag_48", "lag_168"])
        elif self.lag_mode == "lag_24_48_168_336":
            cols.extend(["lag_24", "lag_48", "lag_168", "lag_336"])
        elif self.lag_mode == "multi_lag":
            cols.extend(["lag_24", "lag_48", "lag_72", "lag_168"])
        else:  # 'full'
            cols.append("lag_24")
            if self.history_window_days >= 7:
                cols.append("lag_168")
            if self.history_window_days >= 14:
                cols.append("lag_336")
            if self.history_window_days >= 28:
                cols.append("lag_672")

        if self.include_rolling:
            cols.extend(
                [
                    "rolling_mean_24",
                    "rolling_std_24",
                    "rolling_max_24",
                    "rolling_min_24",
                    "rolling_mean_168",
                    "rolling_std_168",
                    "same_hour_7d_mean",
                ]
            )
            if self.history_window_days >= 14:
                cols.append("same_hour_window_mean")
        if self.include_short_rolling:
            cols.extend(["rolling_mean_3h", "rolling_mean_6h"])
        if self.include_momentum:
            cols.extend(["trend_24_48", "daily_momentum_24_168"])
        if self.include_weather:
            cols.extend(["wx_temp", "wx_hum", "wx_windspeed", "wx_weathersit"])
        return cols


def build_calendar_features(index: pd.DatetimeIndex, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Create deterministic calendar and cyclical features from a DatetimeIndex."""
    cal = pd.DataFrame(index=index)
    cal["hr"] = index.hour.astype(int)
    # UCI weekday convention: Sunday=0, Monday=1..Saturday=6
    cal["weekday"] = ((index.dayofweek + 1) % 7).astype(int)
    cal["day_of_month"] = index.day.astype(int)
    cal["mnth"] = index.month.astype(int)

    if df is not None and "season" in df.columns:
        cal["season"] = df["season"].astype(int)
    else:
        # Meteorological/calendar fallback matching UCI season codes
        cal["season"] = ((index.month % 12 + 3) // 3).map({1: 1, 2: 2, 3: 3, 4: 4}).astype(int)

    if df is not None and "yr" in df.columns:
        cal["yr"] = df["yr"].astype(int)
    else:
        cal["yr"] = (index.year - 2011).astype(int)

    cal["is_weekend"] = cal["weekday"].isin([0, 6]).astype(int)

    if df is not None and "holiday" in df.columns:
        cal["holiday"] = df["holiday"].astype(int)
    else:
        cal["holiday"] = 0

    if df is not None and "workingday" in df.columns:
        cal["workingday"] = df["workingday"].astype(int)
    else:
        cal["workingday"] = np.where((cal["is_weekend"] == 1) | (cal["holiday"] == 1), 0, 1).astype(int)

    # Cyclical encodings
    cal["hr_sin"] = np.sin(2.0 * np.pi * cal["hr"] / 24.0)
    cal["hr_cos"] = np.cos(2.0 * np.pi * cal["hr"] / 24.0)
    cal["weekday_sin"] = np.sin(2.0 * np.pi * cal["weekday"] / 7.0)
    cal["weekday_cos"] = np.cos(2.0 * np.pi * cal["weekday"] / 7.0)
    cal["mnth_sin"] = np.sin(2.0 * np.pi * (cal["mnth"] - 1) / 12.0)
    cal["mnth_cos"] = np.cos(2.0 * np.pi * (cal["mnth"] - 1) / 12.0)

    # Deterministic working-day, peak-hour & seasonal interaction indicators (strictly known at forecast origin)
    cal["is_commute_peak"] = cal["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    cal["workingday_morning_rush"] = ((cal["workingday"] == 1) & cal["hr"].isin([7, 8, 9])).astype(int)
    cal["workingday_evening_rush"] = ((cal["workingday"] == 1) & cal["hr"].isin([17, 18, 19])).astype(int)
    cal["weekend_midday"] = ((cal["workingday"] == 0) & cal["hr"].between(11, 16)).astype(int)
    cal["workingday_hr"] = (cal["workingday"] * cal["hr"]).astype(int)
    cal["season_workingday"] = (cal["season"] * 2 + cal["workingday"]).astype(int)
    cal["season_hr_sin"] = (cal["season"] * cal["hr_sin"]).astype(float)
    cal["season_hr_cos"] = (cal["season"] * cal["hr_cos"]).astype(float)
    return cal


def _compute_daily_origin_rolling_stats(
    demand_series: pd.Series,
    history_window_days: int = 28,
) -> pd.DataFrame:
    """Compute rolling stats strictly up to D-1 23:00 for every hour on day D.

    By summarizing each calendar day and shifting by 1 day, every hour of day D
    receives statistics calculated strictly from days <= D-1.
    """
    daily_df = pd.DataFrame({"cnt": demand_series})
    daily_df["date"] = demand_series.index.normalize()

    daily_agg = daily_df.groupby("date")["cnt"].agg(["mean", "std", "max", "min", "count"])
    # Previous day (D-1) 24h summary, shifted by 1 day so day D only sees <= D-1
    prev_day = daily_agg.shift(1)

    # Hourly rolling 3h, 6h, and 168h computed strictly at D-1 23:00 (origin), then broadcast to day D
    hourly_roll_3_mean = demand_series.rolling(window=3, min_periods=1).mean()
    hourly_roll_6_mean = demand_series.rolling(window=6, min_periods=2).mean()
    hourly_roll_168_mean = demand_series.rolling(window=168, min_periods=24).mean()
    hourly_roll_168_std = demand_series.rolling(window=168, min_periods=24).std()

    eod_mask = demand_series.index.hour == 23
    eod_3_mean = hourly_roll_3_mean.loc[eod_mask].copy()
    eod_3_mean.index = eod_3_mean.index.normalize()
    eod_6_mean = hourly_roll_6_mean.loc[eod_mask].copy()
    eod_6_mean.index = eod_6_mean.index.normalize()
    eod_168_mean = hourly_roll_168_mean.loc[eod_mask].copy()
    eod_168_mean.index = eod_168_mean.index.normalize()
    eod_168_std = hourly_roll_168_std.loc[eod_mask].copy()
    eod_168_std.index = eod_168_std.index.normalize()

    # Shift by 1 calendar day so D sees stats ending at D-1 23:00
    prev_3_mean = eod_3_mean.shift(1)
    prev_6_mean = eod_6_mean.shift(1)
    prev_168_mean = eod_168_mean.shift(1)
    prev_168_std = eod_168_std.shift(1)

    target_dates = demand_series.index.normalize()
    out = pd.DataFrame(index=demand_series.index)
    out["rolling_mean_3h"] = target_dates.map(prev_3_mean).to_numpy(dtype=float)
    out["rolling_mean_6h"] = target_dates.map(prev_6_mean).to_numpy(dtype=float)
    out["rolling_mean_24"] = target_dates.map(prev_day["mean"]).to_numpy(dtype=float)
    out["rolling_std_24"] = target_dates.map(prev_day["std"].fillna(0.0)).to_numpy(dtype=float)
    out["rolling_max_24"] = target_dates.map(prev_day["max"]).to_numpy(dtype=float)
    out["rolling_min_24"] = target_dates.map(prev_day["min"]).to_numpy(dtype=float)
    out["rolling_mean_168"] = target_dates.map(prev_168_mean).to_numpy(dtype=float)
    out["rolling_std_168"] = target_dates.map(prev_168_std).to_numpy(dtype=float)

    # Same-hour multi-day averages using strictly past days (lags >= 24h)
    same_hour_7d = pd.concat([demand_series.shift(24 * d) for d in range(1, 8)], axis=1)
    out["same_hour_7d_mean"] = same_hour_7d.mean(axis=1)

    if history_window_days >= 14:
        n_weeks = max(1, history_window_days // 7)
        weekly_lags = pd.concat(
            [demand_series.shift(168 * w) for w in range(1, n_weeks + 1)],
            axis=1,
        )
        out["same_hour_window_mean"] = weekly_lags.mean(axis=1)

    return out


def build_features(
    df: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
    forecast_origin: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build leakage-safe feature matrix from preprocessed hourly data.

    If ``forecast_origin`` is provided, any target observations strictly after
    ``forecast_origin`` are masked before computing lag and rolling features,
    guaranteeing zero future-target leakage by construction.
    """
    if config is None:
        config = FeatureConfig()

    if not isinstance(df.index, pd.DatetimeIndex) or not df.index.is_monotonic_increasing:
        raise ValueError("Input dataframe must have a monotonically increasing DatetimeIndex.")

    # Use causal-filled series when available for lags so hourly grid gaps do not misalign shifts
    source_col = "cnt_causal_filled" if "cnt_causal_filled" in df.columns else TARGET_COLUMN
    demand_raw = df[source_col].astype(float).copy()

    if forecast_origin is not None:
        demand_raw = demand_raw.where(demand_raw.index <= forecast_origin, np.nan)

    # Enforce strict 1-hour grid spacing while skipping redundant reindex on already-contiguous 1h frames
    expected_rows = int((df.index[-1] - df.index[0]) / pd.Timedelta(hours=1)) + 1 if len(df) > 1 else len(df)
    is_contiguous_1h = (len(df) == expected_rows) and df.index.is_monotonic_increasing and (not df.index.duplicated().any())
    if is_contiguous_1h:
        demand_grid = demand_raw
    else:
        full_1h_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="h")
        demand_grid = demand_raw.reindex(full_1h_index)

    features = build_calendar_features(df.index, df=df)
    selected_cols = config.feature_columns()
    selected_set = set(selected_cols)

    # Exact timestamp-aligned hourly lags (>= 24h so entire next day D is safe from origin D-1 23:00)
    lag_steps = [("lag_24", 24), ("lag_48", 48), ("lag_72", 72), ("lag_168", 168), ("lag_336", 336), ("lag_672", 672)]
    for lag_col, step in lag_steps:
        if lag_col in selected_set or config.include_momentum:
            shifted = demand_grid.shift(step)
            features[lag_col] = (shifted if is_contiguous_1h else shifted.reindex(df.index)).to_numpy(dtype=float)

    if config.include_rolling or config.include_short_rolling or config.include_momentum:
        roll_df = _compute_daily_origin_rolling_stats(
            demand_grid,
            history_window_days=config.history_window_days,
        )
        roll_aligned = roll_df if is_contiguous_1h else roll_df.reindex(df.index)
        for col in roll_aligned.columns:
            features[col] = roll_aligned[col].to_numpy(dtype=float)

    if config.include_momentum:
        features["trend_24_48"] = features["lag_24"] - features["lag_48"]
        features["daily_momentum_24_168"] = features["rolling_mean_24"] - features["rolling_mean_168"]

    if config.include_weather:
        wx_map = [
            ("wx_temp", "temp", 0.5),
            ("wx_hum", "hum", 0.6),
            ("wx_windspeed", "windspeed", 0.2),
            ("wx_weathersit", "weathersit", 1.0),
        ]
        for wx_col, src_col, default_val in wx_map:
            if wx_col in df.columns and df[wx_col].notna().all():
                features[wx_col] = df[wx_col].astype(float).to_numpy()
                continue
            raw_wx = (
                df[src_col].astype(float).copy()
                if src_col in df.columns
                else pd.Series(default_val, index=df.index, dtype=float)
            )
            if forecast_origin is not None:
                raw_wx = raw_wx.where(raw_wx.index <= forecast_origin, np.nan)
            wx_grid = raw_wx if is_contiguous_1h else raw_wx.reindex(
                pd.date_range(start=df.index.min(), end=df.index.max(), freq="h")
            )
            if forecast_origin is not None:
                allowed = wx_grid.loc[wx_grid.index <= forecast_origin].dropna()
                eod_val = float(allowed.iloc[-1]) if not allowed.empty else default_val
                s24 = wx_grid.shift(24).fillna(eod_val)
                s48 = wx_grid.shift(48).fillna(eod_val)
                if src_col in ("weathersit", "windspeed"):
                    base_damp = default_val if src_col == "weathersit" else eod_val
                    causal_fill = 0.35 * s24 + 0.65 * base_damp
                else:
                    causal_fill = 0.7 * s24 + 0.3 * s48
                filled_grid = wx_grid.where(wx_grid.index <= forecast_origin, causal_fill)
                filled_grid = filled_grid.ffill().fillna(default_val)
            else:
                filled_grid = wx_grid.ffill().bfill().fillna(default_val)
            features[wx_col] = (
                filled_grid if is_contiguous_1h else filled_grid.reindex(df.index)
            ).to_numpy(dtype=float)

    # Safety assertion: ensure no realized weather or target columns ever leak into features
    forbidden = set(REALIZED_WEATHER_COLUMNS + [TARGET_COLUMN, "casual", "registered", "cnt_causal_filled"])
    overlap = forbidden.intersection(selected_cols)
    if overlap:
        raise RuntimeError(f"Leakage check failed: forbidden columns in feature set: {overlap}")

    return features[selected_cols], selected_cols
