"""Classical SARIMAX time-series forecaster with 24h Fourier seasonality and causal weather."""

import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.base import BaseForecaster
from src.utils.config import FORECAST_HORIZON_HOURS, TARGET_COLUMN
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

SARIMA_FOURIER_EXOG = (
    ["workingday", "holiday", "wk_rush", "wkend_mid", "wx_temp", "wx_ws"]
    + [f"{prefix}{k}" for k in range(1, 5) for prefix in ("hr_s", "hr_c", "wk_s", "wk_c")]
)


class SarimaForecaster(BaseForecaster):
    """SARIMAX model combining ARMA(2,1) residual dynamics, 24h Fourier harmonics, and weather exog."""

    model_key = "sarima"
    display_name = "SARIMA (Statsmodels)"
    complexity_label = "High (State-Space Time Series)"

    def __init__(
        self,
        order: Tuple[int, int, int] = (2, 0, 1),
        seasonal_order: Tuple[int, int, int, int] = (0, 0, 0, 24),
        train_history_days: int = 120,
        filter_window_days: int = 56,
        exog_cols: Optional[List[str]] = None,
        include_weather: bool = True,
        maxiter: int = 80,
    ) -> None:
        super().__init__()
        self.order = order
        self.seasonal_order = seasonal_order
        self.train_history_days = train_history_days
        self.filter_window_days = filter_window_days
        self.include_weather = bool(include_weather)
        self.maxiter = int(maxiter)
        if exog_cols is not None:
            self.exog_cols = list(exog_cols)
        elif self.include_weather:
            self.exog_cols = list(SARIMA_FOURIER_EXOG)
        else:
            self.exog_cols = [c for c in SARIMA_FOURIER_EXOG if c not in {"wx_temp", "wx_ws"}]
        self.fitted_result = None
        self.fitted_params: Optional[np.ndarray] = None
        self.param_names: List[str] = []
        self.fitted_aic: Optional[float] = None

    def __getstate__(self) -> Dict[str, object]:
        """Exclude bulky statsmodels state matrices from serialized pickles; reconstruct via fitted_params."""
        state = self.__dict__.copy()
        state["fitted_result"] = None
        return state

    @staticmethod
    def _build_exog_frame(
        df: pd.DataFrame,
        exog_cols: List[str],
        hist_context_df: Optional[pd.DataFrame] = None,
        forecast_origin: Optional[pd.Timestamp] = None,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Build deterministic schedule Fourier terms plus strictly origin-safe weather exog."""
        work = pd.DataFrame(index=df.index)
        hrs = df.index.hour.astype(float)
        wk = df["workingday"].astype(float)
        work["workingday"] = wk
        work["holiday"] = df["holiday"].astype(float)
        work["wk_rush"] = ((wk == 1.0) & df.index.hour.isin([7, 8, 17, 18])).astype(float)
        work["wkend_mid"] = ((wk == 0.0) & ((hrs >= 11) & (hrs <= 16))).astype(float)

        for k in range(1, 5):
            ang = 2.0 * k * np.pi * hrs / 24.0
            work[f"hr_s{k}"] = np.sin(ang)
            work[f"hr_c{k}"] = np.cos(ang)
            work[f"wk_s{k}"] = wk * work[f"hr_s{k}"]
            work[f"wk_c{k}"] = wk * work[f"hr_c{k}"]

        if forecast_origin is None:
            # Training / historical window <= origin
            work["wx_temp"] = df["temp"].astype(float).ffill().bfill().fillna(0.5)
            work["wx_ws"] = df["weathersit"].astype(float).ffill().bfill().fillna(1.0)
        else:
            ref = hist_context_df if hist_context_df is not None else df
            eod_t_series = ref.loc[ref.index <= forecast_origin, "temp"].dropna()
            eod_t = float(eod_t_series.iloc[-1]) if not eod_t_series.empty else 0.5
            lag24_t = (
                ref["temp"].reindex(df.index - pd.Timedelta(hours=24)).ffill().bfill().fillna(eod_t).to_numpy(float)
            )
            lag24_ws = (
                ref["weathersit"].reindex(df.index - pd.Timedelta(hours=24)).ffill().bfill().fillna(1.0).to_numpy(float)
            )
            work["wx_temp"] = 0.7 * lag24_t + 0.3 * eod_t
            work["wx_ws"] = 0.35 * lag24_ws + 0.65 * 1.0

        if weather_override is not None and not weather_override.empty:
            wx_map = weather_override.set_index("hr") if "hr" in weather_override.columns else weather_override
            if "wx_temp" in wx_map.columns:
                work["wx_temp"] = work.index.hour.map(wx_map["wx_temp"].to_dict()).astype(float)
            if "wx_weathersit" in wx_map.columns:
                work["wx_ws"] = work.index.hour.map(wx_map["wx_weathersit"].to_dict()).astype(float)

        return work[exog_cols].astype(float)

    def _prepare_series(self, df: pd.DataFrame) -> Tuple[pd.Series, Optional[pd.DataFrame]]:
        source_col = "cnt_causal_filled" if "cnt_causal_filled" in df.columns else TARGET_COLUMN
        endog = df[source_col].astype(float).asfreq("h")
        if self.exog_cols:
            exog = self._build_exog_frame(df, self.exog_cols).asfreq("h")
        else:
            exog = None
        return endog, exog

    def fit(self, train_df: pd.DataFrame) -> "SarimaForecaster":
        """Fit SARIMAX parameters on trailing pre-test history window."""
        t0 = time.perf_counter()
        cutoff = train_df.index.max() - pd.Timedelta(days=self.train_history_days)
        train_sub = train_df.loc[train_df.index > cutoff].copy()
        endog, exog = self._prepare_series(train_sub)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                endog,
                exog=exog,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.fitted_result = model.fit(disp=False, maxiter=self.maxiter)

        self.fitted_params = np.asarray(self.fitted_result.params, dtype=float)
        self.param_names = list(self.fitted_result.param_names)
        self.fitted_aic = float(self.fitted_result.aic)
        self.train_runtime_sec = float(time.perf_counter() - t0)
        self.is_fitted = True
        logger.info("Fitted SARIMAX %s x %s in %.2fs", self.order, self.seasonal_order, self.train_runtime_sec)
        return self

    def _build_filtered_results(self, hist_endog: pd.Series, hist_exog: Optional[pd.DataFrame]):
        """Filter historical series using fixed fitted parameters without refitting."""
        if self.fitted_result is not None:
            return self.fitted_result.apply(hist_endog, exog=hist_exog)
        if self.fitted_params is None:
            raise RuntimeError("SARIMA fitted parameters are missing.")
        model = SARIMAX(
            hist_endog,
            exog=hist_exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.filter(self.fitted_params)

    def _filter_to_origin(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        weather_override: Optional[pd.DataFrame] = None,
    ):
        """Apply fixed training parameters to history strictly <= D-1 23:00 (plus optional weather scenario)."""
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        window_start = target_day - pd.Timedelta(days=self.filter_window_days)

        hist_df = full_df.loc[(full_df.index >= window_start) & (full_df.index <= forecast_origin)].copy()
        hist_endog, hist_exog = self._prepare_series(hist_df)

        day_end = target_day + pd.Timedelta(hours=FORECAST_HORIZON_HOURS - 1)
        future_cal_df = full_df.loc[(full_df.index >= target_day) & (full_df.index <= day_end)]
        if len(future_cal_df) != FORECAST_HORIZON_HOURS:
            raise ValueError(
                f"Expected {FORECAST_HORIZON_HOURS} calendar rows for SARIMA forecast {target_day.date()}, got {len(future_cal_df)}"
            )
        if self.exog_cols:
            future_exog = self._build_exog_frame(
                future_cal_df,
                self.exog_cols,
                hist_context_df=hist_df,
                forecast_origin=forecast_origin,
                weather_override=weather_override,
            )
            if future_exog.isna().any().any():
                raise ValueError(f"SARIMA future exogenous columns contain NaNs on {target_day.date()}.")
        else:
            future_exog = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filtered_res = self._build_filtered_results(hist_endog, hist_exog)

        return filtered_res, hist_endog, future_exog, future_cal_df.index, forecast_origin

    def predict_day(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Forecast 24 hours ahead from D-1 23:00 using filtered state up to origin."""
        if not self.is_fitted or (self.fitted_result is None and self.fitted_params is None):
            raise RuntimeError("SARIMA model must be fitted before calling predict_day.")

        target_day = pd.Timestamp(target_date).normalize()
        filtered_res, _, future_exog, target_index, forecast_origin = self._filter_to_origin(
            full_df, target_day, weather_override=weather_override
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_vals = filtered_res.forecast(steps=FORECAST_HORIZON_HOURS, exog=future_exog)

        preds = np.clip(np.asarray(forecast_vals, dtype=float), 0.0, None)
        return pd.DataFrame(
            {
                "timestamp": target_index,
                "forecast_date": target_day.strftime("%Y-%m-%d"),
                "hr": target_index.hour.astype(int),
                "forecast_origin": forecast_origin,
                "model_key": self.model_key,
                "model_name": self.display_name,
                "predicted_demand": preds,
            }
        )

    def predict_with_perturbed_history(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        hours_ago: int,
        delta: float,
    ) -> np.ndarray:
        """Perturb a specific historical lag observation (<= D-1 23:00) and recompute 24h SARIMA forecast."""
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        window_start = target_day - pd.Timedelta(days=self.filter_window_days)

        hist_df = full_df.loc[(full_df.index >= window_start) & (full_df.index <= forecast_origin)].copy()
        hist_endog, hist_exog = self._prepare_series(hist_df)

        perturb_ts = forecast_origin - pd.Timedelta(hours=hours_ago)
        if perturb_ts in hist_endog.index:
            hist_endog.loc[perturb_ts] = max(0.0, float(hist_endog.loc[perturb_ts]) + delta)

        day_end = target_day + pd.Timedelta(hours=FORECAST_HORIZON_HOURS - 1)
        future_cal_df = full_df.loc[(full_df.index >= target_day) & (full_df.index <= day_end)]
        if len(future_cal_df) != FORECAST_HORIZON_HOURS:
            raise ValueError(
                f"Expected {FORECAST_HORIZON_HOURS} calendar rows for SARIMA forecast {target_day.date()}, got {len(future_cal_df)}"
            )
        if self.exog_cols:
            future_exog = self._build_exog_frame(
                future_cal_df,
                self.exog_cols,
                hist_context_df=hist_df,
                forecast_origin=forecast_origin,
            )
        else:
            future_exog = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filtered_res = self._build_filtered_results(hist_endog, hist_exog)
            forecast_vals = filtered_res.forecast(steps=FORECAST_HORIZON_HOURS, exog=future_exog)

        return np.clip(np.asarray(forecast_vals, dtype=float), 0.0, None)

    def get_model_diagnostics(self) -> Dict[str, object]:
        """Return fitted parameter summary for SARIMA explainability."""
        if not self.is_fitted or (self.fitted_result is None and self.fitted_params is None):
            return {}
        aic_val = (
            float(self.fitted_result.aic)
            if self.fitted_result is not None
            else float(getattr(self, "fitted_aic", float("nan")))
        )
        return {
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "exog_cols": self.exog_cols,
            "params": {k: float(v) for k, v in zip(self.param_names, self.fitted_params)},
            "aic": aic_val,
        }

    def get_config_summary(self) -> str:
        return f"SARIMAX{self.order} + 24h Fourier + causal weather exog ({self.train_history_days}d fit)"
