"""Forecast Performance Monitoring, Empirical Prediction Intervals, and Drift Monitoring."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.evaluation.metrics import _observed_slice, compute_mae, compute_rmse
from src.features.feature_engineering import FeatureConfig, build_features
from src.forecasting.rolling_forecaster import run_rolling_forecast
from src.models.base import BaseForecaster
from src.utils.config import FORECASTS_DIR, TARGET_COLUMN


def build_performance_monitor_summary(test_forecasts_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute observed-only accuracy, bias, weekday/weekend splits, and error matrices."""
    obs = _observed_slice(test_forecasts_df)
    obs["signed_error"] = obs["predicted_demand"].astype(float) - obs["actual_demand"].astype(float)
    obs["abs_err"] = obs["signed_error"].abs()
    obs["day_type"] = np.where(obs["weekday"].isin([0, 6]), "Weekend", "Weekday")

    # Model-wise summary
    model_rows: List[Dict[str, Any]] = []
    for mkey, grp in obs.groupby("model_key"):
        y_t = grp["actual_demand"].to_numpy(dtype=float)
        y_p = grp["predicted_demand"].to_numpy(dtype=float)
        s_err = grp["signed_error"].to_numpy(dtype=float)
        model_rows.append(
            {
                "model_key": str(mkey),
                "model_name": str(grp["model_name"].iloc[0]),
                "evaluated_hours": int(len(grp)),
                "mae": compute_mae(y_t, y_p),
                "rmse": compute_rmse(y_t, y_p),
                "bias": float(np.mean(s_err)),
                "overprediction_pct": float(np.mean(s_err > 0) * 100.0),
                "underprediction_pct": float(np.mean(s_err < 0) * 100.0),
            }
        )
    model_summary_df = pd.DataFrame(model_rows).sort_values("mae").reset_index(drop=True)

    # Daily MAE, RMSE, and Bias per model
    daily_rows: List[Dict[str, Any]] = []
    for (mkey, date_str), grp in obs.groupby(["model_key", "forecast_date"]):
        y_t = grp["actual_demand"].to_numpy(dtype=float)
        y_p = grp["predicted_demand"].to_numpy(dtype=float)
        s_err = grp["signed_error"].to_numpy(dtype=float)
        daily_rows.append(
            {
                "model_key": str(mkey),
                "model_name": str(grp["model_name"].iloc[0]),
                "forecast_date": str(date_str),
                "actual_total": float(np.sum(y_t)),
                "predicted_total": float(np.sum(y_p)),
                "daily_mae": compute_mae(y_t, y_p),
                "daily_rmse": compute_rmse(y_t, y_p),
                "daily_bias": float(np.mean(s_err)),
                "observed_hours": int(len(grp)),
            }
        )
    daily_perf_df = pd.DataFrame(daily_rows).sort_values(["model_key", "forecast_date"]).reset_index(drop=True)

    # Hourly MAE & Bias per model
    hourly_rows: List[Dict[str, Any]] = []
    for (mkey, hr), grp in obs.groupby(["model_key", "hr"]):
        y_t = grp["actual_demand"].to_numpy(dtype=float)
        y_p = grp["predicted_demand"].to_numpy(dtype=float)
        s_err = grp["signed_error"].to_numpy(dtype=float)
        hourly_rows.append(
            {
                "model_key": str(mkey),
                "model_name": str(grp["model_name"].iloc[0]),
                "hr": int(hr),
                "mae": compute_mae(y_t, y_p),
                "rmse": compute_rmse(y_t, y_p),
                "bias": float(np.mean(s_err)),
            }
        )
    hourly_perf_df = pd.DataFrame(hourly_rows).sort_values(["model_key", "hr"]).reset_index(drop=True)

    # Weekday vs. Weekend breakdown
    daytype_rows: List[Dict[str, Any]] = []
    for (mkey, dtype), grp in obs.groupby(["model_key", "day_type"]):
        y_t = grp["actual_demand"].to_numpy(dtype=float)
        y_p = grp["predicted_demand"].to_numpy(dtype=float)
        s_err = grp["signed_error"].to_numpy(dtype=float)
        daytype_rows.append(
            {
                "model_key": str(mkey),
                "model_name": str(grp["model_name"].iloc[0]),
                "day_type": str(dtype),
                "hours": int(len(grp)),
                "mae": compute_mae(y_t, y_p),
                "rmse": compute_rmse(y_t, y_p),
                "bias": float(np.mean(s_err)),
            }
        )
    daytype_df = pd.DataFrame(daytype_rows)

    return {
        "observed_df": obs,
        "model_summary_df": model_summary_df,
        "daily_perf_df": daily_perf_df,
        "hourly_perf_df": hourly_perf_df,
        "daytype_df": daytype_df,
        "missing_ground_truth_rows": int(len(test_forecasts_df) - len(obs)),
        "evaluation_note": (
            f"All accuracy and bias metrics are evaluated strictly across {len(obs):,} observed test-period rows "
            f"({len(test_forecasts_df) - len(obs)} unobserved missing-timestamp rows excluded rather than imputed)."
        ),
    }


def compute_validation_forecasts_for_intervals(
    full_df: pd.DataFrame,
    model: BaseForecaster,
    split_info: Any,
) -> pd.DataFrame:
    """Load true out-of-sample validation forecasts (Train -> Val) or compute strictly from <= train_end fit."""
    val_fc_path = FORECASTS_DIR / "validation_forecasts.parquet"
    if val_fc_path.exists():
        val_fc_all = pd.read_parquet(val_fc_path)
        sub = val_fc_all[val_fc_all["model_key"] == model.model_key].copy()
        if not sub.empty:
            return _observed_slice(sub)

    import copy  # noqa: PLC0415

    train_only_df = full_df.loc[full_df.index <= split_info.train_end].copy()
    pre_test_df = full_df.loc[full_df.index <= split_info.val_end].copy()
    oos_model = copy.deepcopy(model)
    oos_model.fit(train_only_df)
    val_fc, _ = run_rolling_forecast(
        oos_model,
        pre_test_df,
        eval_start=split_info.val_start,
        eval_end=split_info.val_end,
        enforce_origin_masking=True,
    )
    return _observed_slice(val_fc)


def compute_pretest_prediction_intervals(
    day_df: pd.DataFrame,
    full_df: pd.DataFrame,
    model: BaseForecaster,
    split_info: Any,
    lower_q: float = 0.10,
    upper_q: float = 0.90,
    precomputed_val_obs: pd.DataFrame = None,
) -> Dict[str, Any]:
    """Compute hourly and daily-total empirical prediction intervals strictly from pre-test validation residuals.

    Daily intervals use actual daily-total validation residuals (never summing hourly interval widths)
    over complete 24-hour validation days so within-day error correlations are preserved accurately.
    """
    val_obs = (
        precomputed_val_obs.copy()
        if precomputed_val_obs is not None
        else compute_validation_forecasts_for_intervals(full_df, model, split_info)
    )
    # Hourly residual = actual - predicted
    val_obs["residual"] = val_obs["actual_demand"].astype(float) - val_obs["predicted_demand"].astype(float)

    target_day = pd.Timestamp(day_df["forecast_date"].iloc[0]).normalize()
    is_working = int(full_df.loc[target_day, "workingday"])
    same_wk = val_obs[val_obs["workingday"] == is_working]["residual"]
    ref_res = same_wk if len(same_wk) >= 48 else val_obs["residual"]

    q_low = min(0.0, float(ref_res.quantile(lower_q)))
    q_high = max(0.0, float(ref_res.quantile(upper_q)))

    df = day_df.sort_values("hr").reset_index(drop=True).copy()
    preds = df["predicted_demand"].to_numpy(dtype=float)
    lower_bound = np.clip(preds + q_low, 0.0, None)
    upper_bound = np.maximum(preds, np.clip(preds + q_high, 0.0, None))
    width = upper_bound - lower_bound

    # Daily-total residuals computed ONLY on complete 24-hour observed validation days
    daily_val = (
        val_obs.groupby("forecast_date", as_index=False)
        .agg(
            actual_total=("actual_demand", "sum"),
            predicted_total=("predicted_demand", "sum"),
            observed_hours=("actual_demand", "count"),
            workingday=("workingday", "first"),
        )
    )
    complete_daily_val = daily_val[daily_val["observed_hours"] == 24].copy()
    if complete_daily_val.empty:
        complete_daily_val = daily_val.copy()
    complete_daily_val["daily_residual"] = (
        complete_daily_val["actual_total"] - complete_daily_val["predicted_total"]
    )
    same_wk_daily = complete_daily_val[complete_daily_val["workingday"] == is_working]["daily_residual"]
    ref_daily_res = same_wk_daily if len(same_wk_daily) >= 8 else complete_daily_val["daily_residual"]

    dq_low = min(0.0, float(ref_daily_res.quantile(lower_q)))
    dq_high = max(0.0, float(ref_daily_res.quantile(upper_q)))

    daily_central = float(np.sum(preds))
    daily_lower = max(0.0, daily_central + dq_low)
    daily_upper = max(daily_central, daily_central + dq_high)

    interval_df = pd.DataFrame(
        {
            "hr": df["hr"].astype(int),
            "hour_label": df["hr"].apply(lambda h: f"{int(h):02d}:00"),
            "central_forecast": np.round(preds, 1),
            "lower_bound": np.round(lower_bound, 1),
            "upper_bound": np.round(upper_bound, 1),
            "interval_width": np.round(width, 1),
        }
    )

    nominal_pct = int(round((upper_q - lower_q) * 100))
    return {
        "interval_df": interval_df,
        "nominal_pct": nominal_pct,
        "q_low_offset": q_low,
        "q_high_offset": q_high,
        "daily_q_low_offset": dq_low,
        "daily_q_high_offset": dq_high,
        "calibration_period": f"{split_info.val_start.strftime('%Y-%m-%d')} to {split_info.val_end.strftime('%Y-%m-%d')}",
        "calibration_samples": int(len(ref_res)),
        "daily_calibration_days": int(len(ref_daily_res)),
        "mean_hourly_width": float(np.mean(width)) if len(width) else 0.0,
        "daily_lower_sum": daily_lower,
        "daily_central_sum": daily_central,
        "daily_upper_sum": daily_upper,
        "daily_interval_width": float(daily_upper - daily_lower),
        "method_note": (
            f"Empirical Historical Error Interval ({nominal_pct}% band calibrated on pre-test validation residuals from "
            f"{split_info.val_start.strftime('%Y-%m-%d')} to {split_info.val_end.strftime('%Y-%m-%d')}; held-out test data untouched). "
            f"Daily range ({daily_lower:,.0f}–{daily_upper:,.0f}) uses calibrated daily-total residuals rather than summing hourly bounds. "
            "This prediction interval reflects expected outcome spread (separate from explanation confidence and not a statistical confidence interval)."
        ),
    }


def evaluate_test_interval_coverage(
    val_forecasts_df: pd.DataFrame,
    test_forecasts_df: pd.DataFrame,
    lower_q: float = 0.10,
    upper_q: float = 0.90,
) -> pd.DataFrame:
    """Evaluate empirical hourly and daily-total interval coverage on held-out test observations.

    Calibrates residual quantiles strictly on pre-test validation observations, handles partial
    test days (< 24 observed hours) cleanly by summing only observed hours and scaling daily
    residual offsets proportionally by observed_hours/24 rather than converting NaNs to 0.
    """
    val_obs = _observed_slice(val_forecasts_df)
    test_obs = _observed_slice(test_forecasts_df)
    val_obs["residual"] = val_obs["actual_demand"].astype(float) - val_obs["predicted_demand"].astype(float)

    rows: List[Dict[str, Any]] = []
    for mkey, t_grp in test_obs.groupby("model_key"):
        v_grp = val_obs[val_obs["model_key"] == mkey].copy()
        if v_grp.empty:
            continue

        # Hourly residual quantiles by workingday
        hr_bounds: Dict[int, tuple] = {}
        for wk in (0, 1):
            sub_r = v_grp[v_grp["workingday"] == wk]["residual"]
            use_r = sub_r if len(sub_r) >= 48 else v_grp["residual"]
            hr_bounds[wk] = (min(0.0, float(use_r.quantile(lower_q))), max(0.0, float(use_r.quantile(upper_q))))

        t_copy = t_grp.copy()
        t_copy["q_lo"] = t_copy["workingday"].map(lambda w: hr_bounds.get(int(w), hr_bounds[1])[0])
        t_copy["q_hi"] = t_copy["workingday"].map(lambda w: hr_bounds.get(int(w), hr_bounds[1])[1])
        t_copy["lo"] = np.clip(t_copy["predicted_demand"] + t_copy["q_lo"], 0.0, None)
        t_copy["hi"] = np.maximum(t_copy["predicted_demand"], t_copy["predicted_demand"] + t_copy["q_hi"])
        t_copy["covered"] = (t_copy["actual_demand"] >= t_copy["lo"]) & (t_copy["actual_demand"] <= t_copy["hi"])
        t_copy["width"] = t_copy["hi"] - t_copy["lo"]

        # Daily-total residual quantiles from complete 24h validation days
        v_daily = (
            v_grp.groupby("forecast_date", as_index=False)
            .agg(
                actual_total=("actual_demand", "sum"),
                predicted_total=("predicted_demand", "sum"),
                obs_hours=("actual_demand", "count"),
                workingday=("workingday", "first"),
            )
        )
        v_comp = v_daily[v_daily["obs_hours"] == 24].copy()
        if v_comp.empty:
            v_comp = v_daily.copy()
        v_comp["d_res"] = v_comp["actual_total"] - v_comp["predicted_total"]

        d_bounds: Dict[int, tuple] = {}
        for wk in (0, 1):
            sub_dr = v_comp[v_comp["workingday"] == wk]["d_res"]
            use_dr = sub_dr if len(sub_dr) >= 8 else v_comp["d_res"]
            d_bounds[wk] = (min(0.0, float(use_dr.quantile(lower_q))), max(0.0, float(use_dr.quantile(upper_q))))

        # Evaluate daily sums strictly over observed hours per test date
        t_daily = (
            t_copy.groupby("forecast_date", as_index=False)
            .agg(
                actual_total=("actual_demand", "sum"),
                predicted_total=("predicted_demand", "sum"),
                obs_hours=("actual_demand", "count"),
                workingday=("workingday", "first"),
                holiday=("holiday", "max"),
            )
        )
        t_daily["scale"] = t_daily["obs_hours"].astype(float) / 24.0
        t_daily["dq_lo"] = t_daily.apply(lambda r: d_bounds[int(r["workingday"])][0] * float(r["scale"]), axis=1)
        t_daily["dq_hi"] = t_daily.apply(lambda r: d_bounds[int(r["workingday"])][1] * float(r["scale"]), axis=1)
        t_daily["d_lo"] = np.clip(t_daily["predicted_total"] + t_daily["dq_lo"], 0.0, None)
        t_daily["d_hi"] = np.maximum(t_daily["predicted_total"], t_daily["predicted_total"] + t_daily["dq_hi"])
        t_daily["d_covered"] = (t_daily["actual_total"] >= t_daily["d_lo"]) & (t_daily["actual_total"] <= t_daily["d_hi"])
        t_daily["d_width"] = t_daily["d_hi"] - t_daily["d_lo"]

        complete_test = t_daily[t_daily["obs_hours"] == 24]
        rows.append(
            {
                "model_key": str(mkey),
                "model_name": str(t_copy["model_name"].iloc[0]),
                "nominal_pct": int(round((upper_q - lower_q) * 100)),
                "hourly_obs_count": int(len(t_copy)),
                "hourly_coverage_pct": float(t_copy["covered"].mean() * 100.0),
                "mean_hourly_width": float(t_copy["width"].mean()),
                "daily_total_days": int(len(t_daily)),
                "daily_coverage_all_days_pct": float(t_daily["d_covered"].mean() * 100.0),
                "complete_24h_days": int(len(complete_test)),
                "daily_coverage_complete_24h_pct": float(complete_test["d_covered"].mean() * 100.0) if not complete_test.empty else 0.0,
                "mean_daily_width": float(t_daily["d_width"].mean()),
            }
        )

    return pd.DataFrame(rows).sort_values("hourly_coverage_pct", ascending=False).reset_index(drop=True)


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and monitoring arrays."""
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    if len(exp_clean) < 10 or len(act_clean) < 10:
        return 0.0

    unique_vals = np.unique(exp_clean)
    if len(unique_vals) <= bins:
        edges = np.concatenate([[-np.inf], (unique_vals[:-1] + unique_vals[1:]) / 2.0, [np.inf]])
    else:
        quantiles = np.linspace(0.0, 1.0, bins + 1)
        raw_edges = np.unique(np.quantile(exp_clean, quantiles))
        if len(raw_edges) < 3:
            return 0.0
        raw_edges[0] = -np.inf
        raw_edges[-1] = np.inf
        edges = raw_edges

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, len(exp_clean)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(act_clean)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _psi_status(psi_val: float) -> str:
    if psi_val >= 0.25:
        return "Notable Shift (PSI >= 0.25)"
    if psi_val >= 0.10:
        return "Moderate Shift (0.10 <= PSI < 0.25)"
    return "Stable (PSI < 0.10)"


def compute_drift_monitoring(
    full_df: pd.DataFrame,
    test_forecasts_df: pd.DataFrame,
    split_info: Any,
    model_key: str,
) -> Dict[str, Any]:
    """Compute feature distribution PSI and rolling test error/bias drift signals."""
    cfg = FeatureConfig(history_window_days=28, lag_mode="lag_24", include_rolling=False)
    X_train_full, _ = build_features(
        full_df.loc[full_df.index <= split_info.train_end],
        config=cfg,
        forecast_origin=split_info.train_end,
    )
    X_val_full, _ = build_features(
        full_df.loc[full_df.index <= split_info.val_end],
        config=cfg,
        forecast_origin=split_info.val_end,
    )
    X_test_full, _ = build_features(full_df, config=cfg, forecast_origin=split_info.test_end)

    X_train = X_train_full.dropna()
    X_val = X_val_full.loc[X_val_full.index >= split_info.val_start].dropna()
    X_test = X_test_full.loc[X_test_full.index >= split_info.test_start].dropna()

    monitored_features = [
        ("lag_24", "Yesterday Same-Hour Demand"),
        ("hr", "Hour of Day"),
        ("workingday", "Working-Day Schedule"),
    ]
    psi_rows: List[Dict[str, Any]] = []
    for col, label in monitored_features:
        psi_val_period = _compute_psi(X_train[col].to_numpy(dtype=float), X_val[col].to_numpy(dtype=float))
        psi_test_period = _compute_psi(X_train[col].to_numpy(dtype=float), X_test[col].to_numpy(dtype=float))
        psi_rows.append(
            {
                "feature_label": label,
                "raw_feature": col,
                "psi_train_vs_val": round(psi_val_period, 4),
                "psi_train_vs_test": round(psi_test_period, 4),
                "status": _psi_status(psi_test_period),
            }
        )
    psi_df = pd.DataFrame(psi_rows)

    # Rolling 7-day MAE & Bias trend across held-out 28-day test window
    obs = _observed_slice(test_forecasts_df[test_forecasts_df["model_key"] == model_key].copy())
    obs["signed_error"] = obs["predicted_demand"].astype(float) - obs["actual_demand"].astype(float)
    obs["abs_err"] = obs["signed_error"].abs()

    daily = (
        obs.groupby("forecast_date", as_index=False)
        .agg(daily_mae=("abs_err", "mean"), daily_bias=("signed_error", "mean"))
        .sort_values("forecast_date")
    )
    daily["rolling_7d_mae"] = daily["daily_mae"].rolling(7, min_periods=1).mean()
    daily["rolling_7d_bias"] = daily["daily_bias"].rolling(7, min_periods=1).mean()

    early_mae = float(daily["daily_mae"].head(14).mean()) if len(daily) >= 14 else float(daily["daily_mae"].mean())
    late_mae = float(daily["daily_mae"].tail(14).mean()) if len(daily) >= 14 else float(daily["daily_mae"].mean())
    mae_change_pct = ((late_mae - early_mae) / early_mae * 100.0) if early_mae > 1e-6 else 0.0
    max_psi = float(psi_df["psi_train_vs_test"].max()) if not psi_df.empty else 0.0
    late_bias = float(daily["daily_bias"].tail(14).mean())

    investigate_flag = (max_psi >= 0.25) or (mae_change_pct >= 25.0) or (abs(late_bias) >= 40.0)
    if investigate_flag:
        advisory = (
            "Investigate Retraining: Elevated late-December error, signed overprediction bias, or input demand "
            "shift detected. This is a monitoring signal—not automatic proof of invalidation; review seasonal/holiday "
            "effects before manually scheduling retraining (no automatic retraining is triggered)."
        )
    else:
        advisory = (
            "Monitoring Stable: Input feature distributions and error drift remain within typical operational bounds. "
            "Continue routine monitoring without automatic retraining."
        )

    return {
        "psi_df": psi_df,
        "rolling_error_df": daily,
        "max_psi": max_psi,
        "early_14d_mae": early_mae,
        "late_14d_mae": late_mae,
        "mae_change_pct": mae_change_pct,
        "late_14d_bias": late_bias,
        "investigate_retraining": investigate_flag,
        "advisory": advisory,
        "monitoring_disclaimer": (
            "Drift indicators are statistical monitoring signals comparing December test conditions against the "
            "multi-year training distribution; seasonal demand dips do not automatically invalidate the fitted model."
        ),
    }
