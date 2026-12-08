"""Forecast accuracy metrics and segmented error analysis."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _observed_slice(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Filter forecast rows to observed ground-truth hours so missing raw timestamps do not distort metrics."""
    obs = forecast_df.dropna(subset=["actual_demand"]).copy()
    if "is_observed" in obs.columns:
        obs = obs[obs["is_observed"].astype(bool)]
    return obs


def compute_overall_metrics(forecast_df: pd.DataFrame) -> Dict[str, float]:
    """Compute overall MAE, RMSE, Bias, and daily average error on observed hours."""
    obs = _observed_slice(forecast_df)
    if obs.empty:
        raise ValueError("No observed actual demand rows available for metric evaluation.")

    y_true = obs["actual_demand"].to_numpy(dtype=float)
    y_pred = obs["predicted_demand"].to_numpy(dtype=float)
    daily_totals = obs.groupby("forecast_date")[["actual_demand", "predicted_demand"]].sum()
    daily_mae = compute_mae(daily_totals["actual_demand"].values, daily_totals["predicted_demand"].values)

    return {
        "mae": compute_mae(y_true, y_pred),
        "mse": float(np.mean((y_pred - y_true) ** 2)),
        "rmse": compute_rmse(y_true, y_pred),
        "bias": float(np.mean(y_pred - y_true)),
        "daily_total_mae": daily_mae,
        "evaluated_hours": int(len(obs)),
        "evaluated_days": int(obs["forecast_date"].nunique()),
    }


def compute_daily_metrics(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-day MAE, RMSE, actual total, and predicted total."""
    obs = _observed_slice(forecast_df)
    rows = []
    for (model_key, date_str), grp in obs.groupby(["model_key", "forecast_date"]):
        rows.append(
            {
                "model_key": model_key,
                "forecast_date": date_str,
                "mae": compute_mae(grp["actual_demand"].values, grp["predicted_demand"].values),
                "mse": float(np.mean((grp["actual_demand"].values - grp["predicted_demand"].values) ** 2)),
                "rmse": compute_rmse(grp["actual_demand"].values, grp["predicted_demand"].values),
                "actual_total": float(grp["actual_demand"].sum()),
                "predicted_total": float(grp["predicted_demand"].sum()),
                "observed_hours": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def compute_hourly_metrics(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE and RMSE broken down by hour of day (0-23)."""
    obs = _observed_slice(forecast_df)
    rows = []
    for (model_key, hr), grp in obs.groupby(["model_key", "hr"]):
        rows.append(
            {
                "model_key": model_key,
                "hr": int(hr),
                "mae": compute_mae(grp["actual_demand"].values, grp["predicted_demand"].values),
                "rmse": compute_rmse(grp["actual_demand"].values, grp["predicted_demand"].values),
                "mean_actual": float(grp["actual_demand"].mean()),
                "mean_predicted": float(grp["predicted_demand"].mean()),
            }
        )
    return pd.DataFrame(rows)


def compute_segment_metrics(
    forecast_df: pd.DataFrame,
    unusual_low_q: float = 0.15,
    unusual_high_q: float = 0.85,
) -> pd.DataFrame:
    """Compute segmented MAE/RMSE across weekdays, weekends, holidays, and unusual-demand days."""
    obs = _observed_slice(forecast_df)
    daily_actual = obs.groupby("forecast_date")["actual_demand"].sum()
    low_thresh = float(daily_actual.quantile(unusual_low_q))
    high_thresh = float(daily_actual.quantile(unusual_high_q))
    unusual_dates = set(
        daily_actual[(daily_actual <= low_thresh) | (daily_actual >= high_thresh)].index
    )

    rows = []
    for model_key, mgrp in obs.groupby("model_key"):
        segments = {
            "All Test Hours": mgrp,
            "Weekdays (Mon–Fri)": mgrp[~mgrp["weekday"].isin([0, 6])],
            "Weekends (Sat–Sun)": mgrp[mgrp["weekday"].isin([0, 6])],
            "Holidays": mgrp[mgrp["holiday"] == 1],
            "Non-Holidays": mgrp[mgrp["holiday"] == 0],
            "Unusual-Demand Days (Extreme 30%)": mgrp[mgrp["forecast_date"].isin(unusual_dates)],
        }
        for seg_name, sgrp in segments.items():
            if sgrp.empty:
                continue
            rows.append(
                {
                    "model_key": model_key,
                    "segment": seg_name,
                    "hours": int(len(sgrp)),
                    "mae": compute_mae(sgrp["actual_demand"].values, sgrp["predicted_demand"].values),
                    "rmse": compute_rmse(sgrp["actual_demand"].values, sgrp["predicted_demand"].values),
                }
            )
    return pd.DataFrame(rows)


from src.utils.formatting import format_hour_dual

def _format_hour_label(hr: int) -> str:
    """Format 0-23 integer hour into dual 12-hour + 24-hour label."""
    return format_hour_dual(hr)


def compute_day_alignment_summary(day_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute honest predicted-vs-actual daily alignment and peak-hour match metrics.

    Handles missing or future dates cleanly without fabricating actual demand.
    """
    df = day_df.sort_values("hr").reset_index(drop=True)
    pred_top3_rows = (
        df.sort_values("predicted_demand", ascending=False)
        .head(3)
        .reset_index(drop=True)
    )
    predicted_top3 = [
        {
            "rank": idx + 1,
            "hr": int(r["hr"]),
            "hour_label": _format_hour_label(int(r["hr"])),
            "predicted_demand": float(r["predicted_demand"]),
        }
        for idx, r in pred_top3_rows.iterrows()
    ]

    obs = _observed_slice(df)
    predicted_total_24h = float(df["predicted_demand"].sum())

    if obs.empty:
        return {
            "has_actuals": False,
            "observed_hours": 0,
            "predicted_total": predicted_total_24h,
            "predicted_observed_total": 0.0,
            "actual_total": None,
            "daily_diff": None,
            "daily_abs_diff": None,
            "mae": None,
            "rmse": None,
            "bias": None,
            "direction_label": "Awaiting actual demand",
            "predicted_top3": predicted_top3,
            "actual_top3": [],
            "predicted_peak_hr": predicted_top3[0]["hr"] if predicted_top3 else None,
            "predicted_peak_label": predicted_top3[0]["hour_label"] if predicted_top3 else "",
            "predicted_peak_val": predicted_top3[0]["predicted_demand"] if predicted_top3 else 0.0,
            "actual_peak_hr": None,
            "actual_peak_label": "Not yet recorded",
            "actual_peak_val": None,
            "peak_hour_shift": None,
            "peak_demand_diff": None,
            "error_at_actual_peak": None,
            "top3_overlap_count": 0,
            "alignment_status": "Pending actual demand",
            "alignment_detail": "Actual demand has not been recorded yet for this date.",
        }

    yt = obs["actual_demand"].to_numpy(dtype=float)
    yp = obs["predicted_demand"].to_numpy(dtype=float)
    pred_obs_total = float(np.sum(yp))
    act_obs_total = float(np.sum(yt))
    daily_diff = pred_obs_total - act_obs_total
    daily_abs_diff = abs(daily_diff)
    mae = compute_mae(yt, yp)
    rmse = compute_rmse(yt, yp)
    bias = float(np.mean(yp - yt))

    if daily_abs_diff <= max(50.0, 0.03 * max(1.0, act_obs_total)):
        direction_label = "Closely aligned"
    elif daily_diff > 0:
        direction_label = "Overpredicted"
    else:
        direction_label = "Underpredicted"

    act_top3_rows = (
        obs.sort_values("actual_demand", ascending=False)
        .head(3)
        .reset_index(drop=True)
    )
    actual_top3 = [
        {
            "rank": idx + 1,
            "hr": int(r["hr"]),
            "hour_label": _format_hour_label(int(r["hr"])),
            "actual_demand": float(r["actual_demand"]),
            "predicted_demand": float(r["predicted_demand"]),
        }
        for idx, r in act_top3_rows.iterrows()
    ]

    pred_p1 = predicted_top3[0]
    act_p1 = actual_top3[0]
    shift = abs(int(pred_p1["hr"]) - int(act_p1["hr"]))
    pred_at_act_peak = float(act_p1["predicted_demand"])
    peak_demand_diff = float(pred_p1["predicted_demand"]) - float(act_p1["actual_demand"])
    error_at_actual_peak = pred_at_act_peak - float(act_p1["actual_demand"])

    pred_top3_set = {p["hr"] for p in predicted_top3}
    act_top3_set = {a["hr"] for a in actual_top3}
    overlap_cnt = len(pred_top3_set.intersection(act_top3_set))

    if shift == 0:
        align_status = "Exact peak match"
        align_detail = (
            f"Both forecast and actual demand peaked at {pred_p1['hour_label']} "
            f"({pred_p1['predicted_demand']:,.0f} predicted vs. {act_p1['actual_demand']:,.0f} actual)."
        )
    elif shift == 1:
        align_status = "Within 1 hour"
        align_detail = (
            f"Predicted peak at {pred_p1['hour_label']} was 1 hour away from actual peak at {act_p1['hour_label']} "
            f"({overlap_cnt}/3 top peak hours overlapped)."
        )
    else:
        align_status = f"Shifted by {shift} hours"
        align_detail = (
            f"Predicted peak was {pred_p1['hour_label']} ({pred_p1['predicted_demand']:,.0f}/hr), while actual "
            f"demand peaked at {act_p1['hour_label']} ({act_p1['actual_demand']:,.0f}/hr; {overlap_cnt}/3 top hours matched)."
        )

    return {
        "has_actuals": True,
        "observed_hours": int(len(obs)),
        "predicted_total": predicted_total_24h,
        "predicted_observed_total": pred_obs_total,
        "actual_total": act_obs_total,
        "daily_diff": daily_diff,
        "daily_abs_diff": daily_abs_diff,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "direction_label": direction_label,
        "predicted_top3": predicted_top3,
        "actual_top3": actual_top3,
        "predicted_peak_hr": int(pred_p1["hr"]),
        "predicted_peak_label": pred_p1["hour_label"],
        "predicted_peak_val": float(pred_p1["predicted_demand"]),
        "actual_peak_hr": int(act_p1["hr"]),
        "actual_peak_label": act_p1["hour_label"],
        "actual_peak_val": float(act_p1["actual_demand"]),
        "peak_hour_shift": int(shift),
        "peak_demand_diff": float(peak_demand_diff),
        "error_at_actual_peak": float(error_at_actual_peak),
        "top3_overlap_count": int(overlap_cnt),
        "alignment_status": align_status,
        "alignment_detail": align_detail,
    }


def compute_peak_alignment_summary(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize top-1 and top-3 peak-hour alignment across all observed days per model."""
    rows: List[Dict[str, Any]] = []
    for model_key, mgrp in forecast_df.groupby("model_key"):
        exact_hits = 0
        within_1h_hits = 0
        overlaps: List[float] = []
        peak_gaps: List[float] = []
        n_days = 0
        for _, dgrp in mgrp.groupby("forecast_date"):
            summary = compute_day_alignment_summary(dgrp)
            if not summary["has_actuals"]:
                continue
            n_days += 1
            if summary["peak_hour_shift"] == 0:
                exact_hits += 1
            if summary["peak_hour_shift"] is not None and summary["peak_hour_shift"] <= 1:
                within_1h_hits += 1
            overlaps.append(summary["top3_overlap_count"] / 3.0 * 100.0)
            peak_gaps.append(abs(float(summary["peak_demand_diff"])))
        rows.append(
            {
                "model_key": str(model_key),
                "evaluated_days": n_days,
                "exact_peak1_match_pct": (exact_hits / max(1, n_days)) * 100.0,
                "within_1h_peak1_pct": (within_1h_hits / max(1, n_days)) * 100.0,
                "top3_overlap_pct": float(np.mean(overlaps)) if overlaps else 0.0,
                "mean_abs_peak_gap": float(np.mean(peak_gaps)) if peak_gaps else 0.0,
            }
        )
    return pd.DataFrame(rows)
