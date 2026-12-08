"""Peak bike planning buffer calculations and 24-hour selected-day CSV export."""

from __future__ import annotations

import csv
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.config import WEATHER_MAP
from src.utils.formatting import format_hour_dual

MODEL_SHORT_FILENAMES: Dict[str, str] = {
    "hist_gradient_boosting": "HistGBM",
    "sarima": "SARIMA",
    "seasonal_naive": "SeasonalNaive",
}


def _format_hour_24(hr: int) -> str:
    return f"{int(hr):02d}:00"


def _format_hour_ampm(hr: int) -> str:
    return format_hour_dual(hr)


def compute_peak_bike_requirement(
    day_forecast_df: pd.DataFrame,
    buffer_pct: float = 10.0,
) -> Dict[str, Any]:
    """Calculate transparent city-wide peak bike planning capacity with configurable buffer.

    Formula:
        suggested_planning_capacity = ceil(expected_peak_rentals * (1 + buffer_pct / 100))
    """
    if day_forecast_df is None or day_forecast_df.empty:
        return {
            "peak_hr": 0,
            "peak_hour_label": "00:00",
            "peak_hour_ampm": "12 AM",
            "expected_peak_rentals": 0.0,
            "expected_peak_rounded": 0,
            "planning_buffer_pct": float(max(0.0, buffer_pct)),
            "suggested_planning_capacity": 0,
            "additional_buffer": 0,
            "total_suggested_availability": 0,
            "daily_predicted_total": 0.0,
            "formula_text": "No forecast rows available.",
            "planning_caveat": (
                "City-wide hourly rental estimate only. The UCI Bike Sharing dataset records total hourly "
                "trip starts across Washington, D.C., not simultaneous bikes in circulation or station dock inventory."
            ),
        }

    df = day_forecast_df.sort_values("hr").reset_index(drop=True)
    preds = np.clip(df["predicted_demand"].to_numpy(dtype=float), 0.0, None)
    hrs = df["hr"].to_numpy(dtype=int)

    peak_idx = int(np.argmax(preds))
    peak_hr = int(hrs[peak_idx])
    expected_peak_rentals = float(preds[peak_idx])
    expected_peak_rounded = int(round(expected_peak_rentals))

    buf = float(max(0.0, buffer_pct))
    suggested_capacity = (
        int(math.ceil(expected_peak_rentals * (1.0 + buf / 100.0)))
        if expected_peak_rentals > 0.0
        else 0
    )
    additional_buffer = max(0, suggested_capacity - expected_peak_rounded)

    return {
        "peak_hr": peak_hr,
        "peak_hour_label": format_hour_dual(peak_hr),
        "peak_hour_ampm": format_hour_dual(peak_hr),
        "expected_peak_rentals": expected_peak_rentals,
        "expected_peak_rounded": expected_peak_rounded,
        "planning_buffer_pct": round(buf, 1),
        "suggested_planning_capacity": suggested_capacity,
        "additional_buffer": additional_buffer,
        "total_suggested_availability": suggested_capacity,
        "daily_predicted_total": float(np.sum(preds)),
        "formula_text": (
            f"ceil({expected_peak_rentals:.1f} expected peak rentals × (1 + {buf:.0f}% / 100)) "
            f"= {suggested_capacity:,} bikes (city-wide hourly planning estimate)"
        ),
        "planning_caveat": (
            "Planning estimate reflects city-wide hourly rental volume at peak hour plus the chosen operational buffer. "
            "It does not represent simultaneous active bikes or station-specific dock stock."
        ),
    }


def _describe_override_weather_by_hour(
    weather_override: Optional[pd.DataFrame],
) -> Dict[int, str]:
    """Return human-readable hourly weather descriptions when scenario/live weather is active."""
    if weather_override is None or weather_override.empty:
        return {}
    out: Dict[int, str] = {}
    for _, row in weather_override.iterrows():
        hr = int(row["hr"]) if "hr" in row and pd.notna(row["hr"]) else None
        if hr is None:
            continue
        ws_code = int(round(float(row.get("wx_weathersit", 1))))
        ws_label = WEATHER_MAP.get(ws_code, "Clear / Partly Cloudy")
        temp_c = float(row.get("wx_temp", 0.4)) * 41.0
        hum_pct = float(row.get("wx_hum", 0.6)) * 100.0
        wind_kmh = float(row.get("wx_windspeed", 0.18)) * 67.0
        out[hr] = f"{ws_label} | {temp_c:.1f}C | {hum_pct:.0f}% RH | Wind {wind_kmh:.0f} km/h"
    return out


def _extract_structured_warning_fields(
    reasons: Optional[List[str]],
    fallback_warning: str,
) -> Dict[str, str]:
    """Split warning items into distinct complete fields so Excel displays them without jammed prose."""
    if isinstance(reasons, str):
        raw_reasons = [reasons]
    else:
        raw_reasons = list(reasons or [])
    items = [str(r).strip() for r in raw_reasons if str(r).strip()]
    if not items and fallback_warning and fallback_warning.strip() not in {"", "None"}:
        items = [part.strip() for part in fallback_warning.split(";") if part.strip()]

    hol_notes: List[str] = []
    wx_notes: List[str] = []
    agree_notes: List[str] = []
    other_notes: List[str] = []
    tags: List[str] = []

    for txt in items:
        low = txt.lower()
        if "holiday" in low:
            hol_notes.append(txt)
            if "Holiday Caution" not in tags:
                tags.append("Holiday Caution")
        elif "weather" in low or "rain" in low or "wind" in low or "temperature" in low:
            wx_notes.append(txt)
            if "Weather Caution" not in tags:
                tags.append("Weather Caution")
        elif "disagree" in low or "spread" in low:
            agree_notes.append(txt)
            if "Model Spread" not in tags:
                tags.append("Model Spread")
        else:
            other_notes.append(txt)
            if "Activity Shift" not in tags and ("recent" in low or "yesterday" in low or "missing" in low):
                tags.append("Activity Shift")

    return {
        "holiday_caution_note": " ".join(hol_notes) if hol_notes else "None",
        "weather_caution_note": " ".join(wx_notes) if wx_notes else "None",
        "model_agreement_note": " ".join(agree_notes) if agree_notes else "Models align cleanly (no wide spread)",
        "recent_activity_note": " ".join(other_notes) if other_notes else "Within normal recent historical range",
        "warning_summary": " | ".join(tags) if tags else "No cautions active",
    }


def build_selected_day_export_csv(
    day_forecast_df: pd.DataFrame,
    selected_date: Any,
    model_key: str,
    model_name: str,
    holiday_ctx: Dict[str, Any],
    buffer_info: Dict[str, Any],
    scenario_label: str = "Historical Weather Data — UCI Dataset (Prior-Evening Cutoff)",
    weather_override: Optional[pd.DataFrame] = None,
    reliability_label: str = "Normal forecast conditions",
    reliability_warning: str = "",
    uncertainty_reasons: Optional[List[str]] = None,
    top_driver_summary: str = "",
) -> Tuple[bytes, str, pd.DataFrame]:
    """Build a strictly 24-hour chronological CSV export for the selected forecast day.

    Actuals and forecast errors are left blank (NaN -> empty CSV cells) when realized demand
    has not been observed. Uses UTF-8 with BOM and full non-numeric quoting for Excel safety.
    """
    target_ts = pd.Timestamp(selected_date).normalize()
    date_str = target_ts.strftime("%Y-%m-%d")
    short_model = MODEL_SHORT_FILENAMES.get(model_key, model_key)
    filename = f"CycleSense_Forecast_{date_str}_{short_model}.csv"

    df = day_forecast_df.copy() if day_forecast_df is not None else pd.DataFrame()
    if not df.empty and "hr" in df.columns:
        df["hr"] = df["hr"].astype(int)
        df = df.drop_duplicates(subset=["hr"]).set_index("hr")
    else:
        df = pd.DataFrame(index=pd.Index([], dtype=int))

    # Top-3 peak hours from available predicted rows
    top3_hours = set()
    if "predicted_demand" in df.columns and not df.empty:
        top3_hours = set(
            int(h)
            for h in df["predicted_demand"].sort_values(ascending=False).head(3).index.tolist()
        )

    buf_pct = float(buffer_info.get("planning_buffer_pct", 10.0))
    peak_suggested = int(buffer_info.get("suggested_planning_capacity", 0))
    wx_desc_map = _describe_override_weather_by_hour(weather_override)
    day_type = (
        "Public Holiday"
        if holiday_ctx.get("is_holiday")
        else ("Weekend" if holiday_ctx.get("is_weekend") else "Working Day")
    )
    holiday_flag = 1 if holiday_ctx.get("is_holiday") else 0
    holiday_name = str(holiday_ctx.get("holiday_name") or "None")
    warn_fields = _extract_structured_warning_fields(uncertainty_reasons, reliability_warning)
    driver_text = top_driver_summary.strip() or "Calendar schedule & recent rental activity"

    rows: List[Dict[str, Any]] = []
    for hr in range(24):
        has_row = hr in df.index
        rec = df.loc[hr] if has_row else {}
        pred = float(rec["predicted_demand"]) if has_row and pd.notna(rec.get("predicted_demand")) else np.nan
        pred_clean = round(max(0.0, pred), 1) if pd.notna(pred) else np.nan

        lo = rec.get("pi_lower") if has_row else np.nan
        hi = rec.get("pi_upper") if has_row else np.nan
        lo_clean = round(max(0.0, float(lo)), 1) if pd.notna(lo) else np.nan
        hi_clean = round(max(0.0, float(hi)), 1) if pd.notna(hi) else np.nan

        actual_raw = (
            rec.get("cnt")
            if (has_row and "cnt" in df.columns)
            else (rec.get("actual_demand") if has_row else np.nan)
        )
        has_actual = pd.notna(actual_raw)
        actual_clean = round(float(actual_raw), 1) if has_actual else np.nan
        err_clean = round(pred_clean - actual_clean, 1) if (has_actual and pd.notna(pred_clean)) else np.nan
        abs_err_clean = round(abs(err_clean), 1) if pd.notna(err_clean) else np.nan

        hourly_suggested = (
            int(math.ceil(pred_clean * (1.0 + buf_pct / 100.0)))
            if pd.notna(pred_clean) and pred_clean > 0.0
            else (0 if pd.notna(pred_clean) else np.nan)
        )

        wx_summary = wx_desc_map.get(
            hr,
            "Prior-evening UCI weather history (day-ahead weather not used in baseline)",
        )
        obs_note = (
            "Observed historical record"
            if has_actual
            else "Missing or unavailable in source data (not fabricated)"
        )

        rows.append(
            {
                "date": date_str,
                "hour": hr,
                "hour_label": format_hour_dual(hr),
                "model_name": model_name,
                "day_type": day_type,
                "holiday_flag": holiday_flag,
                "holiday_name": holiday_name,
                "weather_scenario": scenario_label,
                "weather_summary": wx_summary,
                "predicted_rentals": pred_clean,
                "lower_bound": lo_clean,
                "upper_bound": hi_clean,
                "actual_rentals": actual_clean,
                "forecast_error": err_clean,
                "abs_error": abs_err_clean,
                "observation_status": obs_note,
                "planning_buffer_pct": round(buf_pct, 1),
                "hourly_suggested_availability": hourly_suggested,
                "peak_hour_suggested_capacity": peak_suggested,
                "is_top3_peak_hour": hr in top3_hours,
                "key_demand_driver": driver_text,
                "reliability_level": reliability_label,
                "warning_summary": warn_fields["warning_summary"],
                "holiday_caution_note": warn_fields["holiday_caution_note"],
                "weather_caution_note": warn_fields["weather_caution_note"],
                "model_agreement_note": warn_fields["model_agreement_note"],
                "recent_activity_note": warn_fields["recent_activity_note"],
            }
        )

    export_df = pd.DataFrame(rows)
    csv_bytes = export_df.to_csv(index=False, quoting=csv.QUOTE_NONNUMERIC).encode("utf-8-sig")
    return csv_bytes, filename, export_df
