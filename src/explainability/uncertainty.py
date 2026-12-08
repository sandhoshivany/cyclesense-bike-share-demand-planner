"""Honest uncertainty detection, 3-tier reliability classification, and retrospective weather context."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.holidays import get_holiday_context
from src.utils.config import TARGET_COLUMN, WEATHER_MAP


def assess_forecast_uncertainty(
    masked_df: pd.DataFrame,
    target_date: pd.Timestamp,
    train_df: pd.DataFrame,
    daily_predictions_by_model: Optional[Dict[str, np.ndarray]] = None,
    validation_daily_df: Optional[pd.DataFrame] = None,
    weather_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Evaluate forecast reliability strictly from training stats, known calendar flags, and history <= D-1 23:00.

    Returns a three-tier reliability classification without fabricating confidence percentages:
      1. Normal forecast conditions (weather-unverified)
      2. Unusual or potentially disruptive conditions ('Use caution')
      3. Conditions where forecast reliability cannot be established ('Lower reliability')
    """
    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    day_end = target_day + pd.Timedelta(hours=23)

    cal_day = masked_df.loc[(masked_df.index >= target_day) & (masked_df.index <= day_end)]
    holiday_ctx = get_holiday_context(target_day, full_df=cal_day if not cal_day.empty else None)
    is_holiday = bool(holiday_ctx["is_holiday"])
    holiday_label = str(holiday_ctx.get("holiday_name") or "Public Holiday")
    is_working = 1 if holiday_ctx["is_workingday"] else 0
    season_val = int(cal_day["season"].iloc[0]) if not cal_day.empty and "season" in cal_day.columns else 1

    # Training-only reference distribution
    train_obs = train_df.dropna(subset=[TARGET_COLUMN]).copy()
    train_obs["date"] = train_obs.index.normalize()
    daily_totals = train_obs.groupby("date")[TARGET_COLUMN].sum()
    q05_daily = float(daily_totals.quantile(0.05))
    q95_daily = float(daily_totals.quantile(0.95))
    daily_std = float(daily_totals.std())

    train_roll_7d_std = train_obs[TARGET_COLUMN].rolling(168, min_periods=24).std().dropna()
    q90_volatility = float(train_roll_7d_std.quantile(0.90)) if not train_roll_7d_std.empty else 200.0

    # Strictly causal history <= D-1 23:00
    prev_day_start = target_day - pd.Timedelta(days=1)
    prev_week_start = target_day - pd.Timedelta(days=7)
    hist_allowed = masked_df.loc[masked_df.index <= forecast_origin]
    source_col = "cnt_causal_filled" if "cnt_causal_filled" in hist_allowed.columns else TARGET_COLUMN

    prev_24h = hist_allowed.loc[hist_allowed.index >= prev_day_start, source_col]
    prev_24h_observed = (
        hist_allowed.loc[hist_allowed.index >= prev_day_start, TARGET_COLUMN].dropna()
        if TARGET_COLUMN in hist_allowed.columns
        else prev_24h.dropna()
    )
    missing_recent_history = len(prev_24h_observed) < 12

    prev_7d = hist_allowed.loc[hist_allowed.index >= prev_week_start, source_col]
    prev_day_total = float(prev_24h.sum()) if not prev_24h.empty else float(daily_totals.mean())
    recent_vol = float(prev_7d.std()) if len(prev_7d) > 10 else 0.0

    # Two-day shift check (D-1 vs D-2)
    day_m2_start = target_day - pd.Timedelta(days=2)
    day_m2_end = target_day - pd.Timedelta(days=1) - pd.Timedelta(hours=1)
    prev_2d = hist_allowed.loc[(hist_allowed.index >= day_m2_start) & (hist_allowed.index <= day_m2_end), source_col]
    prev_2d_total = float(prev_2d.sum()) if not prev_2d.empty else prev_day_total
    recent_jump = abs(prev_day_total - prev_2d_total)

    reasons: List[str] = []
    severity_points = 0

    # 0. Missing prior-day records prevent establishing reliable lag anchors
    if missing_recent_history:
        reasons.append(
            f"Only {len(prev_24h_observed)} of 24 hourly rental counts were observed yesterday; "
            "missing prior-day data prevents reliable short-term anchoring."
        )
        severity_points += 3

    # 1. Public holiday check with explicit historical training support count
    holiday_train_days = int(train_obs[train_obs["holiday"] == 1]["date"].nunique())
    if is_holiday:
        reasons.append(
            f"Holiday caution ({holiday_label}): {holiday_ctx['date_display']} is a public holiday "
            f"(only {holiday_train_days} public holiday days existed in 2011–2012 training history), "
            "when commuter patterns stop and irregular leisure ridership historically increases prediction errors."
        )
        severity_points += 2
    elif holiday_ctx.get("next_day_holiday_name"):
        reasons.append(
            f"Holiday-eve context: Tomorrow ({(target_day + pd.Timedelta(days=1)).strftime('%Y-%m-%d')}) is "
            f"{holiday_ctx['next_day_holiday_name']}, which may shift evening ridership slightly earlier on the selected day."
        )

    # 2. Rare calendar combination in training history
    cal_combo_count = int(
        train_obs[
            (train_obs["season"] == season_val)
            & (train_obs["workingday"] == is_working)
            & (train_obs["holiday"] == int(is_holiday))
        ]["date"].nunique()
    )
    if cal_combo_count < 5:
        reasons.append(
            f"Rare calendar combination in historical data (only {cal_combo_count} similar days observed)."
        )
        severity_points += 1

    # 3. Prior-day demand outside normal 5th-95th percentile range
    if prev_day_total < q05_daily or prev_day_total > q95_daily:
        band = "unusually low" if prev_day_total < q05_daily else "unusually high"
        reasons.append(
            f"Yesterday's demand ({prev_day_total:,.0f} rentals) was {band} compared with the typical "
            f"historical range ({q05_daily:,.0f}–{q95_daily:,.0f})."
        )
        severity_points += 1

    # 4. Abrupt day-to-day shift or top-decile 7-day volatility
    if recent_jump > 1.5 * daily_std:
        reasons.append(
            f"Recent day-to-day demand shifted sharply by {recent_jump:,.0f} rentals before forecast cutoff."
        )
        severity_points += 1
    if recent_vol > q90_volatility:
        reasons.append(
            "Demand volatility over the past 7 days is in the highest 10% of historical variability."
        )
        severity_points += 1

    # 5. Strictly causal prior-day (<= D-1 23:00) adverse weather check
    prev_wx_severe = False
    if "weathersit" in hist_allowed.columns:
        prev_24h_wx = hist_allowed.loc[hist_allowed.index >= prev_day_start, "weathersit"].dropna()
        if not prev_24h_wx.empty:
            wx_max = float(prev_24h_wx.max())
            wx_mean = float(prev_24h_wx.mean())
            if wx_max >= 3.0 or wx_mean >= 2.0:
                prev_wx_severe = True
                reasons.append(
                    "Yesterday experienced rain, snow, or persistent cloudy weather; if unsettled weather "
                    "continues tomorrow, actual demand may deviate significantly because day-ahead weather "
                    "is not included in the forecast."
                )
                severity_points += 1

    # 5b. Active forecast/scenario weather anomaly check (live Open-Meteo or operator weather scenario)
    scenario_wx_adverse = False
    if weather_override is not None and not weather_override.empty:
        ws_vals = weather_override["wx_weathersit"].astype(float) if "wx_weathersit" in weather_override.columns else pd.Series([1.0])
        temp_vals = weather_override["wx_temp"].astype(float) * 41.0 if "wx_temp" in weather_override.columns else pd.Series([16.0])
        wind_vals = weather_override["wx_windspeed"].astype(float) * 67.0 if "wx_windspeed" in weather_override.columns else pd.Series([12.0])
        ws_max_sc = int(round(float(ws_vals.max())))
        temp_mean_sc = float(temp_vals.mean())
        wind_max_sc = float(wind_vals.max())
        wx_train_hrs = int((train_obs["weathersit"] == ws_max_sc).sum()) if "weathersit" in train_obs.columns else 0

        if ws_max_sc >= 3:
            scenario_wx_adverse = True
            reasons.append(
                f"Weather caution: Selected scenario includes adverse precipitation (category {ws_max_sc}; "
                f"{wx_train_hrs:,} matching hours in historical training data). Actual ridership may drop sharply "
                "or vary more than usual."
            )
            severity_points += 2 if ws_max_sc == 4 or wx_train_hrs < 50 else 1
        if temp_mean_sc <= 4.0 or temp_mean_sc >= 30.0:
            scenario_wx_adverse = True
            reasons.append(
                f"Weather caution: Extreme projected temperature ({temp_mean_sc:.1f}°C) lies near the edge of "
                "typical Washington, D.C. riding conditions."
            )
            severity_points += 1
        if wind_max_sc >= 28.0:
            scenario_wx_adverse = True
            reasons.append(
                f"Weather caution: Strong projected winds ({wind_max_sc:.0f} km/h) increase demand uncertainty."
            )
            severity_points += 1

    # 6. Inter-model disagreement check
    model_spread_pct = 0.0
    if daily_predictions_by_model and len(daily_predictions_by_model) >= 2:
        totals = [float(np.sum(arr)) for arr in daily_predictions_by_model.values()]
        mean_tot = float(np.mean(totals))
        spread = float(np.max(totals) - np.min(totals))
        model_spread_pct = (spread / mean_tot * 100.0) if mean_tot > 0 else 0.0
        if model_spread_pct > 25.0:
            reasons.append(
                f"Forecasting models disagree substantially on tomorrow's total "
                f"(a gap of {spread:,.0f} rentals, or {model_spread_pct:.1f}%)."
            )
            severity_points += 2
        elif model_spread_pct > 15.0:
            reasons.append(
                f"Forecasting models show moderate disagreement ({model_spread_pct:.1f}% spread in daily totals)."
            )
            severity_points += 1

    # 7. Historical validation note on holidays
    if validation_daily_df is not None and not validation_daily_df.empty and is_holiday:
        reasons.append(
            f"Forecasts for {holiday_label} generated from the D-1 23:00 cutoff cannot adjust for unanticipated "
            "holiday-day weather shifts unless an active weather scenario is applied, further widening expected error."
        )

    # Strict 3-tier classification (never claims unconditional high reliability because future weather is unknown)
    if severity_points >= 3 or missing_recent_history:
        label = "Lower reliability"
        condition_category = "Reliability cannot be established"
        badge_color = "red"
        interpretation_guidance = (
            "Multiple unusual, severe-weather, holiday, or missing-data signals are present. "
            "Treat this forecast as a rough planning reference only, cross-check live conditions, and "
            "prepare contingency staffing."
        )
    elif severity_points >= 1:
        label = "Use caution"
        condition_category = "Unusual or potentially disruptive conditions"
        badge_color = "amber"
        interpretation_guidance = (
            "Unusual recent demand, adverse weather, holiday scheduling, or model disagreement "
            "increases uncertainty. Confirm local weather conditions before locking in fleet deployment."
        )
    else:
        label = "Normal forecast conditions"
        condition_category = (
            "Normal scenario conditions"
            if weather_override is not None
            else "Normal forecast conditions (weather-unverified)"
        )
        badge_color = "green"
        reasons.append(
            "Recent demand levels, calendar schedule, weather bounds, and model agreement are within normal historical ranges."
        )
        if weather_override is None:
            reasons.append(
                "Weather caveat: Historical backtesting excludes tomorrow's actual weather at D-1 23:00, relying on causal prior-day weather proxies."
            )
        else:
            reasons.append(
                "Scenario basis: Forecast reflects the active Open-Meteo or operator-selected weather scenario rather than observed ground truth."
            )
        interpretation_guidance = (
            "Normal historical demand and schedule patterns apply. Confirm local weather reports before finalizing shift deployment."
        )

    return {
        "reliability_label": label,
        "condition_category": condition_category,
        "badge_color": badge_color,
        "severity_points": severity_points,
        "is_unusual_day": severity_points >= 1,
        "reasons": reasons,
        "interpretation_guidance": interpretation_guidance,
        "holiday_context": holiday_ctx,
        "diagnostics": {
            "is_holiday": is_holiday,
            "holiday_name": holiday_ctx.get("holiday_name"),
            "next_day_holiday_name": holiday_ctx.get("next_day_holiday_name"),
            "prev_day_holiday_name": holiday_ctx.get("prev_day_holiday_name"),
            "holiday_train_days": holiday_train_days,
            "missing_recent_history": missing_recent_history,
            "prev_wx_severe": prev_wx_severe,
            "scenario_wx_adverse": scenario_wx_adverse,
            "prev_day_total": prev_day_total,
            "training_q05_daily": q05_daily,
            "training_q95_daily": q95_daily,
            "recent_day_to_day_jump": recent_jump,
            "model_spread_pct": model_spread_pct,
        },
        "limitations_note": (
            "At forecast time (D-1 23:00), realized next-day weather is unknown; historical backtesting uses causal "
            "prior-day weather proxies while interactive planning evaluates user-selected or live Open-Meteo scenarios."
        ),
    }


def assess_retrospective_weather_context(
    full_df: pd.DataFrame,
    target_date: pd.Timestamp,
) -> Dict[str, Any]:
    """Post-hoc evaluation helper describing actual recorded weather on a held-out test day.

    Strictly separated from forecasting inputs and pre-forecast reliability checks; used solely
    during retrospective evaluation so operators can interpret why forecast errors occurred on
    bad-weather or holiday test dates.
    """
    target_day = pd.Timestamp(target_date).normalize()
    day_end = target_day + pd.Timedelta(hours=23)
    day_slice = full_df.loc[(full_df.index >= target_day) & (full_df.index <= day_end)]

    if day_slice.empty or "weathersit" not in day_slice.columns:
        return {"has_weather_data": False, "is_bad_weather_day": False, "is_holiday": False}

    is_holiday = bool((day_slice["holiday"] == 1).any()) if "holiday" in day_slice.columns else False
    wx = day_slice["weathersit"].dropna()
    if wx.empty:
        return {"has_weather_data": False, "is_bad_weather_day": False, "is_holiday": is_holiday}

    max_wx = int(wx.max())
    mean_wx = float(wx.mean())
    adverse_hours = int((wx >= 3).sum())
    mist_hours = int((wx == 2).sum())
    is_bad_weather = bool(max_wx >= 3 or mean_wx >= 2.0)

    temp_c = float(day_slice["temp"].mean() * 41.0) if "temp" in day_slice.columns and day_slice["temp"].notna().any() else None
    dominant_label = WEATHER_MAP.get(max_wx, "Mixed weather")

    if adverse_hours > 0:
        summary = f"{dominant_label} occurred across {adverse_hours} hour(s)"
    elif mist_hours > 0:
        summary = f"Overcast / misty conditions across {mist_hours} hour(s)"
    else:
        summary = "Mostly clear / mild weather observed"
    if temp_c is not None:
        summary += f" (average temperature {temp_c:.1f} °C)"

    if is_bad_weather and is_holiday:
        interpretation = (
            f"Evaluation Context (Not Used in Forecast): Actual recorded records show both a public holiday and "
            f"adverse weather ({summary}). Because day-ahead forecasts deliberately exclude tomorrow's unknown weather "
            f"and holiday ridership drops sharply in bad weather, the model overpredicts relative to realized rentals."
        )
    elif is_bad_weather:
        interpretation = (
            f"Evaluation Context (Not Used in Forecast): Actual recorded weather on this date included adverse conditions "
            f"({summary}). Because real-time next-day weather is unavailable when generating a 24-hour-ahead forecast, "
            f"the model could not anticipate this weather shift—explaining lower realized demand compared with predicted levels."
        )
    elif is_holiday:
        interpretation = (
            "Evaluation Context (Not Used in Forecast): This date is a public holiday, where non-commuter leisure "
            "demand varies widely compared with regular workdays even under mild weather."
        )
    else:
        interpretation = (
            f"Evaluation Context (Not Used in Forecast): Actual recorded weather was {summary}. "
            "No severe weather disruption was observed during evaluation."
        )

    return {
        "has_weather_data": True,
        "is_bad_weather_day": is_bad_weather,
        "is_holiday": is_holiday,
        "max_weathersit": max_wx,
        "mean_weathersit": mean_wx,
        "adverse_hours": adverse_hours,
        "weather_summary": summary,
        "interpretation_note": interpretation,
    }
