"""City-level operational recommendation engine (strictly forecast-driven)."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.formatting import format_hour_dual


def _format_hour(hr: int) -> str:
    return format_hour_dual(hr)


def generate_operational_recommendations(
    day_forecast_df: pd.DataFrame,
    explanation: Dict[str, Any],
    weather_override: Optional[pd.DataFrame] = None,
    buffer_info: Optional[Dict[str, Any]] = None,
    holiday_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate hourly predictions, peaks, and uncertainty into city-level operational actions.

    Strictly avoids station-level claims, station names, or invented bike relocation counts,
    because the UCI dataset provides city-wide aggregate hourly rentals only.
    """
    df = day_forecast_df.sort_values("hr").reset_index(drop=True)
    preds = df["predicted_demand"].to_numpy(dtype=float)
    hrs = df["hr"].to_numpy(dtype=int)

    predicted_total = float(np.sum(preds))
    comp_total = float(explanation.get("comparable_day_total", predicted_total))
    pct_diff = ((predicted_total - comp_total) / comp_total * 100.0) if comp_total > 0 else 0.0
    peaks = explanation.get("peak_hours", [])
    uncertainty = explanation.get("uncertainty", {})
    reliability = uncertainty.get("reliability_label", "Normal reliability")

    actions: List[Dict[str, str]] = []

    # 1. Morning vs. Evening peak preparation
    morning_mask = (hrs >= 6) & (hrs <= 10)
    evening_mask = (hrs >= 16) & (hrs <= 20)
    midday_mask = (hrs >= 11) & (hrs <= 15)

    morning_peak_idx = int(np.argmax(preds * morning_mask))
    evening_peak_idx = int(np.argmax(preds * evening_mask))
    morning_peak_val = float(preds[morning_peak_idx])
    evening_peak_val = float(preds[evening_peak_idx])

    if peaks:
        top_peak = peaks[0]
        top_hr = int(top_peak["hr"])
        prep_hr = max(0, top_hr - 1)
        if top_peak["difference_vs_comparable"] > 35:
            actions.append(
                {
                    "priority": "High",
                    "window": f"{_format_hour(prep_hr)} – {_format_hour(min(23, top_hr + 1))}",
                    "title": f"Prepare for elevated peak around {top_peak['hour_label']}",
                    "recommendation": (
                        f"Peak demand is forecast at {top_peak['hour_label']} (~{top_peak['predicted_rentals']:.0f} rentals, "
                        f"{top_peak['difference_vs_comparable']:+.0f} above typical comparable hours). "
                        f"Stage city-wide fleet readiness and field crew coverage at least 1 hour prior ({_format_hour(prep_hr)})."
                    ),
                }
            )

    if evening_peak_val > morning_peak_val * 1.15 and evening_peak_val > 200:
        actions.append(
            {
                "priority": "Medium",
                "window": f"{_format_hour(16)} – {_format_hour(20)}",
                "title": "Prioritize afternoon-to-evening fleet readiness",
                "recommendation": (
                    f"Evening rush demand (peaking near {evening_peak_val:.0f} rentals/hr at {_format_hour(int(hrs[evening_peak_idx]))}) "
                    f"exceeds the morning peak ({morning_peak_val:.0f} rentals/hr). "
                    "Ensure rebalancing crews and maintenance teams are scheduled ahead of late afternoon."
                ),
            }
        )
    elif morning_peak_val > 200 and evening_peak_val > 200:
        actions.append(
            {
                "priority": "Medium",
                "window": f"{_format_hour(7)} – {_format_hour(9)} & {_format_hour(17)} – {_format_hour(19)}",
                "title": "Prepare for dual commuter rush peaks",
                "recommendation": (
                    f"Strong bimodal commuter demand is projected (morning ~{morning_peak_val:.0f}/hr, "
                    f"evening ~{evening_peak_val:.0f}/hr). Maintain balanced shift coverage across both rush windows."
                ),
            }
        )

    # 2. Overall day volume guidance
    if pct_diff >= 12.0:
        actions.append(
            {
                "priority": "High",
                "window": "Full Day",
                "title": "Higher-than-normal city-wide volume expected",
                "recommendation": (
                    f"Total expected demand ({predicted_total:,.0f} rentals) is {pct_diff:+.1f}% above a comparable historical day "
                    f"({comp_total:,.0f}). Avoid scheduling major fleet maintenance downtime during daytime hours."
                ),
            }
        )
    elif pct_diff <= -15.0:
        actions.append(
            {
                "priority": "Low",
                "window": "Midday Window",
                "title": "Lower demand provides maintenance window",
                "recommendation": (
                    f"Total expected demand ({predicted_total:,.0f} rentals) is {abs(pct_diff):.1f}% below a comparable historical day. "
                    "This provides a suitable opportunity for routine fleet inspections and battery/repair turnaround."
                ),
            }
        )

    # 3. Midday leisure surge check (typical on weekends/holidays)
    midday_avg = float(np.mean(preds[midday_mask]))
    if midday_avg > max(morning_peak_val, 150) * 0.95:
        actions.append(
            {
                "priority": "Medium",
                "window": f"{_format_hour(11)} – {_format_hour(16)}",
                "title": "Sustained midday recreational demand",
                "recommendation": (
                    f"Midday rentals average ~{midday_avg:.0f}/hr, indicating sustained leisure usage rather than narrow commuter spikes. "
                    "Keep city-wide availability steady throughout early afternoon."
                ),
            }
        )

    # 3b. Peak bike buffer & holiday-specific city-wide operational guidance
    if buffer_info and buffer_info.get("suggested_planning_capacity", 0) > 0:
        buf_pct = float(buffer_info.get("planning_buffer_pct", 10.0))
        peak_hr_lbl = str(buffer_info.get("peak_hour_ampm", "Peak Hour"))
        exp_peak = int(buffer_info.get("expected_peak_rounded", 0))
        add_buf = int(buffer_info.get("additional_buffer", 0))
        tot_avail = int(buffer_info.get("suggested_planning_capacity", 0))
        actions.append(
            {
                "priority": "Medium",
                "window": f"Peak ({peak_hr_lbl})",
                "title": f"Target ~{tot_avail:,} city-wide bike availability (+{buf_pct:.0f}% buffer)",
                "recommendation": (
                    f"Expected peak demand is ~{exp_peak:,} hourly rentals; adding a {buf_pct:.0f}% operational buffer "
                    f"(+{add_buf:,}) suggests planning for ~{tot_avail:,} city-wide rental capacity during the rush window."
                ),
            }
        )

    if holiday_ctx and holiday_ctx.get("is_holiday"):
        hname = str(holiday_ctx.get("holiday_name") or "Public Holiday")
        actions.append(
            {
                "priority": "Caution",
                "window": "Holiday Operations",
                "title": f"Holiday schedule: {hname}",
                "recommendation": (
                    f"{holiday_ctx.get('date_display', 'Selected date')} is {hname}. Expect commuter peaks to weaken "
                    "while leisure demand depends heavily on daytime weather; verify afternoon availability proactively."
                ),
            }
        )
    elif holiday_ctx and holiday_ctx.get("next_day_holiday_name"):
        actions.append(
            {
                "priority": "Normal",
                "window": "Evening Pre-Holiday",
                "title": f"Holiday eve ahead of {holiday_ctx['next_day_holiday_name']}",
                "recommendation": (
                    f"Tomorrow is {holiday_ctx['next_day_holiday_name']}. Anticipate slightly earlier evening departures "
                    "and prepare low-commute staffing for the following day."
                ),
            }
        )

    # 4. Weather-scenario / uncertainty & reliability guidance
    if weather_override is not None and not weather_override.empty:
        ws_max_sc = int(round(float(weather_override["wx_weathersit"].max()))) if "wx_weathersit" in weather_override.columns else 1
        temp_sc = float(weather_override["wx_temp"].mean() * 41.0) if "wx_temp" in weather_override.columns else 16.0
        wind_sc = float(weather_override["wx_windspeed"].max() * 67.0) if "wx_windspeed" in weather_override.columns else 12.0
        if ws_max_sc >= 3 or temp_sc <= 4.0 or wind_sc >= 28.0:
            actions.append(
                {
                    "priority": "Caution",
                    "window": "Weather Contingency",
                    "title": "Adjust field dispatch for adverse weather scenario",
                    "recommendation": (
                        f"Active weather inputs include elevated weather risk (category {ws_max_sc}, ~{temp_sc:.1f}°C, "
                        f"wind up to {wind_sc:.0f} km/h). Defer discretionary rebalancing and confirm live station activity before dispatch."
                    ),
                }
            )

    if uncertainty.get("is_unusual_day", False) or reliability not in {"Normal reliability", "Normal forecast conditions"}:
        actions.append(
            {
                "priority": "Caution",
                "window": "Contingency",
                "title": f"Forecast flagged as '{reliability}'",
                "recommendation": (
                    "Monitor early-morning actual checkouts against the forecast and verify local weather forecasts "
                    "before finalizing day-of staffing, as unusual calendar, weather, or demand conditions are present."
                ),
            }
        )
    else:
        actions.append(
            {
                "priority": "Normal",
                "window": "Pre-Shift Check",
                "title": "Confirm live weather before morning dispatch",
                "recommendation": (
                    "Expected demand follows typical historical patterns. Historical backtests use prior-day weather proxies "
                    "while scenario mode reflects projected weather assumptions—confirm conditions before shift handoff."
                ),
            }
        )

    if not actions:
        actions.append(
            {
                "priority": "Normal",
                "window": "Full Day",
                "title": "Standard operational staffing sufficient",
                "recommendation": (
                    "Tomorrow's predicted demand follows a typical historical profile with normal reliability. "
                    "No unusual preparation adjustments are identified."
                ),
            }
        )

    return {
        "forecast_date": str(df["forecast_date"].iloc[0]),
        "predicted_total": predicted_total,
        "reliability_label": reliability,
        "actions": actions,
        "data_scope_notice": (
            "City-level guidance only: the UCI Bike Sharing dataset contains aggregate hourly rentals without "
            "station IDs, dock capacities, or GPS coordinates, so specific station names or exact bike transfer counts are intentionally omitted."
        ),
    }
