"""Interactive What-If Demand Scenario Lab — strictly leakage-safe model recalculation."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.base import BaseForecaster
from src.models.baseline import SeasonalNaiveBaseline
from src.utils.config import TARGET_COLUMN


SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "normal": {
        "label": "Normal Operating Conditions (Original Forecast)",
        "description": "Original forecast cutoff assumptions with zero hypothetical edits.",
        "holiday_override": None,
        "workingday_override": None,
        "prev_day_scale_pct": 0.0,
    },
    "hypothetical_holiday": {
        "label": "Hypothetical Holiday Conditions",
        "description": "Switches tomorrow's calendar schedule to a public holiday (non-working day).",
        "holiday_override": 1,
        "workingday_override": 0,
        "prev_day_scale_pct": 0.0,
    },
    "reduced_prev_day": {
        "label": "Reduced Previous-Day Demand (-25%)",
        "description": "Scales yesterday's observed hourly demand down by 25% prior to forecast cutoff.",
        "holiday_override": None,
        "workingday_override": None,
        "prev_day_scale_pct": -25.0,
    },
    "increased_prev_day": {
        "label": "Increased Previous-Day Demand (+25%)",
        "description": "Scales yesterday's observed hourly demand up by 25% prior to forecast cutoff.",
        "holiday_override": None,
        "workingday_override": None,
        "prev_day_scale_pct": 25.0,
    },
    "combined": {
        "label": "Combined Hypothetical Scenario (Holiday + -20% Prior Day)",
        "description": "Combines a hypothetical public holiday schedule with 20% lower prior-day demand.",
        "holiday_override": 1,
        "workingday_override": 0,
        "prev_day_scale_pct": -20.0,
    },
}


def run_what_if_scenario(
    model: BaseForecaster,
    full_df: pd.DataFrame,
    target_date: pd.Timestamp,
    scenario_key: str = "normal",
    holiday_override: Optional[int] = None,
    workingday_override: Optional[int] = None,
    prev_day_scale_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Recalculate a 24h forecast using the real trained model under hypothetical input assumptions.

    Always starts from a masked copy <= D-1 23:00 so future actuals or realized weather are never exposed.
    """
    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    day_end = target_day + pd.Timedelta(hours=23)

    preset = SCENARIO_PRESETS.get(scenario_key, SCENARIO_PRESETS["normal"])
    eff_holiday = preset["holiday_override"] if holiday_override is None else holiday_override
    eff_working = preset["workingday_override"] if workingday_override is None else workingday_override
    eff_scale = float(preset["prev_day_scale_pct"] if prev_day_scale_pct is None else prev_day_scale_pct)

    masked_df = mask_future_observations(full_df, forecast_origin)
    baseline_df = model.predict_day(masked_df, target_day).sort_values("hr").reset_index(drop=True)

    scen_input_df = masked_df.copy()
    day_mask = (scen_input_df.index >= target_day) & (scen_input_df.index <= day_end)
    orig_holiday = int(scen_input_df.loc[target_day, "holiday"])
    orig_working = int(scen_input_df.loc[target_day, "workingday"])

    assumptions_changed: List[str] = []

    if eff_holiday is not None and int(eff_holiday) != orig_holiday:
        scen_input_df.loc[day_mask, "holiday"] = int(eff_holiday)
        assumptions_changed.append(
            f"Public holiday status set to {'Holiday' if int(eff_holiday) == 1 else 'Non-Holiday'} "
            f"(originally {'Holiday' if orig_holiday == 1 else 'Non-Holiday'})."
        )

    if eff_working is not None and int(eff_working) != orig_working:
        scen_input_df.loc[day_mask, "workingday"] = int(eff_working)
        assumptions_changed.append(
            f"Working-day schedule set to {'Working Day' if int(eff_working) == 1 else 'Non-Working Day'} "
            f"(originally {'Working Day' if orig_working == 1 else 'Non-Working Day'})."
        )
    elif eff_holiday == 1 and orig_working == 1 and eff_working is None:
        # Public holidays are automatically non-working days
        scen_input_df.loc[day_mask, "workingday"] = 0
        assumptions_changed.append("Working-day schedule automatically switched to Non-Working Day for holiday.")

    if not np.isclose(eff_scale, 0.0):
        d1_start = target_day - pd.Timedelta(days=1)
        d1_mask = (scen_input_df.index >= d1_start) & (scen_input_df.index <= forecast_origin)
        factor = max(0.0, 1.0 + eff_scale / 100.0)
        if "cnt_causal_filled" in scen_input_df.columns:
            scen_input_df.loc[d1_mask, "cnt_causal_filled"] = (
                scen_input_df.loc[d1_mask, "cnt_causal_filled"].astype(float) * factor
            )
        scen_input_df.loc[d1_mask, TARGET_COLUMN] = (
            scen_input_df.loc[d1_mask, TARGET_COLUMN].astype(float) * factor
        )
        assumptions_changed.append(
            f"Yesterday's ({d1_start.strftime('%Y-%m-%d')}) hourly demand scaled by {eff_scale:+.0f}%."
        )

    if not assumptions_changed:
        assumptions_changed.append("No hypothetical changes applied (matches original forecast).")

    scenario_df = model.predict_day(scen_input_df, target_day).sort_values("hr").reset_index(drop=True)

    base_vals = baseline_df["predicted_demand"].to_numpy(dtype=float)
    scen_vals = scenario_df["predicted_demand"].to_numpy(dtype=float)
    abs_diff = scen_vals - base_vals
    pct_diff = np.where(base_vals > 1e-6, (abs_diff / base_vals) * 100.0, 0.0)

    comparison_df = pd.DataFrame(
        {
            "hr": baseline_df["hr"].astype(int),
            "hour_label": baseline_df["hr"].apply(lambda h: f"{int(h):02d}:00"),
            "baseline_forecast": np.round(base_vals, 1),
            "scenario_forecast": np.round(scen_vals, 1),
            "abs_diff": np.round(abs_diff, 1),
            "pct_diff": np.round(pct_diff, 1),
        }
    )

    base_total = float(np.sum(base_vals))
    scen_total = float(np.sum(scen_vals))
    total_abs_diff = scen_total - base_total
    total_pct_diff = (total_abs_diff / base_total * 100.0) if base_total > 1e-6 else 0.0

    # Honest capability disclosures per model & weather restriction
    if isinstance(model, SeasonalNaiveBaseline):
        support_note = (
            "Model Limitation Notice: The Last-Week Baseline (Seasonal Naive) copies exact demand from 7 days earlier "
            "and does not use holiday flags or yesterday's demand level—so changing holiday status or yesterday's demand "
            "leaves its rule-based forecast unchanged."
        )
    else:
        support_note = (
            "Model Recalculation Notice: Scenario values were recomputed directly by the fitted model using only "
            "forecast-time calendar and prior-day inputs. Weather scenarios are intentionally unsupported because "
            "realized weather is excluded to prevent future-data leakage."
        )

    return {
        "forecast_date": target_day.strftime("%Y-%m-%d"),
        "model_key": model.model_key,
        "model_name": model.display_name,
        "scenario_key": scenario_key,
        "scenario_label": preset["label"] if scenario_key in SCENARIO_PRESETS else "Custom Hypothetical Scenario",
        "assumptions_changed": assumptions_changed,
        "baseline_total": base_total,
        "scenario_total": scen_total,
        "total_abs_diff": total_abs_diff,
        "total_pct_diff": total_pct_diff,
        "comparison_df": comparison_df,
        "model_support_notice": support_note,
        "hypothetical_disclaimer": (
            "Hypothetical Scenario Estimate: Outputs show how the model responds to assumed inputs; "
            "original historical records and saved test forecasts are completely unchanged."
        ),
    }
