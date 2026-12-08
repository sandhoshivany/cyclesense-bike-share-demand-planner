"""Pre-test empirical weather sensitivity explorer (strictly separate from official forecasts)."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.utils.config import REALIZED_WEATHER_COLUMNS, TARGET_COLUMN

MIN_SCENARIO_HOURS = 30

WEATHER_SCENARIOS: Dict[str, Dict[str, str]] = {
    "clear": {
        "label": "Clear or partly cloudy weather",
        "meaning": "Dry conditions with good visibility and normal mild riding weather.",
    },
    "cloudy": {
        "label": "Cloudy or misty conditions",
        "meaning": "Overcast skies or light mist without steady rain or snow.",
    },
    "light_rain": {
        "label": "Light rain or light snow",
        "meaning": "Wet pavement or light precipitation that tends to discourage casual and commuter trips.",
    },
    "heavy_rain": {
        "label": "Heavy rain, thunderstorm, or snow",
        "meaning": "Severe precipitation where riding safety and comfort drop sharply.",
    },
    "cold": {
        "label": "Cold conditions (below 10°C)",
        "meaning": "Chilly air temperatures under 10°C regardless of sky cover.",
    },
    "unfavourable": {
        "label": "Unfavourable riding weather (rain, snow, or below 8°C)",
        "meaning": "Combined adverse weather conditions across precipitation or cold snaps.",
    },
}


def _scenario_mask(pre_obs: pd.DataFrame, scenario_key: str) -> pd.Series:
    """Return boolean filter over pre-test historical hours for the requested weather scenario."""
    ws = pre_obs["weathersit"].fillna(1)
    temp_c = pre_obs["temp"].astype(float) * 41.0
    if scenario_key == "clear":
        return ws == 1
    if scenario_key == "cloudy":
        return ws == 2
    if scenario_key == "light_rain":
        return ws == 3
    if scenario_key == "heavy_rain":
        return ws == 4
    if scenario_key == "cold":
        return temp_c < 10.0
    if scenario_key == "unfavourable":
        return (ws >= 3) | (temp_c < 8.0)
    return ws == 1


def evaluate_weather_what_if(
    active_model: BaseForecaster,
    full_df: pd.DataFrame,
    day_df: pd.DataFrame,
    split_info: Any,
    target_date: pd.Timestamp,
    scenario_key: str = "light_rain",
) -> Dict[str, Any]:
    """Estimate empirical pre-test weather sensitivity without ever modifying official forecasts.

    All five CycleSense models exclude future realized weather at forecast time (`D-1 23:00`).
    This helper strictly separates the unchanged Official Model Forecast from a pre-test-only
    historical conditional comparison (`<= val_end`). When historical support is sparse
    (`n < MIN_SCENARIO_HOURS`, such as Heavy Rain n=3), no numerical multiplier is fabricated.
    """
    target_day = pd.Timestamp(target_date).normalize()
    sorted_day = day_df.sort_values("hr").reset_index(drop=True)
    official_hourly = sorted_day["predicted_demand"].to_numpy(dtype=float)
    official_total = float(np.sum(official_hourly))

    actual_col = sorted_day["actual_demand"] if "actual_demand" in sorted_day.columns else pd.Series(np.nan, index=sorted_day.index)
    has_actuals = bool(actual_col.notna().any())
    actual_total = float(actual_col.dropna().sum()) if has_actuals else None

    feat_names = list(getattr(active_model, "feature_names", getattr(active_model, "exog_cols", [])))
    model_uses_weather = any(c in REALIZED_WEATHER_COLUMNS for c in feat_names)

    # Strictly pre-test slice (zero December test observations accessed)
    val_end = pd.Timestamp(split_info.val_end)
    pre_obs = full_df.loc[full_df.index <= val_end].dropna(subset=[TARGET_COLUMN]).copy()
    is_working = int(full_df.loc[target_day, "workingday"]) if target_day in full_df.index else 1

    scen_info = WEATHER_SCENARIOS.get(scenario_key, WEATHER_SCENARIOS["clear"])
    scen_mask = _scenario_mask(pre_obs, scenario_key)
    ref_mask = (pre_obs["weathersit"] == 1) & (pre_obs["temp"].astype(float) * 41.0 >= 10.0)

    scen_df = pre_obs.loc[scen_mask]
    ref_df = pre_obs.loc[ref_mask]
    sample_hours = int(len(scen_df))
    same_sched_hours = int((scen_df["workingday"] == is_working).sum())

    if sample_hours < MIN_SCENARIO_HOURS or ref_df.empty:
        return {
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "scenario_key": scenario_key,
            "scenario_label": scen_info["label"],
            "scenario_meaning": scen_info["meaning"],
            "model_uses_weather": model_uses_weather,
            "official_forecast_changed": False,
            "official_daily_total": official_total,
            "actual_daily_total": actual_total,
            "has_actuals": has_actuals,
            "estimate_available": False,
            "unavailable_message": "Reliable numerical weather impact is not available for this model.",
            "estimated_daily_total": None,
            "estimated_impact_rentals": None,
            "estimated_impact_pct": None,
            "expected_direction": "Likely sharp decrease based on qualitative severe-weather patterns",
            "reliability_note": (
                f"Insufficient historical evidence in pre-test data ({sample_hours} recorded hours vs. "
                f"{MIN_SCENARIO_HOURS}-hour minimum required). Official forecast remains unchanged."
            ),
            "sample_hours": sample_hours,
            "limitations": [
                "The active forecasting model was trained without future weather features to prevent data leakage.",
                "Weather impact cannot be reliably estimated when historical occurrences are very rare.",
                "Official forecast totals and evaluation metrics never incorporate hypothetical weather adjustments.",
            ],
            "hourly_df": pd.DataFrame(
                {
                    "hr": sorted_day["hr"].astype(int),
                    "hour_label": sorted_day["hr"].apply(lambda h: f"{int(h):02d}:00"),
                    "official_forecast": np.round(official_hourly, 1),
                    "weather_estimate": np.nan,
                    "actual_demand": np.round(actual_col.to_numpy(dtype=float), 1),
                }
            ),
        }

    # Pre-test stratified (workingday, hr) ratio vs. clear mild pre-test benchmark
    scen_same = scen_df[scen_df["workingday"] == is_working]
    ref_same = ref_df[ref_df["workingday"] == is_working]
    use_same = len(scen_same) >= MIN_SCENARIO_HOURS and not ref_same.empty

    src_scen = scen_same if use_same else scen_df
    src_ref = ref_same if use_same else ref_df

    scen_hr_mean = src_scen.groupby("hr")[TARGET_COLUMN].mean()
    ref_hr_mean = src_ref.groupby("hr")[TARGET_COLUMN].mean()
    global_ratio = float(src_scen[TARGET_COLUMN].mean() / max(1.0, float(src_ref[TARGET_COLUMN].mean())))

    # Overall mean weather baseline in pre-test data (what calendar/lag forecast implicitly assumes on average)
    all_same = pre_obs[pre_obs["workingday"] == is_working] if use_same else pre_obs
    all_hr_mean = all_same.groupby("hr")[TARGET_COLUMN].mean()

    est_hourly: List[float] = []
    for hr_val, off_val in zip(sorted_day["hr"].astype(int), official_hourly):
        baseline_hr = float(all_hr_mean.get(hr_val, all_same[TARGET_COLUMN].mean()))
        if hr_val in scen_hr_mean.index and baseline_hr > 5.0:
            ratio = float(scen_hr_mean.loc[hr_val] / baseline_hr)
        else:
            ratio = global_ratio
        ratio = float(np.clip(ratio, 0.20, 1.35))
        est_hourly.append(max(0.0, float(off_val) * ratio))

    est_arr = np.asarray(est_hourly, dtype=float)
    est_total = float(np.sum(est_arr))
    impact_rentals = est_total - official_total
    impact_pct = (impact_rentals / official_total * 100.0) if official_total > 1e-6 else 0.0

    if abs(impact_pct) < 2.5:
        direction = "Minimal difference from typical pre-test weather patterns"
    elif impact_pct > 0:
        direction = f"Expected increase ({impact_pct:+.1f}%) under favourable pre-test conditions"
    else:
        direction = f"Expected decrease ({impact_pct:+.1f}%) based on pre-test historical hours"

    reliability_tier = (
        "Moderate (Empirical historical guide — pre-test schedule-matched)"
        if use_same and same_sched_hours >= 150
        else "Low–Moderate (Broad historical average — treat as directional guide only)"
    )

    return {
        "forecast_date": target_day.strftime("%Y-%m-%d"),
        "scenario_key": scenario_key,
        "scenario_label": scen_info["label"],
        "scenario_meaning": scen_info["meaning"],
        "model_uses_weather": model_uses_weather,
        "official_forecast_changed": False,
        "official_daily_total": official_total,
        "actual_daily_total": actual_total,
        "has_actuals": has_actuals,
        "estimate_available": True,
        "unavailable_message": "",
        "estimated_daily_total": est_total,
        "estimated_impact_rentals": impact_rentals,
        "estimated_impact_pct": impact_pct,
        "expected_direction": direction,
        "reliability_note": reliability_tier,
        "sample_hours": same_sched_hours if use_same else sample_hours,
        "limitations": [
            "The official model forecast does not change because all five models exclude next-day weather inputs to prevent leakage.",
            f"Comparison uses {same_sched_hours if use_same else sample_hours:,} historical pre-test hours (<= {val_end.strftime('%Y-%m-%d')}) on comparable days; actual outcomes vary with storm timing, wind, and temperature.",
            "This what-if estimate is a separate historical sensitivity guide and is never combined with official test metrics.",
        ],
        "hourly_df": pd.DataFrame(
            {
                "hr": sorted_day["hr"].astype(int),
                "hour_label": sorted_day["hr"].apply(lambda h: f"{int(h):02d}:00"),
                "official_forecast": np.round(official_hourly, 1),
                "weather_estimate": np.round(est_arr, 1),
                "actual_demand": np.round(actual_col.to_numpy(dtype=float), 1),
            }
        ),
    }
