"""Smart Fleet Preparation Simulator — hypothetical capacity planning from 24h demand forecasts."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_preset_capacities(day_df: pd.DataFrame) -> Dict[str, int]:
    """Compute Conservative, Normal, and High availability presets anchored to peak predicted demand."""
    if day_df.empty:
        return {"Conservative": 150, "Normal": 250, "High": 350}

    peak_demand = float(day_df["predicted_demand"].max())
    # Round cleanly to nearest 10 bikes while keeping sensible positive floors
    conservative = max(50, int(round((0.75 * peak_demand) / 10.0) * 10))
    normal = max(conservative + 20, int(round((0.95 * peak_demand) / 10.0) * 10))
    high = max(normal + 20, int(round((1.15 * peak_demand) / 10.0) * 10))
    return {
        "Conservative": conservative,
        "Normal": normal,
        "High": high,
    }


def _classify_pressure(ratio_pct: float) -> str:
    if ratio_pct >= 95.0:
        return "High Pressure (>= 95%)"
    if ratio_pct >= 75.0:
        return "Moderate Pressure (75%–95%)"
    return "Comfortable (< 75%)"


def simulate_fleet_preparation(
    day_df: pd.DataFrame,
    assumed_capacity: int,
    scenario_name: str = "Custom",
) -> Dict[str, Any]:
    """Simulate hourly capacity utilization and hypothetical shortfalls for a 24h forecast.

    Does not modify the underlying forecast and explicitly frames all shortfalls as hypothetical
    scenario estimates because UCI hour.csv lacks station inventory or real-time dock counts.
    """
    if assumed_capacity <= 0:
        raise ValueError("assumed_capacity must be a positive integer.")

    df = day_df.sort_values("hr").reset_index(drop=True).copy()
    forecast_vals = df["predicted_demand"].to_numpy(dtype=float)
    cap = float(assumed_capacity)

    ratio_pct = (forecast_vals / cap) * 100.0
    util_pct = np.minimum(100.0, ratio_pct)
    unmet = np.maximum(0.0, forecast_vals - cap)
    pressure_labels = [_classify_pressure(float(r)) for r in ratio_pct]

    hourly_df = pd.DataFrame(
        {
            "hr": df["hr"].astype(int),
            "hour_label": df["hr"].apply(lambda h: f"{int(h):02d}:00"),
            "forecast_demand": np.round(forecast_vals, 1),
            "assumed_capacity": int(assumed_capacity),
            "utilization_pct": np.round(util_pct, 1),
            "pressure_ratio_pct": np.round(ratio_pct, 1),
            "capacity_pressure": pressure_labels,
            "hypothetical_unmet_demand": np.round(unmet, 1),
        }
    )

    top_pressure_df = hourly_df.sort_values(
        ["pressure_ratio_pct", "forecast_demand"], ascending=False
    ).head(3)

    top_pressure_hours: List[Dict[str, Any]] = [
        {
            "hour_label": str(row["hour_label"]),
            "forecast_demand": float(row["forecast_demand"]),
            "assumed_capacity": int(row["assumed_capacity"]),
            "pressure_ratio_pct": float(row["pressure_ratio_pct"]),
            "hypothetical_unmet_demand": float(row["hypothetical_unmet_demand"]),
            "capacity_pressure": str(row["capacity_pressure"]),
        }
        for _, row in top_pressure_df.iterrows()
    ]

    daily_forecast_total = float(np.sum(forecast_vals))
    daily_unmet_total = float(np.sum(unmet))
    hours_over_capacity = int(np.sum(forecast_vals > cap))
    hours_high_pressure = int(np.sum(ratio_pct >= 95.0))
    peak_pressure_pct = float(np.max(ratio_pct)) if len(ratio_pct) else 0.0
    peak_utilization_pct = float(np.max(util_pct)) if len(util_pct) else 0.0

    return {
        "scenario_name": scenario_name,
        "forecast_date": str(df["forecast_date"].iloc[0]) if not df.empty else "",
        "model_key": str(df["model_key"].iloc[0]) if not df.empty else "",
        "assumed_capacity": int(assumed_capacity),
        "daily_forecast_total": daily_forecast_total,
        "daily_hypothetical_unmet_total": daily_unmet_total,
        "daily_avg_utilization_pct": float(np.mean(util_pct)) if len(util_pct) else 0.0,
        "peak_utilization_pct": peak_utilization_pct,
        "peak_pressure_ratio_pct": peak_pressure_pct,
        "hours_over_capacity": hours_over_capacity,
        "hours_high_pressure": hours_high_pressure,
        "top_pressure_hours": top_pressure_hours,
        "hourly_df": hourly_df,
        "assumptions_notice": (
            f"Scenario assumes a uniform hourly city-wide fleet availability of {assumed_capacity:,} bikes "
            "per hour with instant hourly cycle turnover. Forecast demand itself is unchanged."
        ),
        "dataset_limitation_notice": (
            "Dataset Limitation: UCI hour.csv records total hourly checkouts only—not station-level stock, "
            "dock capacities, or live fleet size. 'Hypothetical Unmet Demand' is a planning stress estimate "
            "under your assumed capacity, not a measurement of actual unserved riders."
        ),
    }
