"""Live Open-Meteo forecast retrieval (Washington, D.C.) & weather scenario builder."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# Verified UCI Bike Sharing Dataset (ID 275) system metadata: Capital Bikeshare, Washington, D.C.
DATASET_LOCATION_NAME = "Washington, D.C. (Capital Bikeshare System)"
DC_LATITUDE = 38.9072
DC_LONGITUDE = -77.0369
DC_TIMEZONE = "America/New_York"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CATEGORY_LABELS: Dict[int, str] = {
    1: "Clear / Partly Cloudy",
    2: "Cloudy / Mist",
    3: "Light Rain / Light Snow",
    4: "Heavy Rain / Storm / Snow",
}

WEATHER_SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "normal": {
        "label": "Normal weather (Seasonal baseline)",
        "description": "Typical clear-to-partly-cloudy conditions around 16°C with gentle breeze.",
        "temp_c": 16.0,
        "humidity_pct": 58.0,
        "wind_kmh": 14.0,
        "weathersit": 1,
    },
    "rainy": {
        "label": "Rainy conditions",
        "description": "Steady light rain, damp pavement, higher humidity (84%), and 11°C.",
        "temp_c": 11.0,
        "humidity_pct": 84.0,
        "wind_kmh": 20.0,
        "weathersit": 3,
    },
    "hot": {
        "label": "Hot weather",
        "description": "Warm summer-like conditions averaging 31°C with sunny skies.",
        "temp_c": 31.0,
        "humidity_pct": 52.0,
        "wind_kmh": 10.0,
        "weathersit": 1,
    },
    "cold": {
        "label": "Cold weather",
        "description": "Chilly winter riding air averaging 3°C with light overcast skies.",
        "temp_c": 3.0,
        "humidity_pct": 64.0,
        "wind_kmh": 18.0,
        "weathersit": 2,
    },
    "windy": {
        "label": "Windy conditions",
        "description": "Brisk 34 km/h sustained winds with cloudy skies and 13°C.",
        "temp_c": 13.0,
        "humidity_pct": 62.0,
        "wind_kmh": 34.0,
        "weathersit": 2,
    },
}


def map_wmo_code_to_uci_weathersit(wmo_code: int) -> int:
    """Map WMO meteorological interpretation code into UCI weathersit (1..4)."""
    code = int(wmo_code)
    if code in (0, 1, 2, 3):
        return 1
    if code in (45, 48):
        return 2
    if code in (51, 53, 55, 56, 57, 61, 63, 71, 73, 77, 80, 81, 85):
        return 3
    if code in (65, 66, 67, 75, 82, 86, 95, 96, 99):
        return 4
    return 2


def normalize_weather_values(
    temp_c: float,
    humidity_pct: float,
    wind_kmh: float,
    weathersit: int,
) -> Dict[str, float]:
    """Convert real physical weather units into UCI dataset [0, 1] / {1..4} model scale."""
    return {
        "wx_temp": float(np.clip(float(temp_c) / 41.0, 0.0, 1.0)),
        "wx_hum": float(np.clip(float(humidity_pct) / 100.0, 0.0, 1.0)),
        "wx_windspeed": float(np.clip(float(wind_kmh) / 67.0, 0.0, 1.0)),
        "wx_weathersit": float(int(np.clip(int(round(weathersit)), 1, 4))),
    }


def fetch_live_weather_forecast(
    forecast_days: int = 2,
    timeout: int = 8,
) -> Dict[str, Any]:
    """Fetch upcoming hourly forecast from Open-Meteo for Washington, D.C. with graceful fallback."""
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    params = {
        "latitude": DC_LATITUDE,
        "longitude": DC_LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
        "forecast_days": int(forecast_days),
        "timezone": DC_TIMEZONE,
    }
    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            raise ValueError("Open-Meteo returned empty hourly weather arrays.")

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(times),
                "temp_c": pd.to_numeric(pd.Series(hourly.get("temperature_2m")), errors="coerce"),
                "humidity_pct": pd.to_numeric(pd.Series(hourly.get("relative_humidity_2m")), errors="coerce"),
                "wind_kmh": pd.to_numeric(pd.Series(hourly.get("wind_speed_10m")), errors="coerce"),
                "wmo_code": pd.to_numeric(pd.Series(hourly.get("weather_code")), errors="coerce").fillna(1).astype(int),
            }
        ).dropna(subset=["timestamp", "temp_c", "humidity_pct", "wind_kmh"])

        df["forecast_date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
        df["hr"] = df["timestamp"].dt.hour.astype(int)
        df["weathersit"] = df["wmo_code"].map(map_wmo_code_to_uci_weathersit).astype(int)
        df["weather_label"] = df["weathersit"].map(WEATHER_CATEGORY_LABELS)

        norm_rows = [
            normalize_weather_values(t, h, w, ws)
            for t, h, w, ws in zip(df["temp_c"], df["humidity_pct"], df["wind_kmh"], df["weathersit"])
        ]
        norm_df = pd.DataFrame(norm_rows, index=df.index)
        df = pd.concat([df, norm_df], axis=1)

        return {
            "available": True,
            "source": f"Open-Meteo Live Weather API ({DATASET_LOCATION_NAME})",
            "fetched_at": fetched_at,
            "location": DATASET_LOCATION_NAME,
            "coordinates": f"{DC_LATITUDE:.4f}°N, {abs(DC_LONGITUDE):.4f}°W",
            "hourly_df": df,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "source": f"Open-Meteo Live Weather API ({DATASET_LOCATION_NAME})",
            "fetched_at": fetched_at,
            "location": DATASET_LOCATION_NAME,
            "coordinates": f"{DC_LATITUDE:.4f}°N, {abs(DC_LONGITUDE):.4f}°W",
            "hourly_df": pd.DataFrame(),
            "error": str(exc),
        }


def get_live_weather_for_target_date(
    live_payload: Dict[str, Any],
    target_date: str,
) -> Dict[str, Any]:
    """Match live API forecast rows against target_date and report horizon status honestly."""
    if not live_payload.get("available"):
        return {
            "matched": False,
            "horizon_status": "api_unavailable",
            "message": (
                "Live weather forecast is currently unreachable ("
                f"{live_payload.get('error', 'connection error')}). Manual weather scenarios remain active below."
            ),
            "day_weather_df": pd.DataFrame(),
        }

    hdf = live_payload["hourly_df"]
    day_rows = hdf[hdf["forecast_date"] == str(target_date)].sort_values("hr").copy()
    if len(day_rows) == 24:
        return {
            "matched": True,
            "horizon_status": "live_matched",
            "message": f"Matched 24-hour Open-Meteo live forecast for {target_date}.",
            "day_weather_df": day_rows.reset_index(drop=True),
        }

    available_dates = sorted(hdf["forecast_date"].unique().tolist())
    return {
        "matched": False,
        "horizon_status": "historical_or_out_of_range",
        "message": (
            f"Live Open-Meteo forecast covers {', '.join(available_dates)}, whereas {target_date} "
            "is outside the live horizon. Use the interactive weather controls below to test conditions for this date."
        ),
        "day_weather_df": pd.DataFrame(),
    }


def select_current_dc_weather_row(live_payload: Dict[str, Any]) -> Optional[pd.Series]:
    """Return the hourly forecast row matching current Washington, D.C. local hour."""
    if not live_payload.get("available"):
        return None
    hdf = live_payload.get("hourly_df")
    if hdf is None or hdf.empty:
        return None
    try:
        dc_now = datetime.now(ZoneInfo(DC_TIMEZONE)).replace(tzinfo=None)
    except Exception:
        dc_now = datetime.now(timezone.utc).replace(tzinfo=None)
    ts = pd.to_datetime(hdf["timestamp"])
    diffs = (ts - pd.Timestamp(dc_now)).abs()
    nearest_idx = diffs.idxmin()
    return hdf.loc[nearest_idx]


def build_scenario_weather_frame(
    target_date: pd.Timestamp,
    temp_c: float,
    humidity_pct: float,
    wind_kmh: float,
    weathersit: int,
    preserve_diurnal_shape: bool = True,
) -> pd.DataFrame:
    """Create a 24-hour weather override DataFrame aligned to target_date hours (00:00..23:00)."""
    target_day = pd.Timestamp(target_date).normalize()
    hrs = np.arange(24, dtype=int)
    timestamps = pd.date_range(start=target_day, periods=24, freq="h")

    if preserve_diurnal_shape:
        # Smooth daily temperature & humidity wave around user-selected daily average
        diurnal_wave = -np.cos(2.0 * np.pi * (hrs - 4) / 24.0)
        hr_temps = np.clip(float(temp_c) + 3.0 * diurnal_wave, -15.0, 41.0)
        hr_hums = np.clip(float(humidity_pct) - 6.0 * diurnal_wave, 10.0, 100.0)
    else:
        hr_temps = np.full(24, float(temp_c))
        hr_hums = np.full(24, float(humidity_pct))

    hr_winds = np.full(24, float(wind_kmh))
    hr_ws = np.full(24, int(np.clip(int(weathersit), 1, 4)))

    norm_rows = [
        normalize_weather_values(t, h, w, ws)
        for t, h, w, ws in zip(hr_temps, hr_hums, hr_winds, hr_ws)
    ]
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "hr": hrs,
            "temp_c": np.round(hr_temps, 1),
            "humidity_pct": np.round(hr_hums, 1),
            "wind_kmh": np.round(hr_winds, 1),
            "weathersit": hr_ws,
            "weather_label": [WEATHER_CATEGORY_LABELS.get(int(w), "Clear") for w in hr_ws],
        }
    )
    norm_df = pd.DataFrame(norm_rows)
    return pd.concat([df, norm_df], axis=1)


def resolve_active_scenario_override(
    mode: str,
    temp_c: float,
    humidity_pct: float,
    wind_kmh: float,
    weathersit: int,
    sync_defaults: tuple,
    selected_date: str,
    live_weather: Dict[str, Any],
) -> Dict[str, Any]:
    """Shared deterministic resolver for Weather Scenario overrides across Overview and Planner."""
    live_hourly_ready = (
        mode == "live_dc"
        and bool(live_weather.get("available"))
        and live_weather.get("hourly_df") is not None
        and not live_weather["hourly_df"].empty
    )
    sliders_modified = (
        abs(float(temp_c) - float(sync_defaults[0])) > 0.25
        or abs(float(humidity_pct) - float(sync_defaults[1])) > 1.5
        or abs(float(wind_kmh) - float(sync_defaults[2])) > 1.5
        or int(weathersit) != int(sync_defaults[3])
    )
    if live_hourly_ready and not sliders_modified:
        wx_override = (
            live_weather["hourly_df"]
            .head(24)[["hr", "temp_c", "humidity_pct", "wind_kmh", "weathersit", "wx_temp", "wx_hum", "wx_windspeed", "wx_weathersit"]]
            .sort_values("hr")
            .reset_index(drop=True)
        )
        return {
            "is_active": True,
            "wx_override": wx_override,
            "scenario_label": "Simulated Open-Meteo Profile (Hypothetical)",
            "sliders_modified": sliders_modified,
            "live_hourly_ready": live_hourly_ready,
        }
    if mode != "baseline" or sliders_modified:
        wx_override = build_scenario_weather_frame(
            target_date=selected_date,
            temp_c=float(temp_c),
            humidity_pct=float(humidity_pct),
            wind_kmh=float(wind_kmh),
            weathersit=int(weathersit),
            preserve_diurnal_shape=True,
        )
        return {
            "is_active": True,
            "wx_override": wx_override,
            "scenario_label": f"Hypothetical: {WEATHER_CATEGORY_LABELS.get(int(weathersit), 'Custom')} ({float(temp_c):.1f}°C)",
            "sliders_modified": sliders_modified,
            "live_hourly_ready": live_hourly_ready,
        }
    return {
        "is_active": False,
        "wx_override": None,
        "scenario_label": "Historical Baseline (UCI Dataset)",
        "sliders_modified": sliders_modified,
        "live_hourly_ready": live_hourly_ready,
    }
