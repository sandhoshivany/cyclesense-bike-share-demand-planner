"""Centralized configuration for CycleSense AI."""

from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
RAW_HOUR_CSV = DATA_RAW_DIR / "hour.csv"
PROCESSED_HOUR_PARQUET = DATA_PROCESSED_DIR / "hour_processed.parquet"
PROCESSED_HOUR_CSV = DATA_PROCESSED_DIR / "hour_processed.csv"

MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"
RESULTS_DIR = PROJECT_ROOT / "results"
FORECASTS_DIR = RESULTS_DIR / "forecasts"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
DOCS_DIR = PROJECT_ROOT / "docs"

# Official UCI Bike Sharing Dataset URLs
UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"
UCI_DOWNLOAD_URLS = [
    "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip",
]

# Required raw columns in hour.csv
REQUIRED_RAW_COLUMNS = [
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
]

# Forecasting & evaluation protocol
FORECAST_HORIZON_HOURS = 24
TEST_DAYS = 28
VALIDATION_DAYS = 28
RANDOM_STATE = 42

# Weather and post-hoc columns excluded from operational forecast inputs
# to prevent future-data leakage (realized test-day weather is unknown at t-24h).
REALIZED_WEATHER_COLUMNS = ["weathersit", "temp", "atemp", "hum", "windspeed"]
LEAKY_TARGET_BREAKDOWN_COLUMNS = ["casual", "registered"]
TARGET_COLUMN = "cnt"

# Human-readable mappings for non-technical operators
SEASON_MAP = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER_MAP = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Snow / Light Rain",
    4: "Heavy Rain / Snow / Fog",
}
WEEKDAY_MAP = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

# Plain-language feature descriptions (never expose raw feature keys in operator UI)
FEATURE_PLAIN_LABELS = {
    "lag_24": "Demand at the same hour yesterday",
    "lag_48": "Demand at the same hour two days ago",
    "lag_72": "Demand at the same hour three days ago",
    "lag_168": "Demand at the same hour one week ago",
    "lag_336": "Demand at the same hour two weeks ago",
    "lag_672": "Demand at the same hour four weeks ago",
    "rolling_mean_3h": "Late-evening demand over final 3 hours before midnight",
    "rolling_mean_6h": "Late-day demand over final 6 hours before midnight",
    "rolling_mean_24": "Average hourly demand over the prior 24 hours",
    "rolling_std_24": "Hourly demand spread over the prior 24 hours",
    "rolling_mean_168": "Average hourly demand over the prior 7 days",
    "rolling_std_168": "Demand variability over the prior 7 days",
    "rolling_max_24": "Peak hourly demand over the prior 24 hours",
    "rolling_min_24": "Lowest hourly demand over the prior 24 hours",
    "same_hour_7d_mean": "Average demand at this same hour over the past 7 days",
    "same_hour_28d_mean": "Average demand at this same hour over the past 28 days",
    "same_hour_window_mean": "Recent demand at this same hour",
    "trend_24_48": "Recent one-day demand change at this hour",
    "daily_momentum_24_168": "Yesterday demand level compared with 7-day average",
    "is_commute_peak": "Commuter peak-hour window",
    "workingday_morning_rush": "Working-day morning commute rush",
    "workingday_evening_rush": "Working-day evening commute rush",
    "weekend_midday": "Weekend midday leisure window",
    "season_workingday": "Seasonal working-day schedule pattern",
    "season_hr_sin": "Seasonal daily rush-hour timing shift",
    "season_hr_cos": "Seasonal midday-vs-night timing shift",
    "workingday_hr": "Working-day hour-of-day schedule interaction",
    "hr": "Time of day",
    "hr_sin": "Daily time-of-day cycle (morning vs. evening)",
    "hr_cos": "Daily time-of-day cycle (midday vs. night)",
    "weekday": "Day of the week",
    "weekday_sin": "Weekly day-of-week cycle",
    "weekday_cos": "Weekly day-of-week cycle",
    "day_of_month": "Day of the month",
    "mnth": "Month of the year",
    "mnth_sin": "Annual seasonal cycle",
    "mnth_cos": "Annual seasonal cycle",
    "season": "Time of year / season",
    "is_weekend": "Weekend vs. weekday schedule",
    "workingday": "Working-day commuter schedule",
    "holiday": "Public holiday status",
    "yr": "Long-term year-over-year ridership growth",
    "wx_temp": "Forecast temperature",
    "wx_hum": "Forecast humidity",
    "wx_windspeed": "Forecast wind speed",
    "wx_weathersit": "Forecast sky / precipitation category",
}

# Model selection policy thresholds & weights
MAX_ALLOWED_CPU_RUNTIME_SEC = 600.0  # < 10 minutes mandatory limit
SELECTION_WEIGHTS = {
    "accuracy_mae": 0.40,
    "accuracy_rmse": 0.25,
    "speed": 0.15,
    "simplicity_explainability": 0.20,
}
