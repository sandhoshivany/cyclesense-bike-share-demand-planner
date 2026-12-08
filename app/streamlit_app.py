"""CycleSense AI — 3-Section Executive Bike-Share Demand & Weather Intelligence Dashboard."""

import importlib
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st

import src.data.weather_api as _weather_api_mod

if not hasattr(_weather_api_mod, "resolve_active_scenario_override"):
    importlib.reload(_weather_api_mod)

from app.components.dashboard import render_overview_page
from app.components.forecast_planner import render_forecast_planner_page
from app.components.model_comparison import render_model_performance_page
from app.components.sidebar import MODEL_LABELS, render_sidebar
from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.data.weather_api import fetch_live_weather_forecast
from src.explainability.explanation_generator import generate_explanation
from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.model_registry import load_saved_model
from src.monitoring.performance_monitor import compute_pretest_prediction_intervals
from src.utils.config import EXPERIMENTS_DIR, FORECASTS_DIR, METRICS_DIR, PROCESSED_HOUR_PARQUET

st.set_page_config(
    page_title="CycleSense AI | Bike-Share Demand Planner",
    page_icon="https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/svg/1f6b2.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    font_links = (
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Libre+Caslon+Display&family=Libre+Caslon+Text:ital,wght@0,400;0,700;1,400&family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">'
    )
    st.markdown(font_links, unsafe_allow_html=True)
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_core_artifacts():
    if PROCESSED_HOUR_PARQUET.exists():
        full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    else:
        full_df = load_and_prepare_data(save_processed=True)

    train_df, _, test_df, split_info = split_chronological(full_df)
    test_forecasts_df = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    comparison_df = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    val_leaderboard_df = pd.read_csv(METRICS_DIR / "validation_leaderboard.csv")
    interval_cov_df = pd.read_csv(METRICS_DIR / "interval_coverage.csv")
    tuning_df = pd.read_csv(EXPERIMENTS_DIR / "tuning_results.csv")

    with open(METRICS_DIR / "model_selection.json", "r", encoding="utf-8") as f:
        selection_info = json.load(f)
    with open(METRICS_DIR / "explanation_validation.json", "r", encoding="utf-8") as f:
        explanation_validations = json.load(f)

    available_dates = sorted(test_forecasts_df["forecast_date"].unique().tolist())
    return (
        full_df,
        train_df,
        test_df,
        split_info,
        test_forecasts_df,
        comparison_df,
        val_leaderboard_df,
        interval_cov_df,
        tuning_df,
        selection_info,
        explanation_validations,
        available_dates,
    )


@st.cache_resource(show_spinner=False)
def _load_model_cached(model_key: str):
    return load_saved_model(model_key)


@st.cache_data(ttl=1800, show_spinner=False)
def _load_live_dc_weather():
    return fetch_live_weather_forecast(forecast_days=2, timeout=6)


def main() -> None:
    _inject_custom_css()
    (
        full_df,
        train_df,
        _,
        split_info,
        test_forecasts_df,
        comparison_df,
        val_leaderboard_df,
        interval_cov_df,
        tuning_df,
        selection_info,
        explanation_validations,
        available_dates,
    ) = _load_core_artifacts()

    winner_key = selection_info.get("selected_model_key", "hist_gradient_boosting")
    nav_state = render_sidebar(available_dates=available_dates, default_model=winner_key)
    section = str(nav_state["section"])
    model_key = str(nav_state["selected_model"])
    selected_date = str(nav_state["selected_date"])

    active_model = _load_model_cached(model_key)
    live_weather = _load_live_dc_weather()

    day_fc_df = test_forecasts_df[
        (test_forecasts_df["model_key"] == model_key)
        & (test_forecasts_df["forecast_date"] == selected_date)
    ].sort_values("hr").copy()

    if day_fc_df.empty:
        target_ts = pd.Timestamp(selected_date).normalize()
        masked_df = mask_future_observations(full_df, target_ts - pd.Timedelta(hours=1))
        day_fc_df = active_model.predict_day(masked_df, target_ts)

    pi_info = compute_pretest_prediction_intervals(day_fc_df, full_df, active_model, split_info)

    # Cross-model daily arrays for inter-model disagreement reliability signal
    date_all_models = test_forecasts_df[test_forecasts_df["forecast_date"] == selected_date]
    daily_predictions_by_model = {
        str(mk): grp.sort_values("hr")["predicted_demand"].to_numpy(dtype=float)
        for mk, grp in date_all_models.groupby("model_key")
    }

    m_match = comparison_df[comparison_df["model_key"] == model_key]
    active_model_metrics = m_match.iloc[0].to_dict() if not m_match.empty else None

    if "Overview" in section:
        target_ts = pd.Timestamp(selected_date).normalize()
        explanation = generate_explanation(
            active_model,
            full_df,
            target_ts,
            train_df,
            daily_predictions_by_model=daily_predictions_by_model,
        )
        render_overview_page(
            selected_date=selected_date,
            active_model_name=MODEL_LABELS.get(model_key, active_model.display_name),
            day_df=day_fc_df,
            daily_pi=pi_info,
            selection_info=selection_info,
            live_weather=live_weather,
            explanation=explanation,
            full_df=full_df,
            active_model_metrics=active_model_metrics,
            active_model=active_model,
        )
    elif "Forecast Planner" in section:
        render_forecast_planner_page(
            selected_date=selected_date,
            active_model=active_model,
            full_df=full_df,
            train_df=train_df,
            official_day_df=day_fc_df,
            pi_info=pi_info,
            live_weather=live_weather,
            active_model_metrics=active_model_metrics,
            daily_predictions_by_model=daily_predictions_by_model,
        )
    else:
        render_model_performance_page(
            val_leaderboard_df=val_leaderboard_df,
            comparison_df=comparison_df,
            selection_info=selection_info,
            test_forecasts_df=test_forecasts_df,
            tuning_df=tuning_df,
            interval_cov_df=interval_cov_df,
            explanation_validations=explanation_validations,
            full_df=full_df,
            split_info=split_info,
            selected_date=selected_date,
            active_model_name=MODEL_LABELS.get(model_key, active_model.display_name),
            day_fc_df=day_fc_df,
        )


if __name__ == "__main__":
    main()
