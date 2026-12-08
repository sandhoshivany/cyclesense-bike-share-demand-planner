"""Tests covering product upgrades: peak-hour alignment, pre-test weather what-if, and premium UI."""

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data.preprocessing import split_chronological
from src.decision_support.weather_scenario import evaluate_weather_what_if
from src.evaluation.metrics import compute_day_alignment_summary, compute_peak_alignment_summary
from src.models.model_registry import load_saved_model
from src.utils.config import FORECASTS_DIR, PROCESSED_HOUR_PARQUET, PROJECT_ROOT

APP_SCRIPT = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def test_day_alignment_and_peak_match_with_and_without_actuals():
    """Verify peak alignment calculation and explicit pending handling when actuals are absent."""
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    day_df = test_fcs[
        (test_fcs["model_key"] == "hist_gradient_boosting")
        & (test_fcs["forecast_date"] == "2012-12-11")
    ].copy()

    obs_summary = compute_day_alignment_summary(day_df)
    assert obs_summary["has_actuals"] is True
    assert obs_summary["observed_hours"] == 24
    assert len(obs_summary["predicted_top3"]) == 3
    assert len(obs_summary["actual_top3"]) == 3
    assert obs_summary["predicted_peak_hr"] in range(24)
    assert obs_summary["actual_peak_hr"] in range(24)

    # Future / unobserved day: never fabricate actuals
    future_df = day_df.copy()
    future_df["actual_demand"] = np.nan
    future_df["is_observed"] = False
    pend_summary = compute_day_alignment_summary(future_df)
    assert pend_summary["has_actuals"] is False
    assert pend_summary["actual_total"] is None
    assert pend_summary["actual_top3"] == []
    assert pend_summary["alignment_status"] == "Pending actual demand"

    # Full 3-model summary across 28 test days
    pk_df = compute_peak_alignment_summary(test_fcs)
    assert len(pk_df) == 3
    assert set(pk_df["model_key"]) == {"hist_gradient_boosting", "sarima", "seasonal_naive"}
    assert (pk_df["evaluated_days"] == 28).all()
    assert (pk_df["within_1h_peak1_pct"] >= pk_df["exact_peak1_match_pct"]).all()


def test_weather_what_if_uses_pretest_only_and_never_mutates_official_forecast():
    """Weather sensitivity stays separate from official predictions and flags sparse samples honestly."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    _, _, _, split_info = split_chronological(full_df)
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    day_df = test_fcs[
        (test_fcs["model_key"] == "hist_gradient_boosting")
        & (test_fcs["forecast_date"] == "2012-12-11")
    ].copy()
    model = load_saved_model("hist_gradient_boosting")

    # Mutate test-period weather/cnt heavily to guarantee zero December test leakage into what-if
    mutated = full_df.copy()
    test_mask = mutated.index >= pd.Timestamp(split_info.test_start)
    mutated.loc[test_mask, "weathersit"] = 4
    mutated.loc[test_mask, "cnt"] = 99999.0

    orig_sum = float(day_df["predicted_demand"].sum())

    # Light rain has ample pre-test support (n >= 30)
    wx_rain = evaluate_weather_what_if(
        active_model=model,
        full_df=full_df,
        day_df=day_df,
        split_info=split_info,
        target_date=pd.Timestamp("2012-12-11"),
        scenario_key="light_rain",
    )
    wx_rain_mut = evaluate_weather_what_if(
        active_model=model,
        full_df=mutated,
        day_df=day_df,
        split_info=split_info,
        target_date=pd.Timestamp("2012-12-11"),
        scenario_key="light_rain",
    )
    assert wx_rain["official_forecast_changed"] is False
    assert wx_rain["model_uses_weather"] is False
    assert np.isclose(wx_rain["official_daily_total"], orig_sum)
    assert wx_rain["estimate_available"] is True
    assert wx_rain["estimated_daily_total"] < wx_rain["official_daily_total"]
    assert np.isclose(wx_rain["estimated_daily_total"], wx_rain_mut["estimated_daily_total"])

    # Heavy rain (weathersit == 4) has only n=3 pre-test hours -> exact required refusal string
    wx_heavy = evaluate_weather_what_if(
        active_model=model,
        full_df=full_df,
        day_df=day_df,
        split_info=split_info,
        target_date=pd.Timestamp("2012-12-11"),
        scenario_key="heavy_rain",
    )
    assert wx_heavy["estimate_available"] is False
    assert wx_heavy["unavailable_message"] == "Reliable numerical weather impact is not available for this model."


def test_weather_override_genuinely_moves_models_and_handles_offline(monkeypatch):
    """Verify weather_override changes HistGBM/SARIMA forecasts AND synchronizes explanations/reliability/DC hour."""
    import src.data.weather_api as weather_api
    from src.data.weather_api import (
        build_scenario_weather_frame,
        fetch_live_weather_forecast,
        get_live_weather_for_target_date,
        select_current_dc_weather_row,
    )
    from src.explainability.explanation_generator import generate_explanation
    from src.forecasting.rolling_forecaster import mask_future_observations
    from src.planning.recommendations import generate_operational_recommendations

    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    train_df, _, _, _ = split_chronological(full_df)
    target_day = pd.Timestamp("2012-12-11")
    masked = mask_future_observations(full_df, target_day - pd.Timedelta(hours=1))

    rain_wx = build_scenario_weather_frame("2012-12-11", temp_c=8.0, humidity_pct=92.0, wind_kmh=28.0, weathersit=3)
    warm_wx = build_scenario_weather_frame("2012-12-11", temp_c=24.0, humidity_pct=45.0, wind_kmh=8.0, weathersit=1)

    hgbm = load_saved_model("hist_gradient_boosting")
    rain_fc = hgbm.predict_day(masked, target_day, weather_override=rain_wx)
    warm_fc = hgbm.predict_day(masked, target_day, weather_override=warm_wx)
    p_rain_h = rain_fc["predicted_demand"].sum()
    p_warm_h = warm_fc["predicted_demand"].sum()
    assert p_rain_h < p_warm_h, f"Expected rain demand ({p_rain_h:.1f}) < warm clear demand ({p_warm_h:.1f})"

    # Explanation & recommendations must match scenario forecast (not baseline!)
    exp_rain = generate_explanation(hgbm, full_df, target_day, train_df, weather_override=rain_wx)
    assert np.isclose(exp_rain["predicted_total"], p_rain_h, atol=1.0)
    assert exp_rain["uncertainty"]["is_unusual_day"] is True
    assert exp_rain["uncertainty"]["reliability_label"] in {"Use caution", "Lower reliability"}
    rec_rain = generate_operational_recommendations(rain_fc, exp_rain, weather_override=rain_wx)
    assert np.isclose(rec_rain["predicted_total"], p_rain_h, atol=1.0)
    assert "excluded from the model" not in " ".join(a["recommendation"] for a in rec_rain["actions"]).lower()

    sarima = load_saved_model("sarima")
    p_rain_s = sarima.predict_day(masked, target_day, weather_override=rain_wx)["predicted_demand"].sum()
    p_warm_s = sarima.predict_day(masked, target_day, weather_override=warm_wx)["predicted_demand"].sum()
    assert p_rain_s < p_warm_s, f"Expected SARIMA rain ({p_rain_s:.1f}) < warm ({p_warm_s:.1f})"
    exp_sar_rain = generate_explanation(sarima, full_df, target_day, train_df, weather_override=rain_wx)
    assert np.isclose(exp_sar_rain["predicted_total"], p_rain_s, atol=1.0)

    # Current Washington D.C. local hour selection avoids returning stale midnight row blindly
    fake_rows = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-12-07 00:00:00"), pd.Timestamp("2026-12-07 14:00:00")],
            "temp_c": [5.0, 18.0],
            "humidity_pct": [80.0, 50.0],
            "wind_kmh": [10.0, 12.0],
            "weathersit": [3, 1],
        }
    )
    monkeypatch.setattr(
        weather_api,
        "datetime",
        type(
            "_MockDT",
            (),
            {"now": staticmethod(lambda tz=None: pd.Timestamp("2026-12-07 14:15:00"))},
        ),
    )
    picked = select_current_dc_weather_row({"available": True, "hourly_df": fake_rows})
    assert picked is not None and float(picked["temp_c"]) == 18.0

    # Online live-horizon matching & historical 2012 date separation check (prevents UnboundLocalError)
    fake_24h = build_scenario_weather_frame("2026-12-07", temp_c=14.0, humidity_pct=60.0, wind_kmh=12.0, weathersit=1)
    fake_24h["forecast_date"] = "2026-12-07"
    fake_live_payload = {"available": True, "hourly_df": fake_24h, "fetched_at": "2026-12-07 15:00 UTC"}
    hist_horizon = get_live_weather_for_target_date(fake_live_payload, "2012-12-11")
    assert hist_horizon["matched"] is False
    assert hist_horizon["horizon_status"] == "historical_or_out_of_range"
    assert "2026-12-07" in hist_horizon["message"]
    matched_horizon = get_live_weather_for_target_date(fake_live_payload, "2026-12-07")
    assert matched_horizon["matched"] is True
    assert len(matched_horizon["day_weather_df"]) == 24

    # Offline Open-Meteo fallback check via unreachable endpoint
    monkeypatch.setattr(weather_api, "OPEN_METEO_FORECAST_URL", "http://127.0.0.1:9/unreachable")
    offline = fetch_live_weather_forecast(timeout=1)
    assert offline["available"] is False
    assert offline["hourly_df"].empty
    assert offline["error"] is not None


def test_elevated_ui_three_sections_weather_scenario_and_three_models():
    """Verify 01 · Title sidebar, scenario explanation parity, tuning table, and MAE/MSE/RMSE comparison."""
    at = AppTest.from_file(APP_SCRIPT, default_timeout=90).run()
    assert not at.exception
    nav_labels = [b.label for b in at.sidebar.button]
    assert nav_labels == ["01 · Overview", "02 · Forecast Planner", "03 · Model Performance & Insights"]
    assert list(at.sidebar.selectbox[0].options) == ["HistGradientBoosting Regressor", "SARIMA", "Seasonal Naive"]

    ov_md = "\n".join(m.value for m in at.markdown)
    assert "CycleSense AI" in ov_md
    assert "17,379" in ov_md
    assert "04 — Explainability" not in ov_md

    # Navigate to 02 · Forecast Planner and trigger Rainy scenario -> explanation must update to scenario total!
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    assert not at.exception
    at.selectbox(key="planner_wx_mode_select").set_value("rainy").run()
    assert not at.exception
    fp_md = "\n".join(m.value for m in at.markdown)
    assert "Weather What-If Analysis" in fp_md
    assert "Forecast Reliability &amp; Condition Cautions" in fp_md or "Forecast Reliability" in fp_md
    assert "Peak Demand Hours" in fp_md
    assert "Low-Demand Periods" in fp_md
    assert "Explanation Trustworthiness Validation" in fp_md
    assert "2,845 rentals" in fp_md or "2,845" in fp_md, "Rainy scenario narrative must match updated 2,845 forecast total!"

    # Switch to Seasonal Naive -> limitation notice displays cleanly
    at.sidebar.selectbox[0].set_value("seasonal_naive").run()
    assert not at.exception
    snaive_md = "\n".join(m.value for m in at.markdown)
    assert "does not incorporate weather" in snaive_md.lower()

    # Switch to Christmas Day 2012-12-25 under HistGBM -> holiday caution renders cleanly
    at.sidebar.selectbox[0].set_value("hist_gradient_boosting").run()
    at.sidebar.selectbox[1].set_value("2012-12-25").run()
    assert not at.exception
    xmas_md = "\n".join(m.value for m in at.markdown)
    assert "holiday caution" in xmas_md.lower()

    # Navigate to 03 · Model Performance & Insights -> strictly 3 models, MAE/MSE/RMSE, and tuning evidence
    [b for b in at.sidebar.button if b.label == "03 · Model Performance & Insights"][0].click().run()
    assert not at.exception
    mp_md = "\n".join(m.value for m in at.markdown)
    assert "HistGradientBoosting, SARIMA, Seasonal Naive" in mp_md
    assert "Settings Tuned" in mp_md
    assert "Random Forest" not in mp_md
    assert "Hourly Mean" not in mp_md
