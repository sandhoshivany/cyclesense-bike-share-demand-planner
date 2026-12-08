"""Audit compliance tests for rolling audit table, interactive counterfactuals, and model-switch parity."""

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data.preprocessing import split_chronological
from src.data.weather_api import WEATHER_SCENARIO_PRESETS, build_scenario_weather_frame
from src.explainability.counterfactual import run_interactive_counterfactual_demo
from src.explainability.explanation_generator import generate_explanation
from src.forecasting.rolling_forecaster import (
    build_feature_leakage_audit_table,
    build_rolling_forecast_audit_table,
    mask_future_observations,
)
from src.models.model_registry import load_saved_model
from src.monitoring.performance_monitor import compute_pretest_prediction_intervals
from src.utils.config import FORECASTS_DIR, PROCESSED_HOUR_PARQUET, PROJECT_ROOT

APP_SCRIPT = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def test_rolling_28day_audit_table_and_feature_legitimacy():
    """Verify all 28 test dates have origin D-1 23:00, 24 forecast hours, and PASS leakage check."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    test_forecasts_df = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")

    audit_df = build_rolling_forecast_audit_table(test_forecasts_df, full_df=full_df)
    assert len(audit_df) == 28
    assert audit_df["Forecast date"].iloc[0] == "2012-12-04"
    assert audit_df["Forecast date"].iloc[-1] == "2012-12-31"
    assert audit_df["Leakage check"].str.startswith("PASS").all()

    # Dec 24 & Dec 25 each have 1 unobserved hour preserved cleanly out of 24 slots
    dec25_row = audit_df[audit_df["Forecast date"] == "2012-12-25"].iloc[0]
    assert "24 (23/24 obs)" == dec25_row["Forecast hours"]

    feat_audit = build_feature_leakage_audit_table()
    assert len(feat_audit) >= 4
    assert feat_audit["Input Category"].str.contains("Excluded Future").any()


def test_model_switch_changes_forecast_peaks_and_explanations_on_ordinary_date():
    """Verify HistGradientBoosting vs Seasonal Naive genuinely change predictions and explanations."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    train_df, _, _, _ = split_chronological(full_df)
    ordinary_day = pd.Timestamp("2012-12-11")

    hgbm = load_saved_model("hist_gradient_boosting")
    snaive = load_saved_model("seasonal_naive")

    exp_hgbm = generate_explanation(hgbm, full_df, ordinary_day, train_df)
    exp_snaive = generate_explanation(snaive, full_df, ordinary_day, train_df)

    assert exp_hgbm["day_narrative"] != exp_snaive["day_narrative"]
    assert "one week earlier" in exp_snaive["day_narrative"].lower()
    assert exp_hgbm["predicted_total"] != exp_snaive["predicted_total"]
    assert exp_hgbm["peak_hours"][0]["plain_explanation"] != exp_snaive["peak_hours"][0]["plain_explanation"]


def test_interactive_counterfactual_demo_reruns_model_and_validates_direction():
    """Verify interactive counterfactual checks re-run each model and enforce invariants."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    train_df, _, _, _ = split_chronological(full_df)
    ordinary_day = pd.Timestamp("2012-12-11")

    hgbm = load_saved_model("hist_gradient_boosting")
    snaive = load_saved_model("seasonal_naive")

    # Dropping yesterday demand by 30% on HistGradientBoosting must shift forecast downward cleanly
    res_hgbm = run_interactive_counterfactual_demo(
        hgbm,
        full_df,
        ordinary_day,
        train_df,
        factor_key="yesterday_demand",
        shift_pct=-30.0,
    )
    assert res_hgbm["validation_status"] in {"PASS", "INCONCLUSIVE"}
    assert res_hgbm["daily_delta"] <= 0.0
    assert res_hgbm["original_narrative"] != res_hgbm["updated_narrative"]

    # Seasonal Naive must show exact 0.0 delta for weather perturbations (weather invariant)
    res_snaive_wx = run_interactive_counterfactual_demo(
        snaive,
        full_df,
        ordinary_day,
        train_df,
        factor_key="weather_temp",
        temp_shift_c=-8.0,
    )
    assert res_snaive_wx["validation_status"] == "PASS"
    assert abs(res_snaive_wx["daily_delta"]) < 1e-6

    # Seasonal Naive shifting last_week_demand (-30%) must follow exactly -30% direction
    res_snaive_d7 = run_interactive_counterfactual_demo(
        snaive,
        full_df,
        ordinary_day,
        train_df,
        factor_key="last_week_demand",
        shift_pct=-30.0,
    )
    assert res_snaive_d7["validation_status"] == "PASS"
    assert res_snaive_d7["daily_delta"] < -100.0


def test_complete_shap_reconciliation_and_lag24_visibility_multi_date():
    """Verify exact daily driver reconciliation (zero double counting) and lag_24 visibility across dates/models."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    train_df, _, _, _ = split_chronological(full_df)
    test_dates = ["2012-12-05", "2012-12-11", "2012-12-15", "2012-12-25"]

    hgbm = load_saved_model("hist_gradient_boosting")
    sarima = load_saved_model("sarima")
    snaive = load_saved_model("seasonal_naive")

    for dt_str in test_dates:
        ts = pd.Timestamp(dt_str)
        # HistGradientBoosting: exact additive reconciliation & zero overlapping feature groups
        exp_h = generate_explanation(hgbm, full_df, ts, train_df)
        recon_h = exp_h["driver_reconciliation"]
        assert recon_h["is_additive"] is True
        assert abs(recon_h["residual_diff"]) < 1e-6

        featured = recon_h["featured_drivers"]
        labels = [d["label"] for d in featured]
        assert len(labels) == len(set(labels))
        assert sum(1 for d in featured if d.get("prominent")) <= 3
        assert "Demand at the same hour yesterday" in labels
        assert "Weather conditions" in labels

        recomputed_h = (
            recon_h["model_baseline"]
            + sum(d["contribution"] for d in featured)
            + recon_h["other_factors"]
            + recon_h["clipping_adjustment"]
        )
        assert np.isclose(recomputed_h, exp_h["predicted_total"], atol=1e-6)

        # Seasonal Naive & SARIMA also populate coherent reconciliation payloads
        exp_sn = generate_explanation(snaive, full_df, ts, train_df)
        recon_sn = exp_sn["driver_reconciliation"]
        assert recon_sn["is_additive"] is True
        assert abs(recon_sn["residual_diff"]) < 1e-6

        exp_sa = generate_explanation(sarima, full_df, ts, train_df)
        recon_sa = exp_sa["driver_reconciliation"]
        assert recon_sa["is_additive"] is False
        assert np.isclose(recon_sa["reconciled_total"], exp_sa["predicted_total"], atol=1e-6)


def test_scenario_interval_consistency_and_cross_page_sync_dec5():
    """Verify Dec 5 Baseline (5,851) vs Cold preset (4,760), summed scenario hourly bounds, and Overview sync."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    _, _, _, sp = split_chronological(full_df)
    hgbm = load_saved_model("hist_gradient_boosting")
    t5 = pd.Timestamp("2012-12-05")
    m5 = mask_future_observations(full_df, t5 - pd.Timedelta(hours=1))
    base_df = hgbm.predict_day(m5, t5)
    base_pi = compute_pretest_prediction_intervals(base_df, full_df, hgbm, sp)

    cold = WEATHER_SCENARIO_PRESETS["cold"]
    cold_wx = build_scenario_weather_frame("2012-12-05", cold["temp_c"], cold["humidity_pct"], cold["wind_kmh"], cold["weathersit"])
    cold_df = hgbm.predict_day(m5, t5, weather_override=cold_wx)
    assert round(float(base_df["predicted_demand"].sum())) == 5851
    assert round(float(cold_df["predicted_demand"].sum())) == 4760

    q_lo = float(base_pi["q_low_offset"])
    q_hi = float(base_pi["q_high_offset"])
    scen_preds = cold_df.sort_values("hr")["predicted_demand"].to_numpy(dtype=float)
    exp_sum_lo = float(np.sum(np.round(np.clip(scen_preds + q_lo, 0.0, None), 1)))
    exp_sum_hi = float(np.sum(np.round(np.maximum(scen_preds, np.clip(scen_preds + q_hi, 0.0, None)), 1)))

    # End-to-end AppTest flow for Dec 5: Cold scenario -> Planner intervals -> Overview notice -> Reset -> Disappears
    at = AppTest.from_file(APP_SCRIPT, default_timeout=90).run()
    assert not at.exception
    at.sidebar.selectbox[1].set_value("2012-12-05").run()
    assert not at.exception
    assert "Active Weather Scenario in Forecast Planner" not in "\n".join(m.value for m in at.markdown)

    # Go to Forecast Planner, select Cold weather ('cold')
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    wx_sel = [sb for sb in at.selectbox if sb.label == "Weather Input Source / Scenario Preset"][0]
    wx_sel.set_value("cold").run()
    assert not at.exception

    fp_md = "\n".join(m.value for m in at.markdown)
    assert "5,851" in fp_md
    assert "4,760" in fp_md
    assert f"{exp_sum_lo:,.0f}–{exp_sum_hi:,.0f}" in fp_md
    assert "not a statistically calibrated daily confidence interval" in fp_md.lower()
    assert "Total Reconciliation:" in fp_md

    # Switch back to Overview -> must display active scenario notice comparing 5,851 vs 4,760
    [b for b in at.sidebar.button if b.label == "01 · Overview"][0].click().run()
    assert not at.exception
    ov_md = "\n".join(m.value for m in at.markdown)
    assert "Active Weather Scenario in Forecast Planner" in ov_md
    assert "5,851" in ov_md
    assert "4,760" in ov_md

    # Return to Planner, reset to 'baseline', then return to Overview -> notice must disappear
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    wx_sel = [sb for sb in at.selectbox if sb.label == "Weather Input Source / Scenario Preset"][0]
    wx_sel.set_value("baseline").run()
    [b for b in at.sidebar.button if b.label == "01 · Overview"][0].click().run()
    assert not at.exception
    assert "Active Weather Scenario in Forecast Planner" not in "\n".join(m.value for m in at.markdown)
