"""Comprehensive automated tests for CycleSense AI advanced decision-support extensions."""

import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

from src.data.loader import load_raw_data
from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.decision_support.briefing_generator import (
    build_daily_operations_briefing,
    generate_briefing_pdf_bytes,
)
from src.decision_support.fleet_simulator import (
    compute_preset_capacities,
    simulate_fleet_preparation,
)
from src.decision_support.scenario_lab import SCENARIO_PRESETS, run_what_if_scenario
from src.explainability.explanation_generator import generate_explanation
from src.explainability.uncertainty import assess_retrospective_weather_context
from src.models.model_registry import load_saved_model
from src.utils.config import PROJECT_ROOT

APP_SCRIPT = str(PROJECT_ROOT / "app" / "streamlit_app.py")
from src.monitoring.anomaly_detector import detect_historical_anomalies
from src.monitoring.performance_monitor import (
    build_performance_monitor_summary,
    compute_drift_monitoring,
    compute_pretest_prediction_intervals,
)
from src.planning.recommendations import generate_operational_recommendations
from src.utils.config import FORECASTS_DIR, METRICS_DIR, TARGET_COLUMN


def test_smart_fleet_preparation_simulator():
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    day_fc = test_fcs[
        (test_fcs["model_key"] == "hist_gradient_boosting") & (test_fcs["forecast_date"] == "2012-12-11")
    ].sort_values("hr")

    presets = compute_preset_capacities(day_fc)
    assert presets["Conservative"] < presets["Normal"] < presets["High"]

    low_cap = simulate_fleet_preparation(day_fc, assumed_capacity=200, scenario_name="Conservative")
    high_cap = simulate_fleet_preparation(day_fc, assumed_capacity=1000, scenario_name="High")

    assert len(low_cap["hourly_df"]) == 24
    assert low_cap["daily_hypothetical_unmet_total"] > high_cap["daily_hypothetical_unmet_total"]
    assert high_cap["daily_hypothetical_unmet_total"] == 0.0
    assert (low_cap["hourly_df"]["utilization_pct"] <= 100.0).all()
    assert low_cap["daily_forecast_total"] == high_cap["daily_forecast_total"]
    assert "hypothetical" in low_cap["dataset_limitation_notice"].lower()
    assert "station" in low_cap["dataset_limitation_notice"].lower()


def test_scenario_lab_real_recalculation_and_no_leakage():
    full_df = load_and_prepare_data(save_processed=False)
    orig_copy = full_df.copy()
    gbm = load_saved_model("hist_gradient_boosting")
    sarima = load_saved_model("sarima")
    baseline = load_saved_model("seasonal_naive")
    target_day = pd.Timestamp("2012-12-11")

    for preset_key in SCENARIO_PRESETS:
        res = run_what_if_scenario(gbm, full_df, target_day, scenario_key=preset_key)
        assert len(res["comparison_df"]) == 24
        assert len(res["assumptions_changed"]) >= 1

    res_hol = run_what_if_scenario(gbm, full_df, target_day, scenario_key="hypothetical_holiday")
    res_inc = run_what_if_scenario(gbm, full_df, target_day, scenario_key="increased_prev_day")
    assert res_hol["scenario_total"] != res_hol["baseline_total"]
    assert res_inc["scenario_total"] != res_inc["baseline_total"]

    # SARIMA reacts to workingday/D-1 scaling
    res_sarima = run_what_if_scenario(sarima, full_df, target_day, scenario_key="reduced_prev_day")
    assert res_sarima["scenario_total"] < res_sarima["baseline_total"]

    # Seasonal Naive honestly stays invariant to holiday/D-1 edits and discloses limitation
    res_base = run_what_if_scenario(baseline, full_df, target_day, scenario_key="hypothetical_holiday")
    assert res_base["total_abs_diff"] == 0.0
    assert "7 days earlier" in res_base["model_support_notice"]

    # Verify original dataframe remained completely unmutated and future data never alters scenario
    assert full_df.equals(orig_copy)
    mutated = full_df.copy()
    mutated.loc[mutated.index >= target_day, TARGET_COLUMN] = 777777.0
    res_clean = run_what_if_scenario(gbm, full_df, target_day, scenario_key="reduced_prev_day")
    res_mut = run_what_if_scenario(gbm, mutated, target_day, scenario_key="reduced_prev_day")
    assert np.allclose(res_clean["comparison_df"]["scenario_forecast"], res_mut["comparison_df"]["scenario_forecast"])


def test_demand_anomaly_detection():
    full_df = load_and_prepare_data(save_processed=False)
    _, _, _, split_info = split_chronological(full_df)
    res = detect_historical_anomalies(full_df, split_info, z_threshold=2.5)

    anom_df = res["anomalies_df"]
    assert res["total_observed_hours"] == 17379
    assert 0 < len(anom_df) < res["total_observed_hours"]
    assert "High" in " ".join(anom_df["anomaly_type"].unique()) or "Extreme" in " ".join(anom_df["anomaly_type"].unique())

    # Inject synthetic high spike and low drop in a copied test frame to confirm statistical flagging
    copied = full_df.copy()
    probe_ts = pd.Timestamp("2012-06-12 08:00:00")
    normal_val = float(copied.loc[probe_ts, TARGET_COLUMN])
    copied.loc[probe_ts, TARGET_COLUMN] = 2500.0
    res_spike = detect_historical_anomalies(copied, split_info, z_threshold=2.5)
    flagged = res_spike["anomalies_df"]
    hit = flagged[flagged["timestamp"] == probe_ts]
    assert not hit.empty
    assert "High" in hit.iloc[0]["anomaly_type"]
    assert normal_val != 2500.0


def test_performance_monitor_intervals_drift_and_heatmap():
    full_df = load_and_prepare_data(save_processed=False)
    raw_df = load_raw_data(download_if_missing=False)
    _, _, _, split_info = split_chronological(full_df)
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    comp_df = pd.read_csv(METRICS_DIR / "model_comparison.csv")

    perf = build_performance_monitor_summary(test_fcs)
    assert perf["missing_ground_truth_rows"] == 6  # 2 missing test hours * 3 models
    for _, row in comp_df.iterrows():
        m_row = perf["model_summary_df"][perf["model_summary_df"]["model_key"] == row["model_key"]].iloc[0]
        assert np.isclose(m_row["mae"], row["mae"], atol=1e-6)
        assert np.isclose(m_row["rmse"], row["rmse"], atol=1e-6)
    assert len(perf["daily_perf_df"]) == 28 * 3
    assert len(perf["hourly_perf_df"]) == 24 * 3

    # Heatmap integrity against raw_df
    wk_piv = raw_df.groupby(["weekday", "hr"])["cnt"].mean().unstack("hr")
    mo_piv = raw_df.groupby(["mnth", "hr"])["cnt"].mean().unstack("hr")
    assert wk_piv.shape == (7, 24)
    assert mo_piv.shape == (12, 24)

    # Prediction Intervals strictly calibrated on pre-test validation residuals (invariant to test ground truth)
    gbm = load_saved_model("hist_gradient_boosting")
    day_fc = test_fcs[
        (test_fcs["model_key"] == "hist_gradient_boosting") & (test_fcs["forecast_date"] == "2012-12-11")
    ].sort_values("hr")
    pi = compute_pretest_prediction_intervals(day_fc, full_df, gbm, split_info)
    idf = pi["interval_df"]
    assert len(idf) == 24
    assert (idf["lower_bound"] <= idf["central_forecast"]).all()
    assert (idf["central_forecast"] <= idf["upper_bound"]).all()
    assert "not a statistical confidence interval" in pi["method_note"].lower()

    corrupted_test = full_df.copy()
    corrupted_test.loc[corrupted_test.index >= split_info.test_start, TARGET_COLUMN] = 99999.0
    pi_corrupted = compute_pretest_prediction_intervals(day_fc, corrupted_test, gbm, split_info)
    assert np.allclose(idf["upper_bound"], pi_corrupted["interval_df"]["upper_bound"])

    # Drift Monitoring
    drift = compute_drift_monitoring(full_df, test_fcs, split_info, "hist_gradient_boosting")
    assert (drift["psi_df"]["psi_train_vs_test"] >= 0.0).all()
    assert len(drift["rolling_error_df"]) == 28
    assert "monitoring" in drift["monitoring_disclaimer"].lower()


def test_daily_operations_briefing_and_pdf_export():
    full_df = load_and_prepare_data(save_processed=False)
    _, _, _, split_info = split_chronological(full_df)
    pre_test = full_df.loc[full_df.index <= split_info.val_end]
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")

    gbm = load_saved_model("hist_gradient_boosting")
    baseline = load_saved_model("seasonal_naive")

    d1 = pd.Timestamp("2012-12-11")
    d2 = pd.Timestamp("2012-12-25")

    def _make_briefing(model, date_ts):
        fc = test_fcs[
            (test_fcs["model_key"] == model.model_key) & (test_fcs["forecast_date"] == date_ts.strftime("%Y-%m-%d"))
        ].sort_values("hr")
        exp = generate_explanation(model, full_df, date_ts, pre_test)
        rec = generate_operational_recommendations(fc, exp)
        sim = simulate_fleet_preparation(fc, assumed_capacity=300, scenario_name="Normal")
        retro = assess_retrospective_weather_context(full_df, date_ts)
        return fc, build_daily_operations_briefing(fc, exp, rec, model.display_name, sim, retro)

    fc1, b1 = _make_briefing(gbm, d1)
    fc2, b2 = _make_briefing(gbm, d2)
    _, b_base = _make_briefing(baseline, d1)

    assert np.isclose(b1["demand_outlook"]["expected_daily_rentals"], fc1["predicted_demand"].sum())
    assert b1["executive_summary"] != b2["executive_summary"]
    assert b1["executive_summary"] != b_base["executive_summary"]

    pdf_bytes = generate_briefing_pdf_bytes(b1, day_df=fc1)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000


def test_streamlit_three_sections_render_without_errors():
    at = AppTest.from_file(APP_SCRIPT, default_timeout=90)
    at.run()
    assert not at.exception
    assert len(at.error) == 0

    expected_pages = [
        "01 · Overview",
        "02 · Forecast Planner",
        "03 · Model Performance & Insights",
    ]
    actual_nav = [b.label for b in at.sidebar.button]
    assert actual_nav == expected_pages
    for removed in ("04 — Explainability", "07 — Operations Simulator", "08 — Scenario Lab", "11 — Operations Briefing"):
        assert removed not in actual_nav

    for page in expected_pages:
        btn = [b for b in at.sidebar.button if b.label == page][0]
        btn.click().run()
        assert not at.exception, f"Exception on {page}: {at.exception}"
        assert len(at.error) == 0, f"Error on {page}: {[e.value for e in at.error]}"

    # Test interactive controls across Forecast Planner weather presets & date/model switching
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    at.selectbox(key="planner_wx_mode_select").set_value("hot").run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value("seasonal_naive")
    at.sidebar.selectbox[1].set_value("2012-12-25")
    at.run()
    assert not at.exception
    assert len(at.error) == 0
