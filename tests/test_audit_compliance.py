"""Audit compliance tests for rolling audit table, interactive counterfactuals, and model-switch parity."""

import pandas as pd

from src.data.preprocessing import split_chronological
from src.explainability.counterfactual import run_interactive_counterfactual_demo
from src.explainability.explanation_generator import generate_explanation
from src.forecasting.rolling_forecaster import (
    build_feature_leakage_audit_table,
    build_rolling_forecast_audit_table,
)
from src.models.model_registry import load_saved_model
from src.utils.config import FORECASTS_DIR, PROCESSED_HOUR_PARQUET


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
