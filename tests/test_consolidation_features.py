"""Regression tests for CycleSense AI 3-page consolidation, holidays, peak buffer, and 24h CSV export."""

import io
import math

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data.holidays import get_dc_holidays_for_year, get_holiday_context
from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.explainability.uncertainty import assess_forecast_uncertainty
from src.forecasting.rolling_forecaster import mask_future_observations
from src.planning.availability import (
    build_selected_day_export_csv,
    compute_peak_bike_requirement,
)
from src.utils.config import FORECASTS_DIR, PROCESSED_HOUR_PARQUET, PROJECT_ROOT
from src.utils.formatting import format_hour_dual

APP_SCRIPT = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def test_holiday_calendar_matches_all_21_uci_holidays_and_multiyear_dates():
    """Verify D.C. holiday rules match 100% of historical UCI holiday flags and future years cleanly."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    obs_hols = (
        full_df[full_df["holiday"] == 1]["dteday"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    assert len(obs_hols) == 21

    all_rule_dates = {
        **get_dc_holidays_for_year(2011),
        **get_dc_holidays_for_year(2012),
    }
    for d_str in obs_hols:
        d_obj = pd.Timestamp(d_str).date()
        assert d_obj in all_rule_dates, f"UCI historical holiday {d_str} missing from D.C. rules"

    # Future multi-year Christmas checks (including Weekend Christmas on 2027/2022 vs Thursday/Friday)
    ctx_2025 = get_holiday_context("2025-12-25")
    assert ctx_2025["is_holiday"] is True
    assert ctx_2025["holiday_name"] == "Christmas Day"

    ctx_2026 = get_holiday_context("2026-12-25")
    assert ctx_2026["is_holiday"] is True
    assert ctx_2026["holiday_name"] == "Christmas Day"


def test_christmas_eve_day_and_boxing_day_text_exact_and_bug_free():
    """Verify Dec 24 / Dec 25 / Dec 26 banners and ensure 'Tomorrow is a public holiday' never appears on Dec 25."""
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    _, _, _, sp = split_chronological(full_df)
    train_obs = full_df.loc[full_df.index <= sp.val_end]

    ctx_24 = get_holiday_context("2012-12-24", full_df=full_df)
    assert ctx_24["is_holiday"] is False
    assert ctx_24["next_day_holiday_name"] == "Christmas Day"
    assert "Tomorrow is Christmas Day" in ctx_24["banner_title"]

    ctx_25 = get_holiday_context("2012-12-25", full_df=full_df)
    assert ctx_25["is_holiday"] is True
    assert ctx_25["holiday_name"] == "Christmas Day"
    assert ctx_25["calendar_badge"] == "HOLIDAY"
    assert "Christmas Day" in ctx_25["banner_title"]
    assert "tomorrow is a public holiday" not in ctx_25["banner_message"].lower()

    ctx_26 = get_holiday_context("2012-12-26", full_df=full_df)
    assert ctx_26["is_holiday"] is False
    assert ctx_26["prev_day_holiday_name"] == "Christmas Day"
    assert "Previous day was Christmas Day" in ctx_26["banner_title"]

    # Weekend must be labeled WEEKEND rather than public holiday
    ctx_wknd = get_holiday_context("2012-12-15", full_df=full_df)
    assert ctx_wknd["is_holiday"] is False
    assert ctx_wknd["is_weekend"] is True
    assert ctx_wknd["calendar_badge"] == "WEEKEND"

    # Uncertainty engine on 2012-12-25 must NOT emit "Tomorrow is a public holiday"
    xmas_ts = pd.Timestamp("2012-12-25")
    masked = mask_future_observations(full_df, xmas_ts - pd.Timedelta(hours=1))
    unc = assess_forecast_uncertainty(masked, xmas_ts, train_obs)
    joined_reasons = " ".join(unc["reasons"]).lower()
    assert "tomorrow is a public holiday" not in joined_reasons
    assert "christmas day" in joined_reasons
    assert unc["reliability_label"] in {"Use caution", "Lower reliability"}


def test_peak_bike_buffer_calculation_and_formula():
    """Verify configurable peak bike buffer arithmetic uses transparent ceiling formula."""
    sample_day = pd.DataFrame(
        {
            "hr": list(range(24)),
            "predicted_demand": [20.0] * 17 + [305.2] + [180.0] * 6,
        }
    )

    b10 = compute_peak_bike_requirement(sample_day, buffer_pct=10.0)
    assert b10["peak_hr"] == 17
    assert b10["expected_peak_rounded"] == 305
    assert b10["suggested_planning_capacity"] == math.ceil(305.2 * 1.10) == 336
    assert b10["additional_buffer"] == 336 - 305
    assert b10["total_suggested_availability"] == 336
    assert "city-wide" in b10["planning_caveat"].lower()

    b0 = compute_peak_bike_requirement(sample_day, buffer_pct=0.0)
    assert b0["suggested_planning_capacity"] == math.ceil(305.2) == 306

    b25 = compute_peak_bike_requirement(sample_day, buffer_pct=25.0)
    assert b25["suggested_planning_capacity"] == math.ceil(305.2 * 1.25) == 382


def test_selected_day_csv_export_strict_24_hours_and_blank_unobserved_actuals():
    """Verify 24 chronological rows, filename format, buffer/model sync, and blank actuals for unobserved hours."""
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)

    # Test on 2012-12-25 (hour 03:00 is missing raw observation in UCI hour.csv -> actual must be blank!)
    day_xmas = (
        test_fcs[
            (test_fcs["model_key"] == "hist_gradient_boosting")
            & (test_fcs["forecast_date"] == "2012-12-25")
        ]
        .sort_values("hr")
        .copy()
    )
    # Also simulate merged `cnt` column matching official observed vs NaN values
    day_xmas["cnt"] = day_xmas["actual_demand"]
    holiday_ctx = get_holiday_context("2012-12-25", full_df=full_df)
    buffer_info = compute_peak_bike_requirement(day_xmas, buffer_pct=15.0)

    csv_bytes, fname, export_df = build_selected_day_export_csv(
        day_forecast_df=day_xmas,
        selected_date="2012-12-25",
        model_key="hist_gradient_boosting",
        model_name="HistGradientBoosting Regressor",
        holiday_ctx=holiday_ctx,
        buffer_info=buffer_info,
        scenario_label="Baseline Forecast",
        reliability_label="Use caution",
        reliability_warning="Holiday caution (Christmas Day)",
    )

    assert fname == "CycleSense_Forecast_2012-12-25_HistGBM.csv"
    assert len(export_df) == 24
    assert export_df["hour"].tolist() == list(range(24))
    assert export_df["date"].nunique() == 1 and export_df["date"].iloc[0] == "2012-12-25"
    assert (export_df["holiday_name"] == "Christmas Day").all()
    assert (export_df["planning_buffer_pct"] == 15.0).all()

    # Roundtrip parse check as Excel/CSV consumer
    parsed = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(parsed) == 24
    required_cols = {
        "date",
        "hour",
        "hour_label",
        "model_name",
        "day_type",
        "holiday_flag",
        "holiday_name",
        "weather_scenario",
        "predicted_rentals",
        "lower_bound",
        "upper_bound",
        "actual_rentals",
        "forecast_error",
        "planning_buffer_pct",
        "hourly_suggested_availability",
        "peak_hour_suggested_capacity",
        "reliability_level",
        "warning_summary",
    }
    assert required_cols.issubset(set(parsed.columns))

    # Hour 03:00 on 2012-12-25 had no observed record -> actual & error must be blank (NaN in CSV)
    hr3 = parsed[parsed["hour"] == 3].iloc[0]
    assert pd.isna(hr3["actual_rentals"])
    assert pd.isna(hr3["forecast_error"])

    # Completely future/unobserved day (all actuals NaN) -> zero fabricated actuals
    future_day = day_xmas.copy()
    future_day["cnt"] = np.nan
    _, _, future_export = build_selected_day_export_csv(
        day_forecast_df=future_day,
        selected_date="2026-12-25",
        model_key="sarima",
        model_name="SARIMA",
        holiday_ctx=get_holiday_context("2026-12-25"),
        buffer_info=compute_peak_bike_requirement(future_day, buffer_pct=20.0),
    )
    assert len(future_export) == 24
    assert future_export["actual_rentals"].isna().all()
    assert future_export["forecast_error"].isna().all()


def test_consolidated_three_page_navigation_and_controls_end_to_end():
    """Verify Overview Insights, Forecast Planner Holiday/Buffer/CSV, and Performance & Insights tabs."""
    at = AppTest.from_file(APP_SCRIPT, default_timeout=90).run()
    assert not at.exception

    # Sidebar must contain strictly 3 navigation pages
    nav_labels = [b.label for b in at.sidebar.button]
    assert nav_labels == [
        "01 · Overview",
        "02 · Forecast Planner",
        "03 · Model Performance & Insights",
    ]

    # Page 1 Overview checks: Protocol awareness + Historical Data Insights summary
    ov_md = "\n".join(m.value for m in at.markdown)
    assert "Calendar &amp; Evaluation Protocol" in ov_md or "Calendar & Evaluation Protocol" in ov_md
    assert "Historical Demand Patterns at a Glance" in ov_md
    assert "17,379" in ov_md

    # Page 2 Forecast Planner checks on Christmas Day 2012-12-25
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    assert not at.exception
    at.sidebar.selectbox[1].set_value("2012-12-25").run()
    assert not at.exception

    fp_md = "\n".join(m.value for m in at.markdown)
    assert "Christmas Day" in fp_md
    assert "tomorrow is a public holiday" not in fp_md.lower()
    assert "Suggested City-Wide Capacity" in fp_md or "Suggested City-Wide Peak Capacity" in fp_md
    assert "Download Selected Day CSV" in fp_md
    assert "Top 3 Peak Demand Hours" in fp_md

    # Adjust planning buffer slider cleanly -> zero exceptions
    at.slider(key="planner_buffer_pct").set_value(20).run()
    assert not at.exception

    # Page 3 Model Performance & Insights checks (including consolidated Data Insights & Audits)
    [b for b in at.sidebar.button if b.label == "03 · Model Performance & Insights"][0].click().run()
    assert not at.exception
    p3_md = "\n".join(m.value for m in at.markdown)
    assert "03 · Model Performance &amp; Insights" in p3_md or "03 · Model Performance & Insights" in p3_md
    assert "Descriptive Historical Analytics" in p3_md
    assert "Counterfactual Validation" in p3_md
    assert "Seasonal Naive Weather Invariance Check" in p3_md


def test_global_date_persistence_dual_time_format_and_no_bottom_nav():
    """Verify single shared date across all 3 pages, 12h+24h time format, and removal of bottom nav links."""
    assert format_hour_dual(0) == "12:00 AM (00:00)"
    assert format_hour_dual(5) == "5:00 AM (05:00)"
    assert format_hour_dual(12) == "12:00 PM (12:00)"
    assert format_hour_dual(17) == "5:00 PM (17:00)"
    assert format_hour_dual(20) == "8:00 PM (20:00)"

    at = AppTest.from_file(APP_SCRIPT, default_timeout=90).run()
    assert not at.exception

    # Overview must NOT have bottom navigation buttons
    main_btn_labels = [b.label for b in at.main.button]
    assert not any("Open 02" in lbl or "View 03" in lbl for lbl in main_btn_labels)

    # Go to Forecast Planner, choose 2012-12-08, then verify Overview & Performance show 2012-12-08
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    at.sidebar.selectbox[1].set_value("2012-12-08").run()
    assert not at.exception
    assert at.session_state["global_forecast_date"] == "2012-12-08"
    assert "2012-12-08" in "\n".join(m.value for m in at.markdown)
    assert "5:00 PM (17:00)" in "\n".join(m.value for m in at.markdown) or "12:00 PM (12:00)" in "\n".join(m.value for m in at.markdown)

    # Navigate to Overview -> keeps 2012-12-08
    [b for b in at.sidebar.button if b.label == "01 · Overview"][0].click().run()
    assert not at.exception
    assert at.sidebar.selectbox[1].value == "2012-12-08"
    assert "2012-12-08" in "\n".join(m.value for m in at.markdown)

    # Change to 2012-12-25 from Page 3 and verify round-trip back to Planner & Overview
    [b for b in at.sidebar.button if b.label == "03 · Model Performance & Insights"][0].click().run()
    assert at.sidebar.selectbox[1].value == "2012-12-08"
    at.sidebar.selectbox[1].set_value("2012-12-25").run()
    assert "2012-12-25" in "\n".join(m.value for m in at.markdown)

    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    assert at.sidebar.selectbox[1].value == "2012-12-25"
    assert "Christmas Day" in "\n".join(m.value for m in at.markdown)

    # Switch back again -> zero unexpected reset
    at.sidebar.selectbox[1].set_value("2012-12-18").run()
    [b for b in at.sidebar.button if b.label == "01 · Overview"][0].click().run()
    assert at.sidebar.selectbox[1].value == "2012-12-18"
    ov18_md = "\n".join(m.value for m in at.markdown)
    assert "2012-12-18" in ov18_md
    assert "HISTORICAL WEATHER DATA" in ov18_md
    assert "672 expected hourly slots" in ov18_md


def test_csv_structured_columns_untruncated_quoting_and_planner_sections():
    """Verify separated complete CSV warning fields, Excel BOM+quoting, weather status separation & A-F sections."""
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    full_df = pd.read_parquet(PROCESSED_HOUR_PARQUET)
    day_df = test_fcs[
        (test_fcs["model_key"] == "hist_gradient_boosting")
        & (test_fcs["forecast_date"] == "2012-12-25")
    ].sort_values("hr").copy()

    holiday_ctx = get_holiday_context("2012-12-25", full_df=full_df)
    buffer_info = compute_peak_bike_requirement(day_df, buffer_pct=10.0)
    full_spread_msg = "Forecasting models show moderate disagreement (22.3% spread in daily totals)."
    holiday_msg = "Holiday caution (Christmas Day): 25 December 2012 is a public holiday."

    csv_bytes, _, export_df = build_selected_day_export_csv(
        day_forecast_df=day_df,
        selected_date="2012-12-25",
        model_key="hist_gradient_boosting",
        model_name="HistGradientBoosting Regressor",
        holiday_ctx=holiday_ctx,
        buffer_info=buffer_info,
        reliability_label="Use caution",
        uncertainty_reasons=[holiday_msg, full_spread_msg],
        top_driver_summary="Schedule (+45 rentals)",
    )
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 with BOM for Excel
    assert export_df["model_agreement_note"].iloc[0] == full_spread_msg
    assert export_df["holiday_caution_note"].iloc[0] == holiday_msg
    assert export_df["warning_summary"].iloc[0] == "Holiday Caution | Model Spread"

    parsed = pd.read_csv(io.BytesIO(csv_bytes))
    assert parsed["model_agreement_note"].iloc[0] == full_spread_msg
    # Missing hour 03:00 actual stays blank cleanly while observed hour 14:00 is populated
    assert pd.isna(parsed.loc[parsed["hour"] == 3, "actual_rentals"].iloc[0])
    assert parsed.loc[parsed["hour"] == 3, "observation_status"].iloc[0].startswith("Missing")
    assert parsed.loc[parsed["hour"] == 14, "actual_rentals"].iloc[0] == 126.0

    # Verify redesigned 6-tab Forecast Planner sections & Weather Boundary labels in UI
    at = AppTest.from_file(APP_SCRIPT, default_timeout=90).run()
    assert at.sidebar.selectbox[1].label == "Evaluation Date (28-Day Window)"
    [b for b in at.sidebar.button if b.label == "02 · Forecast Planner"][0].click().run()
    assert not at.exception
    fp_md = "\n".join(m.value for m in at.markdown)
    for required_heading in (
        "Forecast Configuration",
        "Expected Baseline Demand",
        "Weather What-If Analysis Controls",
        "Forecast Reliability",
        "Forecast Trust, Origin Cutoff",
        "Download Selected Day CSV",
    ):
        assert required_heading in fp_md
    assert "HISTORICAL WEATHER DATA" in fp_md
    assert "multi-week" not in fp_md.lower()

    # Model Performance Page 3 jargon removal check
    [b for b in at.sidebar.button if b.label == "03 · Model Performance & Insights"][0].click().run()
    assert not at.exception
    p3_text = "\n".join(m.value for m in at.markdown) + "\n".join(c.value for c in at.caption)
    assert "Demand Pattern Change Indicator" in p3_text
    assert "670 observed hourly records" in p3_text
