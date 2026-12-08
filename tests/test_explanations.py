"""Explainable AI faithfulness, counterfactual validation, and recommendations tests."""

import pandas as pd

from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.explainability.counterfactual import run_counterfactual_check
from src.explainability.explanation_generator import generate_explanation
from src.explainability.explanation_validator import validate_explanation_for_day
from src.explainability.uncertainty import (
    assess_forecast_uncertainty,
    assess_retrospective_weather_context,
)
from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.model_registry import load_saved_model
from src.planning.recommendations import generate_operational_recommendations


def test_explanations_switch_faithfully_with_model():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]
    target_day = pd.Timestamp("2012-12-11")

    m_gbm = load_saved_model("hist_gradient_boosting")
    m_base = load_saved_model("seasonal_naive")
    m_sarima = load_saved_model("sarima")

    exp_gbm = generate_explanation(m_gbm, df, target_day, pre_test)
    exp_base = generate_explanation(m_base, df, target_day, pre_test)
    exp_sarima = generate_explanation(m_sarima, df, target_day, pre_test)

    assert exp_gbm["model_key"] == "hist_gradient_boosting"
    assert exp_base["model_key"] == "seasonal_naive"
    assert exp_sarima["model_key"] == "sarima"
    assert len({exp_gbm["explanation_method"], exp_base["explanation_method"], exp_sarima["explanation_method"]}) == 3
    assert len({exp_gbm["day_narrative"], exp_base["day_narrative"], exp_sarima["day_narrative"]}) == 3
    # Ensure raw technical lag variable names do not appear in operator-facing peak explanations
    for p in exp_gbm["peak_hours"]:
        assert "lag_24" not in p["plain_explanation"]
        assert "hr_sin" not in p["plain_explanation"]


def test_counterfactual_validation_passes_all_models_multiple_dates():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]

    for target_str in ["2012-12-11", "2012-12-15", "2012-12-25"]:
        target_day = pd.Timestamp(target_str)
        for mkey in ["hist_gradient_boosting", "seasonal_naive", "sarima"]:
            model = load_saved_model(mkey)
            res = validate_explanation_for_day(model, df, target_day, pre_test)
            assert res["overall_status"] == "PASS", f"Validation failed for {mkey} on {target_str}: {res['checks']}"
            assert res["counterfactual"]["status"] == "PASS"


def test_counterfactual_sarima_respects_sign_and_inconclusive_threshold():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]
    sarima = load_saved_model("sarima")

    # Counterfactual perturbation on 2012-12-25 must move prediction opposite to stated top-factor contribution
    d_xmas = pd.Timestamp("2012-12-25")
    res_xmas = validate_explanation_for_day(sarima, df, d_xmas, pre_test)
    cf_xmas = res_xmas["counterfactual"]
    assert abs(cf_xmas["stated_contribution"]) >= 2.0
    assert cf_xmas["stated_contribution"] * cf_xmas["actual_prediction_delta"] < 0
    assert cf_xmas["status"] == "PASS"

    # If stated contribution is negligibly small (< 2.0), counterfactual must return INCONCLUSIVE rather than fake PASS
    masked = mask_future_observations(df, d_xmas - pd.Timedelta(hours=1))
    fake_tiny_exp = dict(res_xmas["explanation"])
    fake_tiny_exp["peak_hours"] = [dict(res_xmas["explanation"]["peak_hours"][0])]
    fake_tiny_exp["peak_hours"][0]["top_factors"] = [
        {
            "label": "Yesterday's 24-hour demand state (SARIMA s=24 carry-over)",
            "contribution": 0.5,
            "primary_feature": "sarima_lag_24_state",
        }
    ]
    cf_tiny = run_counterfactual_check(sarima, masked, d_xmas, fake_tiny_exp)
    assert cf_tiny["status"] == "INCONCLUSIVE"
    assert cf_tiny["passed"] is False


def test_shap_reference_and_clipping_disclosure():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]
    gbm = load_saved_model("hist_gradient_boosting")

    res = validate_explanation_for_day(gbm, df, pd.Timestamp("2012-12-25"), pre_test)
    exp = res["explanation"]
    assert "reference_comparison_note" in exp
    assert "clipping_adjustment" in exp
    assert "raw_unclipped_total" in exp
    # Verify check explicitly discloses raw additivity vs clipping
    shap_check = [c for c in res["checks"] if "TreeSHAP Additivity" in c["check_name"]][0]
    assert shap_check["status"] == "PASS"
    assert "Raw Output" in shap_check["detail"] or "zero clipping" in shap_check["detail"]


def test_unusual_holiday_triggers_reliability_warning():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]
    model = load_saved_model("hist_gradient_boosting")

    # 2012-12-25 is Christmas Day (holiday == 1)
    exp_holiday = generate_explanation(model, df, pd.Timestamp("2012-12-25"), pre_test)
    assert exp_holiday["uncertainty"]["is_unusual_day"] is True
    assert exp_holiday["uncertainty"]["reliability_label"] in {"Use caution", "Lower reliability"}
    assert "condition_category" in exp_holiday["uncertainty"]
    assert "interpretation_guidance" in exp_holiday["uncertainty"]

    # Post-hoc bad weather scenario (2012-12-20 had light rain/snow, weathersit=3) is detected cleanly for evaluation context
    retro_bad = assess_retrospective_weather_context(df, pd.Timestamp("2012-12-20"))
    assert retro_bad["is_bad_weather_day"] is True
    assert "unavailable" in retro_bad["interpretation_note"].lower()

    # Causal D-1 adverse weather trigger (using masked history <= D-1 23:00)
    target_normal = pd.Timestamp("2012-12-11")
    masked_wx = mask_future_observations(df, target_normal - pd.Timedelta(hours=1))
    d1_mask = (masked_wx.index >= target_normal - pd.Timedelta(days=1)) & (masked_wx.index < target_normal)
    masked_wx.loc[d1_mask, "weathersit"] = 3
    unc_wx = assess_forecast_uncertainty(masked_wx, target_normal, pre_test)
    assert unc_wx["diagnostics"]["prev_wx_severe"] is True
    assert unc_wx["is_unusual_day"] is True


def test_operator_facing_text_has_no_raw_feature_names():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]
    forbidden_tokens = ["lag_24", "lag_168", "hr_sin", "hr_cos", "workingday", "weathersit", "atemp", "windspeed"]

    for target_str in ["2012-12-11", "2012-12-25"]:
        target_day = pd.Timestamp(target_str)
        for mkey in ["hist_gradient_boosting", "seasonal_naive", "sarima"]:
            model = load_saved_model(mkey)
            res = validate_explanation_for_day(model, df, target_day, pre_test)
            exp = res["explanation"]
            cf = res["counterfactual"]
            text_blob = " ".join(
                [
                    exp.get("day_narrative", ""),
                    exp.get("how_model_predicts", ""),
                    exp.get("reference_comparison_note", ""),
                    " ".join(p["plain_explanation"] for p in exp.get("peak_hours", [])),
                    cf.get("factor_tested", ""),
                    cf.get("perturbation", ""),
                    cf.get("notes", ""),
                ]
            )
            for tok in forbidden_tokens:
                assert tok not in text_blob, f"Raw token '{tok}' leaked into operator UI text for {mkey} on {target_str}"


def test_recommendations_are_city_level_only():
    df = load_and_prepare_data(save_processed=False)
    _, _, _, sp = split_chronological(df)
    pre_test = df.loc[df.index <= sp.val_end]
    model = load_saved_model("hist_gradient_boosting")
    target_day = pd.Timestamp("2012-12-11")

    fc = model.predict_day(df, target_day)
    exp = generate_explanation(model, df, target_day, pre_test)
    rec = generate_operational_recommendations(fc, exp)

    assert len(rec["actions"]) >= 1
    assert "station" in rec["data_scope_notice"].lower()
    combined_text = " ".join(a["recommendation"].lower() for a in rec["actions"])
    assert "dock #" not in combined_text
    assert "move 1" not in combined_text
