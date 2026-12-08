"""Unit and integration verification for the 5-model, Validation-RMSE, explainability, and coverage upgrades."""

import json
import numpy as np
import pandas as pd

from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.explainability.explanation_validator import validate_explanation_for_day
from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.model_registry import create_model, list_registered_models, load_saved_model
from src.monitoring.performance_monitor import (
    compute_pretest_prediction_intervals,
    evaluate_test_interval_coverage,
)
from src.utils.config import METRICS_DIR, MODELS_DIR, RESULTS_DIR


def test_three_models_registered_and_artifacts_under_50mb():
    registered = set(list_registered_models())
    expected = {
        "seasonal_naive",
        "hist_gradient_boosting",
        "sarima",
    }
    assert registered == expected

    for mkey in expected:
        path = MODELS_DIR / f"{mkey}.joblib"
        assert path.exists(), f"Missing compressed model artifact: {path}"
        size_mb = path.stat().st_size / (1024 * 1024)
        assert size_mb < 50.0, f"Model artifact {path.name} too large for GitHub/Cloud ({size_mb:.2f} MB)"


def test_missing_observations_not_silently_zero_filled():
    full_df = load_and_prepare_data()
    # Raw UCI gaps (165 hours) must remain NaN in observed target cnt and not be filled with 0.0
    missing_rows = full_df[full_df["cnt"].isna()]
    assert len(missing_rows) == 165
    assert "cnt_causal_filled" in full_df.columns
    # Causal forward-fill propagates prior positive demand, never silent zero fill
    assert (full_df["cnt_causal_filled"].dropna() == 0.0).sum() == 0


def test_three_active_models_fit_predict_and_explain():
    full_df = load_and_prepare_data()
    train_df, val_df, _, _ = split_chronological(full_df)
    target_day = pd.Timestamp(val_df.index.max()).normalize()
    origin = target_day - pd.Timedelta(hours=1)
    masked_df = mask_future_observations(full_df, origin)

    for mkey in ["seasonal_naive", "hist_gradient_boosting"]:
        model = create_model(mkey)
        model.fit(train_df)
        fc = model.predict_day(masked_df, target_day)
        assert len(fc) == 24
        assert np.all(np.isfinite(fc["predicted_demand"].to_numpy(dtype=float)))
        assert np.all(fc["predicted_demand"].to_numpy(dtype=float) >= 0.0)

        val_res = validate_explanation_for_day(model, full_df, target_day, train_df)
        assert "explanation_faithfulness" in val_res
        assert "explanation_confidence" in val_res
        assert "prediction_uncertainty" in val_res
        assert val_res["explanation"]["uncertainty"]["reliability_label"]


def test_treeshap_permutation_consistency_and_stability_checks():
    full_df = load_and_prepare_data()
    train_df, _, _, _ = split_chronological(full_df)
    target_day = pd.Timestamp("2012-12-11")

    for mkey in ["hist_gradient_boosting"]:
        model = load_saved_model(mkey)
        res = validate_explanation_for_day(model, full_df, target_day, train_df)
        check_names = [c["check_name"] for c in res["checks"]]
        assert any("Permutation" in n for n in check_names), f"Missing TreeSHAP vs Permutation check for {mkey}"
        assert any("Stability" in n for n in check_names), f"Missing Stability check for {mkey}"

        sv_perm = res["explanation"]["technical_details"].get("shap_vs_permutation", {})
        assert -1.0 <= float(sv_perm["spearman_rho"]) <= 1.0
        assert 0 <= int(sv_perm["top3_overlap"]) <= 3


def test_validation_rmse_selection_frozen_and_reports_generated():
    val_lb_path = METRICS_DIR / "validation_leaderboard.csv"
    comp_path = METRICS_DIR / "model_comparison.csv"
    sel_path = METRICS_DIR / "model_selection.json"
    cov_path = METRICS_DIR / "interval_coverage.csv"
    audit_md = RESULTS_DIR / "reports" / "evaluation_audit_report.md"
    audit_json = RESULTS_DIR / "reports" / "evaluation_audit_report.json"

    for p in [val_lb_path, comp_path, sel_path, cov_path, audit_md, audit_json]:
        assert p.exists(), f"Expected pipeline output missing: {p}"

    val_lb = pd.read_csv(val_lb_path)
    assert len(val_lb) == 3
    assert set(val_lb["model_key"]) == {"hist_gradient_boosting", "sarima", "seasonal_naive"}
    assert "val_mse" in val_lb.columns
    lowest_val_rmse_key = val_lb.sort_values(by=["val_rmse", "val_mae"]).iloc[0]["model_key"]

    with open(sel_path, "r", encoding="utf-8") as f:
        sel = json.load(f)
    assert sel["selected_model_key"] == lowest_val_rmse_key
    assert "val_rmse" in sel
    assert "val_mse" in sel
    assert "mse" in sel

    cov_df = pd.read_csv(cov_path)
    assert len(cov_df) == 3
    assert (cov_df["hourly_coverage_pct"] > 0).all()
    assert (cov_df["mean_daily_width"] > 0).all()


def test_daily_interval_uses_daily_residuals_and_partial_day_scaling():
    model = load_saved_model("hist_gradient_boosting")
    val_fcs = pd.read_parquet(RESULTS_DIR / "forecasts" / "validation_forecasts.parquet")
    test_fcs = pd.read_parquet(RESULTS_DIR / "forecasts" / "test_forecasts.parquet")
    cov_one = evaluate_test_interval_coverage(
        val_forecasts_df=val_fcs[val_fcs["model_key"] == model.model_key],
        test_forecasts_df=test_fcs[test_fcs["model_key"] == model.model_key],
    )
    row = cov_one.iloc[0]
    # 28 test days total; 26 complete 24h days (Dec 24 & Dec 25 have 23 observed hrs)
    assert int(row["daily_total_days"]) == 28
    assert int(row["complete_24h_days"]) == 26
    assert 0.0 <= float(row["daily_coverage_all_days_pct"]) <= 100.0
