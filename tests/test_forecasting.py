"""Rolling 24-hour forecasting, model artifacts, and runtime tests."""

import json
import sys

import pandas as pd

from src.data.preprocessing import load_and_prepare_data
from src.forecasting.rolling_forecaster import validate_rolling_forecasts
from src.models.model_registry import get_model_artifact_path, load_saved_model
from src.utils.config import FORECASTS_DIR, MAX_ALLOWED_CPU_RUNTIME_SEC, METRICS_DIR


def test_all_three_models_load_and_predict_24h():
    df = load_and_prepare_data(save_processed=False)
    target_date = pd.Timestamp("2012-12-15")
    for mkey in ["seasonal_naive", "hist_gradient_boosting", "sarima"]:
        model = load_saved_model(mkey)
        pred_df = model.predict_day(df, target_date)
        assert len(pred_df) == 24
        assert (pred_df["predicted_demand"] >= 0).all()
        assert (pd.to_datetime(pred_df["forecast_origin"]) == target_date - pd.Timedelta(hours=1)).all()


def test_saved_28_day_test_forecasts_valid():
    fc_path = FORECASTS_DIR / "test_forecasts.parquet"
    assert fc_path.exists(), "Run `python -m src.run_pipeline` first."
    fc_df = pd.read_parquet(fc_path)
    expected_dates = list(pd.date_range("2012-12-04", "2012-12-31", freq="D"))
    res = validate_rolling_forecasts(fc_df, expected_dates)
    assert res["valid"] is True
    assert res["days_evaluated"] == 28
    assert set(fc_df["model_key"].unique()) == {
        "seasonal_naive",
        "hist_gradient_boosting",
        "sarima",
    }


def test_cpu_runtime_under_10_minutes():
    sel_path = METRICS_DIR / "model_selection.json"
    assert sel_path.exists()
    with open(sel_path, "r", encoding="utf-8") as f:
        sel = json.load(f)
    assert sel["total_evaluation_pipeline_runtime_sec"] < MAX_ALLOWED_CPU_RUNTIME_SEC
    assert sel["under_10_min_cpu_limit"] is True


def test_deployment_model_pickle_compat_and_lightweight_sarima():
    sys.modules.pop("_loss", None)
    hgbm = load_saved_model("hist_gradient_boosting")
    assert hgbm.is_fitted

    sarima_path = get_model_artifact_path("sarima")
    assert sarima_path.stat().st_size < 1_000_000
    sarima = load_saved_model("sarima")
    diag = sarima.get_model_diagnostics()
    assert sarima.is_fitted
    assert "aic" in diag and pd.notna(diag["aic"])
    assert len(diag["params"]) > 0
