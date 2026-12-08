"""Metrics calculation and model selection policy tests."""

import numpy as np
import pandas as pd

from src.evaluation.comparison import select_best_model
from src.evaluation.metrics import compute_mae, compute_overall_metrics, compute_rmse


def test_mae_and_rmse_exact_values():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 34.0])
    # abs errors: 2, 2, 4 -> mean = 8/3
    assert np.isclose(compute_mae(y_true, y_pred), 8.0 / 3.0)
    # sq errors: 4, 4, 16 -> mean = 8 -> sqrt(8)
    assert np.isclose(compute_rmse(y_true, y_pred), np.sqrt(8.0))


def test_overall_metrics_ignores_unobserved_nan_actuals():
    df = pd.DataFrame(
        {
            "forecast_date": ["2012-12-04", "2012-12-04", "2012-12-04"],
            "predicted_demand": [100.0, 200.0, 50.0],
            "actual_demand": [110.0, 190.0, np.nan],
            "is_observed": [True, True, False],
        }
    )
    res = compute_overall_metrics(df)
    assert res["evaluated_hours"] == 2
    assert np.isclose(res["mae"], 10.0)


def test_dynamic_model_selection_policy():
    comp = pd.DataFrame(
        [
            {"model_key": "hist_gradient_boosting", "model_name": "HistGBM", "mae": 48.0, "rmse": 80.0, "total_runtime_sec": 4.0},
            {"model_key": "sarima", "model_name": "SARIMA", "mae": 57.0, "rmse": 92.0, "total_runtime_sec": 20.0},
            {"model_key": "seasonal_naive", "model_name": "Baseline", "mae": 63.0, "rmse": 110.0, "total_runtime_sec": 0.3},
        ]
    )
    sel = select_best_model(comp)
    assert sel["selected_model_key"] == "hist_gradient_boosting"
