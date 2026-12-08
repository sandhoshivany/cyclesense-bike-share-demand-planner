"""Comprehensive Phase 8 automated audit tests for leakage, lag alignment, rolling parity, and reproducibility."""

import json
import numpy as np
import pandas as pd

from src.data.loader import load_raw_data
from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.features.feature_engineering import FeatureConfig, build_features
from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.model_registry import create_model, load_saved_model
from src.monitoring.performance_monitor import compute_validation_forecasts_for_intervals
from src.utils.config import (
    EXPERIMENTS_DIR,
    FORECASTS_DIR,
    METRICS_DIR,
    REALIZED_WEATHER_COLUMNS,
    RESULTS_DIR,
    TARGET_COLUMN,
)


def test_lag_alignment_resilient_to_gapped_index():
    """AUDIT-02: lag_24/48/72/168 must align to exact timestamps even when input index has missing hours."""
    raw_df = load_raw_data(download_if_missing=False).head(600)
    full_df = load_and_prepare_data(save_processed=False)
    sample = full_df.iloc[:600].copy()

    # Drop an interior timestamp (simulating un-reindexed gapped input)
    dropped_ts = sample.index[350]
    gapped = sample.drop(index=[dropped_ts])
    probe_ts = dropped_ts + pd.Timedelta(hours=24)

    cfg = FeatureConfig(history_window_days=28, lag_mode="multi_lag", include_rolling=False)
    X_gap, _ = build_features(gapped, config=cfg)

    # lag_24 at probe_ts corresponds to dropped_ts (missing in gapped -> NaN, NOT wrong shifted hour!)
    assert np.isnan(X_gap.loc[probe_ts, "lag_24"])
    # lag_48 corresponds to probe_ts - 48h, which IS present
    expected_48 = sample.loc[probe_ts - pd.Timedelta(hours=48), "cnt_causal_filled"]
    assert np.isclose(X_gap.loc[probe_ts, "lag_48"], expected_48)


def test_24h_forecast_simulation_no_intraday_hour1_to_hour2_leakage():
    """Predicting all 24h at D-1 23:00 must never use realized target/weather from hour 00:00 of day D."""
    full_df = load_and_prepare_data(save_processed=False)
    target_day = pd.Timestamp("2012-12-11")
    origin = target_day - pd.Timedelta(hours=1)
    masked = mask_future_observations(full_df, origin)

    corrupted = full_df.copy()
    # Corrupt day D's early morning hours (00:00..05:00) and realized weather on day D
    intraday_mask = (corrupted.index >= target_day) & (corrupted.index <= target_day + pd.Timedelta(hours=5))
    corrupted.loc[intraday_mask, TARGET_COLUMN] = 999999.0
    corrupted.loc[intraday_mask, "cnt_causal_filled"] = 999999.0
    for wx in REALIZED_WEATHER_COLUMNS:
        corrupted.loc[corrupted.index > origin, wx] = 99.0

    for mkey in ["hist_gradient_boosting", "sarima", "seasonal_naive"]:
        model = load_saved_model(mkey)
        p_clean = model.predict_day(masked, target_day)["predicted_demand"].to_numpy()
        p_corr = model.predict_day(corrupted, target_day)["predicted_demand"].to_numpy()
        assert np.allclose(p_clean, p_corr), f"Intraday/weather leakage detected in {mkey}"


def test_rolling_window_168_excludes_target_day_observations():
    """Verify rolling_mean_168 and rolling_mean_24 strictly use observations <= D-1 23:00."""
    full_df = load_and_prepare_data(save_processed=False)
    target_day = pd.Timestamp("2012-11-20")
    origin = target_day - pd.Timedelta(hours=1)
    cfg = FeatureConfig(history_window_days=28, lag_mode="multi_lag", include_rolling=True, include_interactions=True)

    X_clean, _ = build_features(full_df, config=cfg, forecast_origin=origin)
    mut = full_df.copy()
    mut.loc[mut.index > origin, "cnt_causal_filled"] = 0.0
    X_mut, _ = build_features(mut, config=cfg, forecast_origin=origin)

    day_rows = (X_clean.index >= target_day) & (X_clean.index <= target_day + pd.Timedelta(hours=23))
    assert np.allclose(X_clean.loc[day_rows].to_numpy(dtype=float), X_mut.loc[day_rows].to_numpy(dtype=float), equal_nan=True)


def test_consistent_observed_evaluation_timestamps_across_all_models():
    """All 3 models must be evaluated over identical 670 observed test timestamps (excluding 2 missing gaps)."""
    test_fcs = pd.read_parquet(FORECASTS_DIR / "test_forecasts.parquet")
    ts_sets = {}
    for mkey, grp in test_fcs.groupby("model_key"):
        obs = grp.dropna(subset=["actual_demand"])
        if "is_observed" in obs.columns:
            obs = obs[obs["is_observed"].astype(bool)]
        assert len(obs) == 670
        ts_sets[mkey] = set(obs["timestamp"].tolist())

    keys = list(ts_sets.keys())
    assert len(keys) == 3
    for k in keys[1:]:
        assert ts_sets[k] == ts_sets[keys[0]]


def test_reproducibility_and_serialization_inference_parity(tmp_path):
    """Freshly fitted models match serialized .joblib exactly on same platform and closely across OSes."""
    import joblib

    full_df = load_and_prepare_data(save_processed=False)
    _, _, _, split_info = split_chronological(full_df)
    pre_test_df = full_df.loc[full_df.index <= split_info.val_end].copy()
    target_day = pd.Timestamp("2012-12-11")
    masked = mask_future_observations(full_df, target_day - pd.Timedelta(hours=1))

    # 1) Saved model serialization parity against saved experiment_configuration.json
    with open(EXPERIMENTS_DIR / "experiment_configuration.json", "r", encoding="utf-8") as f:
        saved_exp = json.load(f)["selected_tuning_config"]
    saved_fcfg = FeatureConfig(
        history_window_days=int(saved_exp["history_window_days"]),
        lag_mode=str(saved_exp["lag_mode"]),
        include_rolling=bool(saved_exp["include_rolling"]),
        include_short_rolling=bool(saved_exp.get("include_short_rolling", False)),
        include_momentum=bool(saved_exp.get("include_momentum", False)),
        include_interactions=bool(saved_exp.get("include_interactions", False)),
        include_weather=bool(saved_exp.get("include_weather", False)),
    )
    m_saved_ref = create_model(
        "hist_gradient_boosting",
        feature_config=saved_fcfg,
        max_depth=int(saved_exp["max_depth"]),
        max_leaf_nodes=int(saved_exp.get("max_leaf_nodes", 31)),
        max_iter=int(saved_exp["max_iter"]),
        learning_rate=float(saved_exp["learning_rate"]),
        min_samples_leaf=int(saved_exp.get("min_samples_leaf", 20)),
        l2_regularization=float(saved_exp.get("l2_regularization", 1.0)),
    ).fit(pre_test_df, compute_artifacts=False)
    roundtrip_path = tmp_path / "m_roundtrip.joblib"
    joblib.dump(m_saved_ref, roundtrip_path)
    m_roundtrip = joblib.load(roundtrip_path)
    ref_preds = m_saved_ref.predict_day(masked, target_day)["predicted_demand"].to_numpy()
    rt_preds = m_roundtrip.predict_day(masked, target_day)["predicted_demand"].to_numpy()
    assert np.allclose(ref_preds, rt_preds, atol=1e-9)

    # Cross-platform check against disk artifact (allows minor Windows vs Linux OpenMP bin tie differences)
    m_disk = load_saved_model("hist_gradient_boosting")
    disk_preds = m_disk.predict_day(masked, target_day)["predicted_demand"].to_numpy()
    assert float(np.corrcoef(ref_preds, disk_preds)[0, 1]) > 0.995
    assert float(np.mean(np.abs(ref_preds - disk_preds))) < 10.0

    # 2) Seed reproducibility across two fresh fits using tuned best_tuning_config.json
    with open(EXPERIMENTS_DIR / "best_tuning_config.json", "r", encoding="utf-8") as f:
        best_cfg = json.load(f)
    tuned_fcfg = FeatureConfig(
        history_window_days=int(best_cfg["history_window_days"]),
        lag_mode=str(best_cfg["lag_mode"]),
        include_rolling=bool(best_cfg["include_rolling"]),
        include_short_rolling=bool(best_cfg.get("include_short_rolling", False)),
        include_momentum=bool(best_cfg.get("include_momentum", False)),
        include_interactions=bool(best_cfg.get("include_interactions", False)),
        include_weather=bool(best_cfg.get("include_weather", False)),
    )
    kw = dict(
        feature_config=tuned_fcfg,
        max_depth=int(best_cfg["max_depth"]),
        max_leaf_nodes=int(best_cfg.get("max_leaf_nodes", 31)),
        max_iter=int(best_cfg["max_iter"]),
        learning_rate=float(best_cfg["learning_rate"]),
        min_samples_leaf=int(best_cfg.get("min_samples_leaf", 20)),
        l2_regularization=float(best_cfg.get("l2_regularization", 1.0)),
    )
    m_a = create_model("hist_gradient_boosting", **kw).fit(pre_test_df, compute_artifacts=False)
    m_b = create_model("hist_gradient_boosting", **kw).fit(pre_test_df, compute_artifacts=False)
    assert np.allclose(
        m_a.predict_day(masked, target_day)["predicted_demand"].to_numpy(),
        m_b.predict_day(masked, target_day)["predicted_demand"].to_numpy(),
        atol=1e-9,
    )


def test_origin_safe_3h_and_6h_rolling_features():
    """rolling_mean_3h and rolling_mean_6h must equal D-1 21..23 / 18..23 means with zero day-D leakage."""
    full_df = load_and_prepare_data(save_processed=False)
    target_day = pd.Timestamp("2012-11-20")
    origin = target_day - pd.Timedelta(hours=1)
    cfg = FeatureConfig(
        history_window_days=28,
        lag_mode="lag_24_48",
        include_rolling=True,
        include_short_rolling=True,
        include_momentum=True,
        include_interactions=True,
    )
    X_clean, _ = build_features(full_df, config=cfg, forecast_origin=origin)

    expected_3h = full_df.loc["2012-11-19 21:00:00":"2012-11-19 23:00:00", "cnt_causal_filled"].mean()
    expected_6h = full_df.loc["2012-11-19 18:00:00":"2012-11-19 23:00:00", "cnt_causal_filled"].mean()
    day_slice = X_clean.loc["2012-11-20 00:00:00":"2012-11-20 23:00:00"]
    assert np.allclose(day_slice["rolling_mean_3h"], expected_3h)
    assert np.allclose(day_slice["rolling_mean_6h"], expected_6h)

    # Corrupt day D actuals -> 3h/6h/momentum must stay bit-for-bit identical
    mut = full_df.copy()
    mut.loc[mut.index > origin, "cnt_causal_filled"] = 999999.0
    X_mut, _ = build_features(mut, config=cfg, forecast_origin=origin)
    assert np.allclose(
        day_slice.to_numpy(dtype=float),
        X_mut.loc["2012-11-20 00:00:00":"2012-11-20 23:00:00"].to_numpy(dtype=float),
    )


def test_training_window_days_and_non_overlapping_folds():
    """Verify rolling 90d/180d/365d training windows and strictly non-overlapping validation fold boundaries."""
    from src.evaluation.tuning import get_pretest_validation_folds
    from src.models._tabular_common import prepare_tabular_training_data

    full_df = load_and_prepare_data(save_processed=False)
    train_df, _, test_df, split_info = split_chronological(full_df)
    folds = get_pretest_validation_folds(split_info)
    for fname, vs, ve in folds:
        tr_sub = full_df.loc[full_df.index < vs]
        assert tr_sub.index.max() < vs, f"{fname} training overlaps validation start"
        assert ve < split_info.test_start, f"{fname} overlaps test window"

    assert len(test_df) == 672
    assert int(test_df["cnt"].notna().sum()) == 670

    X_90, _, _, _ = prepare_tabular_training_data(train_df, FeatureConfig(lag_mode="lag_24", include_rolling=False), train_window_days=90)
    assert X_90.index.min() > train_df.index.max() - pd.Timedelta(days=90)
    assert len(X_90) <= 90 * 24


def test_stage1_tuning_and_residual_analysis_artifacts():
    tuning_csv = EXPERIMENTS_DIR / "tuning_results.csv"
    residual_csv = EXPERIMENTS_DIR / "validation_residual_analysis.csv"
    assert tuning_csv.exists()
    assert residual_csv.exists()
    tdf = pd.read_csv(tuning_csv)
    assert len(tdf) >= 25
    assert {"A/D. Training Window", "B. Lag Config", "C. HistGBM Hyperparams", "E. Feature Stages & Phase 3", "H. Weighted Ensemble"}.issubset(set(tdf["group"].unique()))


def test_deployed_interval_calibration_uses_out_of_sample_validation_residuals():
    """AUDIT-01: compute_validation_forecasts_for_intervals must return out-of-sample Val residuals, not Train+Val in-sample."""
    full_df = load_and_prepare_data(save_processed=False)
    _, _, _, split_info = split_chronological(full_df)
    hgbm = load_saved_model("hist_gradient_boosting")
    val_obs = compute_validation_forecasts_for_intervals(full_df, hgbm, split_info)
    oos_parquet = pd.read_parquet(FORECASTS_DIR / "validation_forecasts.parquet")
    oos_hgbm = oos_parquet[
        (oos_parquet["model_key"] == "hist_gradient_boosting") & oos_parquet["actual_demand"].notna()
    ]
    assert len(val_obs) == len(oos_hgbm)
    assert np.allclose(
        val_obs.sort_values("timestamp")["predicted_demand"].to_numpy(),
        oos_hgbm.sort_values("timestamp")["predicted_demand"].to_numpy(),
    )


def test_all_phase9_deliverables_exist():
    expected_files = [
        RESULTS_DIR / "reports" / "training_pipeline_audit.md",
        RESULTS_DIR / "reports" / "training_pipeline_audit.json",
        METRICS_DIR / "validation_leaderboard.csv",
        EXPERIMENTS_DIR / "experiment_configuration.json",
        RESULTS_DIR / "reports" / "final_evaluation_report.md",
    ]
    for p in expected_files:
        assert p.exists(), f"Missing Phase 9 deliverable: {p}"
