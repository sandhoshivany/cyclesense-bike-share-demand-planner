"""Pre-test chronological hyperparameter tuning across 5 dimensions + Phase 3 feature/ensemble optimization."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.preprocessing import split_chronological
from src.evaluation.metrics import _observed_slice, compute_mae, compute_mse, compute_overall_metrics, compute_rmse
from src.features.feature_engineering import FeatureConfig
from src.forecasting.rolling_forecaster import run_rolling_forecast
from src.models.baseline import SeasonalNaiveBaseline
from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.sarima import SarimaForecaster
from src.utils.config import EXPERIMENTS_DIR, FIGURES_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def get_pretest_validation_folds(split_info: Any) -> List[Tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Return two strictly non-overlapping 28-day pre-test chronological validation folds.

    Fold1_OctNov: Train < 2012-10-09 00:00 -> Val 2012-10-09..2012-11-05 (672 grid / 636 obs hrs).
    Fold2_NovDec: Train < 2012-11-06 00:00 -> Val 2012-11-06..2012-12-03 (672 grid / 670 obs hrs).
    Held-out Test (2012-12-04..2012-12-31) remains strictly untouched.
    """
    fold2_start = pd.Timestamp(split_info.val_start)
    fold2_end = pd.Timestamp(split_info.val_end)
    fold1_end = fold2_start - pd.Timedelta(hours=1)
    fold1_start = fold2_start - pd.Timedelta(days=28)
    return [
        ("Fold1_OctNov", fold1_start, fold1_end),
        ("Fold2_NovDec", fold2_start, fold2_end),
    ]


def _analyze_validation_residuals(val_fc: pd.DataFrame, pre_test_df: pd.DataFrame) -> pd.DataFrame:
    """Investigate large validation residuals across peak hours, weekends, holidays, weather, and sudden shifts."""
    obs = _observed_slice(val_fc)
    obs["residual"] = obs["actual_demand"].astype(float) - obs["predicted_demand"].astype(float)
    obs["abs_err"] = obs["residual"].abs()

    wx_ref = pre_test_df[["weathersit", "temp"]].copy()
    wx_ref.index.name = "timestamp"
    obs = obs.merge(wx_ref, left_on="timestamp", right_index=True, how="left")

    # Identify sudden day-to-day demand jumps using strictly observed daily sums
    daily_sum = pre_test_df.groupby(pre_test_df.index.normalize())["cnt"].sum()
    daily_jump = daily_sum.diff().abs()
    jump_thresh = float(daily_sum.std())
    jump_dates = {d.strftime("%Y-%m-%d") for d in daily_jump[daily_jump > jump_thresh].index}

    segments = [
        ("All Validation Hours", obs),
        ("Peak Rush Hours (07-09, 17-19)", obs[obs["hr"].isin([7, 8, 9, 17, 18, 19])]),
        ("Off-Peak Hours", obs[~obs["hr"].isin([7, 8, 9, 17, 18, 19])]),
        ("Weekends (Sat-Sun)", obs[obs["weekday"].isin([0, 6])]),
        ("Weekdays (Mon-Fri)", obs[~obs["weekday"].isin([0, 6])]),
        ("Holidays", obs[obs["holiday"] == 1]),
        ("Non-Holidays", obs[obs["holiday"] == 0]),
        ("Adverse Weather (Post-Hoc >=3)", obs[obs["weathersit"].fillna(1) >= 3]),
        ("Clear/Cloudy Weather (1-2)", obs[obs["weathersit"].fillna(1) < 3]),
        ("Sudden Demand Jump Days (>1 std)", obs[obs["forecast_date"].isin(jump_dates)]),
        ("Fold1_OctNov (incl. Sandy)", obs[obs["forecast_date"] <= "2012-11-05"]),
        ("Fold2_NovDec (Pre-Test 28d)", obs[obs["forecast_date"] >= "2012-11-06"]),
    ]

    rows = []
    for name, grp in segments:
        if grp.empty:
            continue
        yt = grp["actual_demand"].to_numpy(dtype=float)
        yp = grp["predicted_demand"].to_numpy(dtype=float)
        rows.append(
            {
                "segment": name,
                "hours": int(len(grp)),
                "mae": round(compute_mae(yt, yp), 2),
                "rmse": round(compute_rmse(yt, yp), 2),
                "bias_pred_minus_actual": round(float(np.mean(yp - yt)), 2),
                "p95_abs_error": round(float(grp["abs_err"].quantile(0.95)), 2),
            }
        )
    return pd.DataFrame(rows)


def run_hyperparameter_tuning(
    full_df: pd.DataFrame,
    experiments_dir: Path = EXPERIMENTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run controlled 5-dimension tuning and Phase 3 experiments on 2 chronological validation folds (never test)."""
    _, _, _, split_info = split_chronological(full_df)
    pre_test_df = full_df.loc[full_df.index <= split_info.val_end].copy()
    val_folds = get_pretest_validation_folds(split_info)
    val_start, val_end = val_folds[0][1], split_info.val_end

    # Explicit non-overlap verification before any fit
    for fname, vs, ve in val_folds:
        tr_chk = pre_test_df.loc[pre_test_df.index < vs]
        assert not tr_chk.empty and tr_chk.index.max() < vs, f"Fold {fname} training overlaps validation!"
        assert ve < split_info.test_start, f"Fold {fname} overlaps held-out test window!"

    def _base_cfg(**overrides) -> Dict[str, Any]:
        cfg = {
            "estimator_type": "hist_gbm",
            "train_window_days": None,
            "history_window_days": 28,
            "lag_mode": "lag_24",
            "include_rolling": False,
            "include_short_rolling": False,
            "include_momentum": False,
            "include_interactions": False,
            "include_weather": True,
            "max_iter": 100,
            "learning_rate": 0.10,
            "max_depth": 8,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "loss": "squared_error",
            "target_transform": "none",
        }
        cfg.update(overrides)
        return cfg

    experiments = [
        # Dimension A & D: Training history length & rolling vs expanding strategy (with causal D-1 weather persistence)
        _base_cfg(experiment_id="A1_TRAIN_90D", group="A/D. Training Window", train_window_days=90, max_iter=300, learning_rate=0.05, notes="Rolling 90-day training history + causal weather"),
        _base_cfg(experiment_id="A2_TRAIN_180D", group="A/D. Training Window", train_window_days=180, max_iter=300, learning_rate=0.05, notes="Rolling 180-day training history + causal weather"),
        _base_cfg(experiment_id="A3_TRAIN_365D", group="A/D. Training Window", train_window_days=365, max_iter=300, learning_rate=0.05, notes="Rolling 365-day training history + causal weather"),
        _base_cfg(experiment_id="A4_EXPANDING_BASE", group="A/D. Training Window", train_window_days=None, max_iter=300, learning_rate=0.05, notes="Expanding training window + lag_24 + causal weather"),
        # Dimension B: Lag configurations
        _base_cfg(experiment_id="B2_LAG_24_48", group="B. Lag Config", lag_mode="lag_24_48", notes="Calendar + 24h & 48h lags + causal weather"),
        _base_cfg(experiment_id="B3_LAG_24_48_168", group="B. Lag Config", lag_mode="lag_24_48_168", notes="Calendar + 24h, 48h & 168h lags + causal weather"),
        _base_cfg(experiment_id="B4_LAG_24_48_168_336", group="B. Lag Config", lag_mode="lag_24_48_168_336", notes="Calendar + 24h, 48h, 168h & 336h lags + causal weather"),
        # Dimension E & Phase 3: Feature stages, weather ablation, 3h/6h/24h/7d rolling, momentum & seasonal interactions
        _base_cfg(experiment_id="E0_NO_WEATHER_REF", group="E. Feature Stages & Phase 3", include_weather=False, notes="Prior C1_ITER100_LR10 baseline without weather features"),
        _base_cfg(experiment_id="E1_CALENDAR_ONLY", group="E. Feature Stages & Phase 3", lag_mode="none", notes="Calendar + cyclical + causal weather (zero lag/rolling)"),
        _base_cfg(experiment_id="E2_CAL_LAG24_SHORT3_6", group="E. Feature Stages & Phase 3", lag_mode="lag_24", include_short_rolling=True, notes="Calendar + lag_24 + origin-safe 3h/6h EOD rolling + causal weather"),
        _base_cfg(experiment_id="E3_CAL_LAG24_FULL_ROLL", group="E. Feature Stages & Phase 3", lag_mode="lag_24", include_rolling=True, include_short_rolling=True, notes="Calendar + lag_24 + 3h/6h/24h/168h rolling + causal weather"),
        _base_cfg(experiment_id="E4_CAL_LAG24_48_MOMENTUM", group="E. Feature Stages & Phase 3", lag_mode="lag_24_48", include_rolling=True, include_short_rolling=True, include_momentum=True, notes="Lags 24/48 + rolling + demand momentum + causal weather"),
        _base_cfg(experiment_id="E5_CAL_LAG24_INTERACT", group="E. Feature Stages & Phase 3", lag_mode="lag_24", include_interactions=True, notes="Calendar + lag_24 + workingday/peak interactions + causal weather"),
        # Dimension C: HistGradientBoosting hyperparameter grid slices (expanding + lag_24 + causal weather)
        _base_cfg(experiment_id="C1_ITER100_LR10_WX", group="C. HistGBM Hyperparams", max_iter=100, learning_rate=0.10, notes="HistGBM 100 iter, lr=0.10 + causal D-1 weather"),
        _base_cfg(experiment_id="C2_ITER150_LR08_WX", group="C. HistGBM Hyperparams", max_iter=150, learning_rate=0.08, notes="HistGBM 150 iter, lr=0.08 + causal D-1 weather"),
        _base_cfg(experiment_id="C3_ITER200_LR05_WX", group="C. HistGBM Hyperparams", max_iter=200, learning_rate=0.05, notes="HistGBM 200 iter, lr=0.05 + causal D-1 weather"),
        _base_cfg(experiment_id="C4_LEAVES15_LEAF30_L2_5", group="C. HistGBM Hyperparams", max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=5.0, notes="Compact leaves=15, min_leaf=30, l2=5 + causal weather"),
        _base_cfg(experiment_id="C5_LEAVES31_LEAF25_L2_2", group="C. HistGBM Hyperparams", max_iter=120, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=2.0, notes="Regularized 31-leaf, min_leaf=25, l2=2 + causal weather"),
        _base_cfg(experiment_id="C6_LEAVES25_LEAF20_LR08", group="C. HistGBM Hyperparams", max_iter=140, learning_rate=0.08, max_leaf_nodes=25, min_samples_leaf=20, l2_regularization=1.5, notes="Balanced 25-leaf, lr=0.08, l2=1.5 + causal weather"),
        _base_cfg(experiment_id="C7_LEAVES45_LEAF20_LR07", group="C. HistGBM Hyperparams", max_iter=120, learning_rate=0.07, max_leaf_nodes=45, min_samples_leaf=20, l2_regularization=2.0, notes="Expressive 45-leaf, lr=0.07, l2=2.0 + causal weather"),
        # SARIMA controlled Fourier+Weather configs on exact same validation folds
        _base_cfg(experiment_id="SARIMA_K4_FOURIER_WX", group="F. SARIMA", estimator_type="sarima", train_window_days=120, include_weather=True, max_iter=50, learning_rate=0.0, notes="SARIMAX(2,0,1) + K=4 24h Fourier harmonics + workingday rush + causal weather"),
    ]

    records: List[Dict[str, Any]] = []
    cached_forecasts: Dict[str, pd.DataFrame] = {}

    for cfg in experiments:
        t0 = time.perf_counter()
        feat_cfg = FeatureConfig(
            history_window_days=int(cfg["history_window_days"]),
            lag_mode=str(cfg["lag_mode"]),
            include_rolling=bool(cfg["include_rolling"]),
            include_short_rolling=bool(cfg["include_short_rolling"]),
            include_momentum=bool(cfg["include_momentum"]),
            include_interactions=bool(cfg["include_interactions"]),
            include_weather=bool(cfg.get("include_weather", False)),
        )
        fold_fcs: List[pd.DataFrame] = []
        fold_rmses: Dict[str, float] = {}
        fold_maes: Dict[str, float] = {}

        for fname, vs, ve in val_folds:
            tr_fold = pre_test_df.loc[pre_test_df.index < vs].copy()
            hist_fold = pre_test_df.loc[pre_test_df.index <= ve].copy()
            assert tr_fold.index.max() < vs
            assert hist_fold.index.max() <= ve

            if cfg["estimator_type"] == "sarima":
                model = SarimaForecaster(
                    order=(2, 0, 1),
                    seasonal_order=(0, 0, 0, 24),
                    train_history_days=int(cfg["train_window_days"] or 120),
                    include_weather=bool(cfg.get("include_weather", True)),
                    maxiter=int(cfg["max_iter"]),
                )
                model.fit(tr_fold)
            else:
                model = GradientBoostingForecaster(
                    estimator_type=str(cfg["estimator_type"]),
                    feature_config=feat_cfg,
                    max_depth=int(cfg["max_depth"]),
                    max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                    max_iter=int(cfg["max_iter"]),
                    learning_rate=float(cfg["learning_rate"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    l2_regularization=float(cfg["l2_regularization"]),
                    loss=str(cfg["loss"]),
                    target_transform=str(cfg["target_transform"]),
                    train_window_days=cfg["train_window_days"],
                )
                model.fit(tr_fold, compute_artifacts=False)
            val_fc, _ = run_rolling_forecast(model, hist_fold, eval_start=vs, eval_end=ve, enforce_origin_masking=True)
            fold_fcs.append(val_fc)
            fm = compute_overall_metrics(val_fc)
            fold_rmses[fname] = float(fm["rmse"])
            fold_maes[fname] = float(fm["mae"])

        pooled_fc = pd.concat(fold_fcs, ignore_index=True)
        cached_forecasts[cfg["experiment_id"]] = pooled_fc
        metrics = compute_overall_metrics(pooled_fc)
        total_runtime = float(time.perf_counter() - t0)

        win_lbl = f"{cfg['train_window_days']}d" if cfg["train_window_days"] is not None else "expanding"
        records.append(
            {
                "experiment_id": cfg["experiment_id"],
                "group": cfg["group"],
                "estimator_type": cfg["estimator_type"],
                "train_window_days": cfg["train_window_days"],
                "history_window_days": int(cfg["history_window_days"]),
                "lag_mode": cfg["lag_mode"],
                "include_rolling": bool(cfg["include_rolling"]),
                "include_short_rolling": bool(cfg["include_short_rolling"]),
                "include_momentum": bool(cfg["include_momentum"]),
                "include_interactions": bool(cfg["include_interactions"]),
                "include_weather": bool(cfg.get("include_weather", False)),
                "max_depth": int(cfg["max_depth"]),
                "max_leaf_nodes": int(cfg["max_leaf_nodes"]),
                "min_samples_leaf": int(cfg["min_samples_leaf"]),
                "l2_regularization": float(cfg["l2_regularization"]),
                "max_iter": int(cfg["max_iter"]),
                "learning_rate": float(cfg["learning_rate"]),
                "parameters": (
                    f"{cfg['estimator_type']} | train={win_lbl} | lags={cfg['lag_mode']} | "
                    f"wx={cfg.get('include_weather', False)} | roll={cfg['include_rolling']} | "
                    f"short3_6={cfg['include_short_rolling']} | mom={cfg['include_momentum']} | "
                    f"inter={cfg['include_interactions']} | iter={cfg['max_iter']}, lr={cfg['learning_rate']}, "
                    f"leaves={cfg['max_leaf_nodes']}, min_leaf={cfg['min_samples_leaf']}, l2={cfg['l2_regularization']}"
                ),
                "fold1_val_mae": fold_maes["Fold1_OctNov"],
                "fold1_val_rmse": fold_rmses["Fold1_OctNov"],
                "fold2_val_mae": fold_maes["Fold2_NovDec"],
                "fold2_val_rmse": fold_rmses["Fold2_NovDec"],
                "val_mae": metrics["mae"],
                "val_mse": metrics["mse"],
                "val_rmse": metrics["rmse"],
                "val_bias": metrics["bias"],
                "runtime_sec": total_runtime,
                "observations": cfg["notes"],
            }
        )
        logger.info(
            "%s -> val_MAE=%.2f, val_MSE=%.1f, val_RMSE=%.2f (F1=%.2f, F2=%.2f) (%.2fs)",
            cfg["experiment_id"],
            metrics["mae"],
            metrics["mse"],
            metrics["rmse"],
            fold_rmses["Fold1_OctNov"],
            fold_rmses["Fold2_NovDec"],
            total_runtime,
        )

    # Evaluate Seasonal Naive across exact same folds and test Weighted Ensemble (HistGBM + Seasonal Naive)
    base_fcs: Dict[str, pd.DataFrame] = {}
    for bmodel_cls, bkey in [(SeasonalNaiveBaseline, "seasonal_naive")]:
        t0 = time.perf_counter()
        bfolds, frmses, fmaes = [], {}, {}
        for fname, vs, ve in val_folds:
            tr_fold = pre_test_df.loc[pre_test_df.index < vs].copy()
            hist_fold = pre_test_df.loc[pre_test_df.index <= ve].copy()
            bm = bmodel_cls().fit(tr_fold)
            fc, _ = run_rolling_forecast(bm, hist_fold, eval_start=vs, eval_end=ve, enforce_origin_masking=True)
            bfolds.append(fc)
            fm = compute_overall_metrics(fc)
            frmses[fname], fmaes[fname] = float(fm["rmse"]), float(fm["mae"])
        pooled_b = pd.concat(bfolds, ignore_index=True)
        base_fcs[bkey] = pooled_b
        bm_metrics = compute_overall_metrics(pooled_b)
        records.append(
            {
                "experiment_id": f"BASE_{bkey.upper()}",
                "group": "G. Baselines",
                "estimator_type": bkey,
                "train_window_days": None,
                "history_window_days": 28,
                "lag_mode": "lag_168",
                "include_rolling": False,
                "include_short_rolling": False,
                "include_momentum": False,
                "include_interactions": False,
                "include_weather": False,
                "max_depth": 0,
                "max_leaf_nodes": 0,
                "min_samples_leaf": 0,
                "l2_regularization": 0.0,
                "max_iter": 0,
                "learning_rate": 0.0,
                "parameters": f"{bkey} (no ML hyperparameters)",
                "fold1_val_mae": fmaes["Fold1_OctNov"],
                "fold1_val_rmse": frmses["Fold1_OctNov"],
                "fold2_val_mae": fmaes["Fold2_NovDec"],
                "fold2_val_rmse": frmses["Fold2_NovDec"],
                "val_mae": bm_metrics["mae"],
                "val_mse": bm_metrics["mse"],
                "val_rmse": bm_metrics["rmse"],
                "val_bias": bm_metrics["bias"],
                "runtime_sec": float(time.perf_counter() - t0),
                "observations": "Baseline comparator on identical 2-fold validation windows",
            }
        )

    pre_sort = pd.DataFrame(records).sort_values(["val_rmse", "val_mae"]).reset_index(drop=True)
    best_hgbm_id = pre_sort[pre_sort["estimator_type"] == "hist_gbm"].iloc[0]["experiment_id"]
    best_hgbm_fc = cached_forecasts[best_hgbm_id].sort_values("timestamp").reset_index(drop=True)
    snaive_fc = base_fcs["seasonal_naive"].sort_values("timestamp").reset_index(drop=True)

    # Residual error analysis for best HistGradientBoosting on validation
    experiments_dir = Path(experiments_dir)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    res_analysis_df = _analyze_validation_residuals(best_hgbm_fc, pre_test_df)
    res_analysis_df.to_csv(experiments_dir / "validation_residual_analysis.csv", index=False)

    # Weighted Ensemble benchmark: w * HistGBM + (1-w) * SeasonalNaive
    assert (best_hgbm_fc["timestamp"] == snaive_fc["timestamp"]).all()
    best_ens_weight = 1.0
    best_ens_rmse = float(pre_sort[pre_sort["experiment_id"] == best_hgbm_id].iloc[0]["val_rmse"])
    for w in (0.95, 0.90, 0.85, 0.80, 0.70):
        ens_fc = best_hgbm_fc.copy()
        ens_fc["predicted_demand"] = w * best_hgbm_fc["predicted_demand"] + (1.0 - w) * snaive_fc["predicted_demand"]
        em = compute_overall_metrics(ens_fc)
        f1_em = compute_overall_metrics(ens_fc[ens_fc["forecast_date"] <= "2012-11-05"])
        f2_em = compute_overall_metrics(ens_fc[ens_fc["forecast_date"] >= "2012-11-06"])
        records.append(
            {
                "experiment_id": f"ENS_HGBM_{int(w*100)}_SNAIVE_{int(round((1-w)*100))}",
                "group": "H. Weighted Ensemble",
                "estimator_type": "weighted_ensemble",
                "train_window_days": None,
                "history_window_days": 28,
                "lag_mode": "ensemble",
                "include_rolling": False,
                "include_short_rolling": False,
                "include_momentum": False,
                "include_interactions": False,
                "include_weather": False,
                "max_depth": 0,
                "max_leaf_nodes": 0,
                "min_samples_leaf": 0,
                "l2_regularization": 0.0,
                "max_iter": 0,
                "learning_rate": 0.0,
                "parameters": f"{w:.2f}*{best_hgbm_id} + {1-w:.2f}*SeasonalNaive",
                "fold1_val_mae": float(f1_em["mae"]),
                "fold1_val_rmse": float(f1_em["rmse"]),
                "fold2_val_mae": float(f2_em["mae"]),
                "fold2_val_rmse": float(f2_em["rmse"]),
                "val_mae": float(em["mae"]),
                "val_mse": float(em["mse"]),
                "val_rmse": float(em["rmse"]),
                "val_bias": float(em["bias"]),
                "runtime_sec": 0.01,
                "observations": "Validation-only weighted ensemble check (retained ONLY if beats standalone HistGBM)",
            }
        )
        if float(em["rmse"]) < best_ens_rmse:
            best_ens_rmse = float(em["rmse"])
            best_ens_weight = float(w)

    results_df = pd.DataFrame(records).sort_values(["val_rmse", "val_mae"]).reset_index(drop=True)
    results_df.to_csv(experiments_dir / "tuning_results.csv", index=False)

    gbm_rows = results_df[results_df["estimator_type"] == "hist_gbm"]
    sarima_rows = results_df[results_df["estimator_type"] == "sarima"]
    best_row = gbm_rows.iloc[0].to_dict()
    best_sarima_row = sarima_rows.iloc[0].to_dict()

    best_config = {
        "best_experiment_id": best_row["experiment_id"],
        "selection_metric": "val_rmse",
        "validation_folds": ["2012-10-09 to 2012-11-05 (Fold1)", "2012-11-06 to 2012-12-03 (Fold2)"],
        "estimator_type": best_row["estimator_type"],
        "train_window_days": None if pd.isna(best_row["train_window_days"]) else int(best_row["train_window_days"]),
        "history_window_days": int(best_row["history_window_days"]),
        "lag_mode": best_row["lag_mode"],
        "include_rolling": bool(best_row["include_rolling"]),
        "include_short_rolling": bool(best_row["include_short_rolling"]),
        "include_momentum": bool(best_row["include_momentum"]),
        "include_interactions": bool(best_row["include_interactions"]),
        "include_weather": bool(best_row.get("include_weather", False)),
        "max_depth": int(best_row["max_depth"]),
        "max_leaf_nodes": int(best_row["max_leaf_nodes"]),
        "min_samples_leaf": int(best_row["min_samples_leaf"]),
        "l2_regularization": float(best_row["l2_regularization"]),
        "max_iter": int(best_row["max_iter"]),
        "learning_rate": float(best_row["learning_rate"]),
        "val_mae": float(best_row["val_mae"]),
        "val_mse": float(best_row["val_mse"]),
        "val_rmse": float(best_row["val_rmse"]),
        "weighted_ensemble_retained": False,
        "weighted_ensemble_selected_for_production": False,
        "weighted_ensemble_hgbm_weight": float(best_ens_weight),
        "sarima_best_config": {
            "best_experiment_id": best_sarima_row["experiment_id"],
            "train_window_days": None if pd.isna(best_sarima_row["train_window_days"]) else int(best_sarima_row["train_window_days"]),
            "include_weather": bool(best_sarima_row.get("include_weather", True)),
            "val_mae": float(best_sarima_row["val_mae"]),
            "val_mse": float(best_sarima_row["val_mse"]),
            "val_rmse": float(best_sarima_row["val_rmse"]),
        },
        "validation_period": f"{val_start.date()} to {val_end.date()} (2x28d chronological folds)",
        "rationale": (
            f"Selected standalone {best_row['experiment_id']} for HistGradientBoosting by 2-fold validation RMSE "
            f"({best_row['val_rmse']:.2f}, MSE={best_row['val_mse']:.1f}, MAE={best_row['val_mae']:.2f}) and "
            f"{best_sarima_row['experiment_id']} for SARIMA (val RMSE={best_sarima_row['val_rmse']:.2f}, "
            f"MSE={best_sarima_row['val_mse']:.1f}, MAE={best_sarima_row['val_mae']:.2f}); weighted "
            f"HistGBM+SeasonalNaive ensemble (val RMSE={best_ens_rmse:.2f}) was retained strictly as a "
            f"validation benchmark experiment and not promoted to production in favor of standalone {best_row['experiment_id']}."
        ),
    }
    with open(experiments_dir / "best_tuning_config.json", "w", encoding="utf-8") as f:
        json.dump(best_config, f, indent=2)

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8.0))
    plot_df = results_df.sort_values("val_rmse", ascending=True).head(20)
    colors = ["#14B8A6" if eid in {best_config["best_experiment_id"], best_sarima_row["experiment_id"]} else "#334155" for eid in plot_df["experiment_id"]]
    ax.barh(plot_df["experiment_id"], plot_df["val_rmse"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("2-Fold Validation RMSE (Hourly Rentals, Lower is Better)")
    ax.set_title("Top 20 Stage 1 Tuning & Optimization Experiments (Pre-Test Only)")
    for idx, val in enumerate(plot_df["val_rmse"]):
        ax.text(val + 0.5, idx, f"{val:.2f}", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "tuning_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return results_df, best_config
