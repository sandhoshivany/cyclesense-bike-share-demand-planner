"""Pre-test Validation Leaderboard, strict Validation-RMSE selection, and 28-day Test Evaluation."""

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
from src.evaluation.metrics import (
    _observed_slice,
    compute_daily_metrics,
    compute_hourly_metrics,
    compute_mae,
    compute_mse,
    compute_overall_metrics,
    compute_rmse,
    compute_segment_metrics,
)
from src.evaluation.tuning import get_pretest_validation_folds
from src.features.feature_engineering import FeatureConfig
from src.forecasting.rolling_forecaster import run_rolling_forecast
from src.models.baseline import SeasonalNaiveBaseline
from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.model_registry import save_model
from src.models.sarima import SarimaForecaster
from src.monitoring.performance_monitor import evaluate_test_interval_coverage
from src.utils.config import (
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    FORECASTS_DIR,
    MAX_ALLOWED_CPU_RUNTIME_SEC,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    WEEKDAY_MAP,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# Predefined informational rubric scores across the 3 compared models (no longer overrides Validation RMSE selection)
SIMPLICITY_EXPLAINABILITY_SCORES = {
    "seasonal_naive": 1.00,
    "hist_gradient_boosting": 0.85,
    "sarima": 0.65,
}


def select_best_model(comparison_df: pd.DataFrame) -> Dict[str, Any]:
    """Select the production model strictly by lowest Validation RMSE (within CPU budget).

    When ``val_rmse`` is present (standard pipeline), the winner is chosen strictly on
    pre-test validation RMSE before accessing the held-out test set. Falls back to
    ``rmse`` only for standalone unit-test frames lacking ``val_rmse``.
    """
    rt_col = "val_total_runtime_sec" if "val_total_runtime_sec" in comparison_df.columns else "total_runtime_sec"
    eligible = comparison_df[comparison_df[rt_col] < MAX_ALLOWED_CPU_RUNTIME_SEC].copy()
    if eligible.empty:
        eligible = comparison_df.copy()

    criterion_col = "val_rmse" if "val_rmse" in eligible.columns else "rmse"
    eligible = eligible.sort_values([criterion_col, rt_col], ascending=[True, True]).reset_index(drop=True)
    winner = eligible.iloc[0]

    candidates_out = []
    for _, row in eligible.iterrows():
        candidates_out.append(
            {
                "model_key": str(row["model_key"]),
                "model_name": str(row["model_name"]),
                "val_rmse": float(row[criterion_col]),
                "val_mse": float(row.get("val_mse", row.get("mse", float(row[criterion_col]) ** 2))),
                "val_mae": float(row.get("val_mae", row.get("mae", 0.0))),
                "runtime_sec": float(row[rt_col]),
                "simplicity_rubric": float(SIMPLICITY_EXPLAINABILITY_SCORES.get(str(row["model_key"]), 0.5)),
            }
        )

    return {
        "selection_criterion": criterion_col,
        "selected_model_key": str(winner["model_key"]),
        "selected_model_name": str(winner["model_name"]),
        "val_rmse": float(winner[criterion_col]),
        "val_mse": float(winner.get("val_mse", winner.get("mse", float(winner[criterion_col]) ** 2))),
        "val_mae": float(winner.get("val_mae", winner.get("mae", 0.0))),
        "mae": float(winner.get("test_mae", winner.get("mae", 0.0))),
        "mse": float(winner.get("test_mse", winner.get("mse", 0.0))),
        "rmse": float(winner.get("test_rmse", winner.get("rmse", 0.0))),
        "total_runtime_sec": float(winner[rt_col]),
        "simplicity_rubric_scores": SIMPLICITY_EXPLAINABILITY_SCORES,
        "scored_candidates": candidates_out,
        "rationale": (
            f"Selected {winner['model_name']} strictly by lowest pre-test {criterion_col} "
            f"({float(winner[criterion_col]):.2f}), frozen prior to evaluating the held-out 28-day test set."
        ),
    }


def _build_candidate_models(best_tuning_config: Dict[str, Any]) -> List[Any]:
    """Instantiate strictly the 3 compared models using validation-selected hyperparameters."""
    tuned_feat_cfg = FeatureConfig(
        history_window_days=int(best_tuning_config.get("history_window_days", 28)),
        lag_mode=str(best_tuning_config.get("lag_mode", "lag_24")),
        include_rolling=bool(best_tuning_config.get("include_rolling", False)),
        include_short_rolling=bool(best_tuning_config.get("include_short_rolling", False)),
        include_momentum=bool(best_tuning_config.get("include_momentum", False)),
        include_interactions=bool(best_tuning_config.get("include_interactions", False)),
        include_weather=bool(best_tuning_config.get("include_weather", True)),
    )
    sarima_cfg = best_tuning_config.get("sarima_best_config", {})
    return [
        SeasonalNaiveBaseline(),
        GradientBoostingForecaster(
            estimator_type="hist_gbm",
            feature_config=tuned_feat_cfg,
            max_depth=int(best_tuning_config.get("max_depth", 8)),
            max_leaf_nodes=int(best_tuning_config.get("max_leaf_nodes", 31)),
            max_iter=int(best_tuning_config.get("max_iter", 100)),
            learning_rate=float(best_tuning_config.get("learning_rate", 0.10)),
            min_samples_leaf=int(best_tuning_config.get("min_samples_leaf", 20)),
            l2_regularization=float(best_tuning_config.get("l2_regularization", 1.0)),
            loss=str(best_tuning_config.get("loss", "squared_error")),
            target_transform=str(best_tuning_config.get("target_transform", "none")),
            train_window_days=best_tuning_config.get("train_window_days"),
        ),
        SarimaForecaster(
            order=(2, 0, 1),
            seasonal_order=(0, 0, 0, 24),
            train_history_days=int(sarima_cfg.get("train_window_days") or 120),
            include_weather=bool(sarima_cfg.get("include_weather", True)),
            maxiter=50,
        ),
    ]


def _compute_bias_and_unusual_diagnostics(
    all_forecasts_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Investigate forecast bias (especially HistGBM positive bias) and unusual-day/holiday performance."""
    obs = _observed_slice(all_forecasts_df)
    obs["signed_bias"] = obs["predicted_demand"].astype(float) - obs["actual_demand"].astype(float)
    obs["abs_error"] = obs["signed_bias"].abs()

    # Merge post-hoc observed weather strictly for evaluation diagnostics (never used in model inputs!)
    wx_ref = full_df[["weathersit", "temp"]].copy()
    wx_ref.index.name = "timestamp"
    obs = obs.merge(wx_ref, left_on="timestamp", right_index=True, how="left")
    obs["is_weekend"] = obs["weekday"].isin([0, 6])
    obs["dec_half"] = np.where(obs["forecast_date"] <= "2012-12-17", "Early Test (Dec 4-17)", "Late Test (Dec 18-31)")
    obs["wx_group"] = np.where(obs["weathersit"].fillna(1) >= 3, "Adverse Weather (Rain/Snow >=3)", "Mild/Clear Weather (1-2)")

    bias_rows: List[Dict[str, Any]] = []
    for mkey, grp in obs.groupby("model_key"):
        groups = [
            ("Overall", "All Test Hours (670 obs)", grp),
            ("Schedule", "Weekdays (Mon-Fri)", grp[~grp["is_weekend"]]),
            ("Schedule", "Weekends (Sat-Sun)", grp[grp["is_weekend"]]),
            ("Period", "Early Test (Dec 4-17)", grp[grp["dec_half"] == "Early Test (Dec 4-17)"]),
            ("Period", "Late Test (Dec 18-31)", grp[grp["dec_half"] == "Late Test (Dec 18-31)"]),
            ("Holiday", "Public Holiday (Dec 25)", grp[grp["holiday"] == 1]),
            ("Holiday", "Non-Holiday Days", grp[grp["holiday"] == 0]),
            ("Weather (Post-Hoc)", "Adverse Weather Hours (Rain/Snow)", grp[grp["weathersit"].fillna(1) >= 3]),
            ("Weather (Post-Hoc)", "Clear / Cloudy Hours (1-2)", grp[grp["weathersit"].fillna(1) < 3]),
        ]
        # Hour-of-day blocks
        for label, hr_mask in [
            ("Night (00-05)", grp["hr"].between(0, 5)),
            ("Morning Rush (06-10)", grp["hr"].between(6, 10)),
            ("Midday (11-15)", grp["hr"].between(11, 15)),
            ("Evening Rush (16-20)", grp["hr"].between(16, 20)),
            ("Late Evening (21-23)", grp["hr"].between(21, 23)),
        ]:
            groups.append(("Hour Window", label, grp[hr_mask]))
        # Day of week breakdown
        for wd in range(7):
            groups.append(("Day of Week", WEEKDAY_MAP[wd], grp[grp["weekday"] == wd]))

        for dim, seg, sgrp in groups:
            if sgrp.empty:
                continue
            y_t = sgrp["actual_demand"].to_numpy(dtype=float)
            y_p = sgrp["predicted_demand"].to_numpy(dtype=float)
            b_vals = sgrp["signed_bias"].to_numpy(dtype=float)
            bias_rows.append(
                {
                    "model_key": str(mkey),
                    "dimension": dim,
                    "segment": seg,
                    "hours": int(len(sgrp)),
                    "mean_actual": float(np.mean(y_t)),
                    "mean_predicted": float(np.mean(y_p)),
                    "bias_pred_minus_actual": float(np.mean(b_vals)),
                    "overpred_share_pct": float(np.mean(b_vals > 0) * 100.0),
                    "mae": compute_mae(y_t, y_p),
                    "rmse": compute_rmse(y_t, y_p),
                }
            )
    bias_df = pd.DataFrame(bias_rows)

    # Summarize HistGBM bias investigation concisely
    hgbm_bias = bias_df[bias_df["model_key"] == "hist_gradient_boosting"]
    bias_investigation = {
        "model_key": "hist_gradient_boosting",
        "overall_hourly_bias": float(hgbm_bias[hgbm_bias["segment"] == "All Test Hours (670 obs)"]["bias_pred_minus_actual"].iloc[0]),
        "early_dec_bias": float(hgbm_bias[hgbm_bias["segment"] == "Early Test (Dec 4-17)"]["bias_pred_minus_actual"].iloc[0]),
        "late_dec_bias": float(hgbm_bias[hgbm_bias["segment"] == "Late Test (Dec 18-31)"]["bias_pred_minus_actual"].iloc[0]),
        "adverse_weather_bias": float(hgbm_bias[hgbm_bias["segment"] == "Adverse Weather Hours (Rain/Snow)"]["bias_pred_minus_actual"].iloc[0]),
        "holiday_bias": float(hgbm_bias[hgbm_bias["segment"] == "Public Holiday (Dec 25)"]["bias_pred_minus_actual"].iloc[0]),
        "explanation": (
            "HistGradientBoosting positive bias concentrates sharply in late December (Dec 18-31, school/winter break "
            "slowdown), adverse weather hours (rain/snow unavailable at D-1 23:00), and Christmas Day—when calendar "
            "patterns learned on warmer 2012 months overpredict without day-ahead weather alerts. No unvalidated bias correction is applied."
        ),
    }

    # Detailed unusual-day & holiday per-date retrospective evaluation across all models
    daily_obs = (
        obs.groupby(["model_key", "model_name", "forecast_date"], as_index=False)
        .agg(
            observed_hours=("actual_demand", "count"),
            actual_total=("actual_demand", "sum"),
            predicted_total=("predicted_demand", "sum"),
            mae=("abs_error", "mean"),
            rmse=("signed_bias", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            bias=("signed_bias", "mean"),
            holiday=("holiday", "max"),
            max_weathersit=("weathersit", "max"),
            mean_weathersit=("weathersit", "mean"),
        )
    )
    daily_obs["is_bad_weather"] = (daily_obs["max_weathersit"] >= 3) | (daily_obs["mean_weathersit"] >= 2.0)
    daily_obs["is_holiday_adjacent"] = daily_obs["forecast_date"].isin(["2012-12-24", "2012-12-26", "2012-12-31"])
    daily_obs["low_demand_day"] = daily_obs["actual_total"] < 2200.0
    unusual_days_df = daily_obs[
        (daily_obs["holiday"] == 1) | daily_obs["is_bad_weather"] | daily_obs["is_holiday_adjacent"] | daily_obs["low_demand_day"]
    ].sort_values(["forecast_date", "mae"]).reset_index(drop=True)

    return bias_df, bias_investigation, unusual_days_df


def _save_comparison_figures(
    comparison_df: pd.DataFrame,
    all_forecasts_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = ["#E32636" if s == "Selected" else "#334155" for s in comparison_df["selection_status"]]
    axes[0].bar(comparison_df["model_name"], comparison_df["mae"], color=colors)
    axes[0].set_title("Test MAE Comparison (28-Day Rolling)")
    axes[0].set_ylabel("MAE (Rentals/Hour)")
    axes[0].tick_params(axis="x", rotation=18)

    axes[1].bar(comparison_df["model_name"], comparison_df["rmse"], color=colors)
    axes[1].set_title("Test RMSE Comparison (28-Day Rolling)")
    axes[1].set_ylabel("RMSE (Rentals/Hour)")
    axes[1].tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison_mae_rmse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    daily = (
        all_forecasts_df.dropna(subset=["actual_demand"])
        .groupby(["model_name", "forecast_date"])[["actual_demand", "predicted_demand"]]
        .sum()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 4.6))
    actual_daily = daily.groupby("forecast_date")["actual_demand"].first()
    ax.plot(actual_daily.index, actual_daily.values, color="#111111", linewidth=2.4, label="Actual Daily Total")
    palette = ["#E32636", "#2563EB", "#F59E0B", "#10B981", "#6B7280"]
    for idx, (mname, grp) in enumerate(daily.groupby("model_name")):
        ax.plot(grp["forecast_date"], grp["predicted_demand"], marker="o", markersize=3, linewidth=1.6, color=palette[idx % len(palette)], label=mname)
    ax.set_title("28-Day Test Period: Actual vs. Predicted Daily Rentals")
    ax.set_ylabel("Total Daily Rentals")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    obs = all_forecasts_df.dropna(subset=["prediction_error"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for idx, (mname, grp) in enumerate(obs.groupby("model_name")):
        ax.hist(grp["prediction_error"], bins=40, alpha=0.38, color=palette[idx % len(palette)], label=mname)
    ax.axvline(0, color="#EF4444", linestyle="--", linewidth=1.2)
    ax.set_title("Test Residual Distribution (Actual - Predicted)")
    ax.set_xlabel("Hourly Prediction Error")
    ax.set_ylabel("Count of Hours")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "residual_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for idx, (mkey, grp) in enumerate(hourly_df.groupby("model_key")):
        ax.plot(grp["hr"], grp["mae"], marker="o", linewidth=2, color=palette[idx % len(palette)], label=mkey)
    ax.set_title("Test MAE by Hour of Day (0–23)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("MAE (Rentals/Hour)")
    ax.set_xticks(range(0, 24))
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "error_by_hour.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_final_evaluation(
    full_df: pd.DataFrame,
    best_tuning_config: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
    forecasts_dir: Path = FORECASTS_DIR,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run strict Validation-RMSE leaderboard selection first, freeze winner, then evaluate on 28-day test."""
    train_df, _, _, split_info = split_chronological(full_df)
    pre_test_df = full_df.loc[full_df.index <= split_info.val_end].copy()
    val_start, val_end = split_info.val_start, split_info.val_end
    test_start, test_end = split_info.test_start, split_info.test_end

    pipeline_t0 = time.perf_counter()

    # 1) PRE-TEST 2-FOLD VALIDATION LEADERBOARD (strictly pre-test; test set completely untouched)
    val_folds = get_pretest_validation_folds(split_info)
    val_candidates = _build_candidate_models(best_tuning_config)
    val_rows: List[Dict[str, Any]] = []
    pooled_val_forecasts_list: List[pd.DataFrame] = []

    for model_template in val_candidates:
        fold_fcs: List[pd.DataFrame] = []
        fold_rmses: Dict[str, float] = {}
        total_v_train_rt = 0.0
        total_v_fc_rt = 0.0

        for fname, vs, ve in val_folds:
            m_fold = _build_candidate_models(best_tuning_config)[
                [m.model_key for m in val_candidates].index(model_template.model_key)
            ]
            tr_fold = pre_test_df.loc[pre_test_df.index < vs].copy()
            hist_fold = pre_test_df.loc[pre_test_df.index <= ve].copy()
            assert tr_fold.index.max() < vs, f"Validation fold {fname} training overlaps validation start!"
            assert hist_fold.index.max() <= ve and ve < test_start, f"Validation fold {fname} overlaps test window!"
            if isinstance(m_fold, GradientBoostingForecaster):
                m_fold.fit(tr_fold, compute_artifacts=False)
            else:
                m_fold.fit(tr_fold)
            v_fc, v_rt = run_rolling_forecast(
                m_fold,
                hist_fold,
                eval_start=vs,
                eval_end=ve,
                enforce_origin_masking=True,
            )
            fold_fcs.append(v_fc)
            pooled_val_forecasts_list.append(v_fc)
            fold_rmses[fname] = float(compute_overall_metrics(v_fc)["rmse"])
            total_v_train_rt += float(m_fold.train_runtime_sec)
            total_v_fc_rt += float(v_rt)

        pooled_fc = pd.concat(fold_fcs, ignore_index=True)
        v_metrics = compute_overall_metrics(pooled_fc)
        val_rows.append(
            {
                "model_key": model_template.model_key,
                "model_name": model_template.display_name,
                "fold1_val_rmse": fold_rmses["Fold1_OctNov"],
                "fold2_val_rmse": fold_rmses["Fold2_NovDec"],
                "val_mae": v_metrics["mae"],
                "val_mse": v_metrics["mse"],
                "val_rmse": v_metrics["rmse"],
                "val_bias": v_metrics["bias"],
                "val_daily_total_mae": v_metrics["daily_total_mae"],
                "val_train_runtime_sec": total_v_train_rt,
                "val_forecast_runtime_sec": total_v_fc_rt,
                "val_total_runtime_sec": float(total_v_train_rt + total_v_fc_rt),
                "main_configuration": model_template.get_config_summary(),
                "evaluated_hours": v_metrics["evaluated_hours"],
            }
        )
    val_leaderboard_df = pd.DataFrame(val_rows).sort_values(["val_rmse", "val_mae"]).reset_index(drop=True)
    val_forecasts_df = pd.concat(pooled_val_forecasts_list, ignore_index=True)

    # 2) FREEZE PRODUCTION MODEL SELECTION STRICTLY ON VALIDATION RMSE BEFORE TEST ACCESS
    selection_info = select_best_model(val_leaderboard_df)
    frozen_winner_key = selection_info["selected_model_key"]
    val_leaderboard_df["selection_status"] = val_leaderboard_df["model_key"].map(
        lambda k: "Selected (Lowest Val RMSE)" if k == frozen_winner_key else "Evaluated"
    )
    logger.info("Frozen production model strictly by Validation RMSE: %s (val_RMSE=%.2f)", frozen_winner_key, selection_info["val_rmse"])

    # 3) REFIT FROZEN CANDIDATES ON PRE-TEST DATA (Train+Val) AND EVALUATE UNTOUCHED 28-DAY TEST SET
    test_candidates = _build_candidate_models(best_tuning_config)
    all_forecasts: List[pd.DataFrame] = []
    comparison_rows: List[Dict[str, Any]] = []

    for model in test_candidates:
        model.fit(pre_test_df)
        save_model(model, models_dir=models_dir)

        fc_df, fc_runtime = run_rolling_forecast(
            model,
            full_df,
            eval_start=test_start,
            eval_end=test_end,
            enforce_origin_masking=True,
        )
        all_forecasts.append(fc_df)

        overall = compute_overall_metrics(fc_df)
        total_rt = float(model.train_runtime_sec + fc_runtime)
        val_match = val_leaderboard_df[val_leaderboard_df["model_key"] == model.model_key].iloc[0]
        comparison_rows.append(
            {
                "model_key": model.model_key,
                "model_name": model.display_name,
                "val_mae": float(val_match["val_mae"]),
                "val_mse": float(val_match["val_mse"]),
                "val_rmse": float(val_match["val_rmse"]),
                "mae": overall["mae"],
                "mse": overall["mse"],
                "rmse": overall["rmse"],
                "bias": overall["bias"],
                "daily_total_mae": overall["daily_total_mae"],
                "train_runtime_sec": float(model.train_runtime_sec),
                "forecast_runtime_sec": fc_runtime,
                "total_runtime_sec": total_rt,
                "training_complexity": model.complexity_label,
                "main_configuration": model.get_config_summary(),
                "evaluated_hours": overall["evaluated_hours"],
                "evaluated_days": overall["evaluated_days"],
            }
        )

    total_pipeline_runtime = float(time.perf_counter() - pipeline_t0)
    all_forecasts_df = pd.concat(all_forecasts, ignore_index=True)
    comparison_df = pd.DataFrame(comparison_rows).sort_values("rmse").reset_index(drop=True)

    winner_test_row = comparison_df[comparison_df["model_key"] == frozen_winner_key].iloc[0]
    selection_info["mae"] = float(winner_test_row["mae"])
    selection_info["mse"] = float(winner_test_row["mse"])
    selection_info["rmse"] = float(winner_test_row["rmse"])
    selection_info["test_total_runtime_sec"] = float(winner_test_row["total_runtime_sec"])
    selection_info["total_evaluation_pipeline_runtime_sec"] = total_pipeline_runtime
    selection_info["under_10_min_cpu_limit"] = bool(total_pipeline_runtime < MAX_ALLOWED_CPU_RUNTIME_SEC)
    selection_info["split_info"] = split_info.to_dict()

    comparison_df["selection_status"] = comparison_df["model_key"].map(
        lambda k: "Selected" if k == frozen_winner_key else (
            "Baseline Reference" if k == "seasonal_naive" else "Evaluated"
        )
    )

    daily_df = compute_daily_metrics(all_forecasts_df)
    hourly_df = compute_hourly_metrics(all_forecasts_df)
    segment_df = compute_segment_metrics(all_forecasts_df)
    interval_cov_df = evaluate_test_interval_coverage(val_forecasts_df, all_forecasts_df, lower_q=0.10, upper_q=0.90)
    bias_df, bias_investigation, unusual_days_df = _compute_bias_and_unusual_diagnostics(all_forecasts_df, full_df)

    # Persist all evaluation artifacts
    forecasts_dir = Path(forecasts_dir)
    metrics_dir = Path(metrics_dir)
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    val_forecasts_df.to_parquet(forecasts_dir / "validation_forecasts.parquet", index=False)
    all_forecasts_df.to_parquet(forecasts_dir / "test_forecasts.parquet", index=False)
    all_forecasts_df.to_csv(forecasts_dir / "test_forecasts.csv", index=False)
    val_leaderboard_df.to_csv(metrics_dir / "validation_leaderboard.csv", index=False)
    comparison_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    daily_df.to_csv(metrics_dir / "daily_metrics.csv", index=False)
    hourly_df.to_csv(metrics_dir / "hourly_errors.csv", index=False)
    segment_df.to_csv(metrics_dir / "segment_metrics.csv", index=False)
    interval_cov_df.to_csv(metrics_dir / "interval_coverage.csv", index=False)
    bias_df.to_csv(metrics_dir / "bias_breakdown.csv", index=False)
    unusual_days_df.to_csv(metrics_dir / "unusual_days_evaluation.csv", index=False)

    with open(metrics_dir / "bias_investigation.json", "w", encoding="utf-8") as f:
        json.dump(bias_investigation, f, indent=2)
    with open(metrics_dir / "model_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection_info, f, indent=2)

    exp_config_payload = {
        "random_state": RANDOM_STATE,
        "forecast_horizon_hours": 24,
        "forecast_origin_policy": "D-1 23:00:00",
        "splits": split_info.to_dict(),
        "validation_folds": [
            {"fold": name, "start": str(vs), "end": str(ve)}
            for name, vs, ve in val_folds
        ],
        "selected_tuning_config": best_tuning_config,
        "frozen_model_selection": {
            "criterion": selection_info["selection_criterion"],
            "selected_model_key": selection_info["selected_model_key"],
            "selected_model_name": selection_info["selected_model_name"],
            "pooled_val_rmse": selection_info["val_rmse"],
            "pooled_val_mae": selection_info["val_mae"],
        },
        "model_feature_schemas": {
            m.model_key: {
                "config": m.get_config_summary(),
                "feature_names": getattr(m, "feature_names", getattr(m, "exog_cols", [])),
            }
            for m in test_candidates
        },
    }
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENTS_DIR / "experiment_configuration.json", "w", encoding="utf-8") as f:
        json.dump(exp_config_payload, f, indent=2)

    _save_comparison_figures(comparison_df, all_forecasts_df, hourly_df, figures_dir)
    logger.info(
        "Full evaluation finished in %.2fs. Validation-RMSE Selected: %s (Test MAE=%.2f, RMSE=%.2f)",
        total_pipeline_runtime,
        selection_info["selected_model_name"],
        selection_info["mae"],
        selection_info["rmse"],
    )
    return comparison_df, all_forecasts_df, selection_info
