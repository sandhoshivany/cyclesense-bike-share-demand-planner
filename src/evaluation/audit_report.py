"""Auditable Markdown and JSON evaluation report generator."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.utils.config import RESULTS_DIR


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No records._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = [f"{row[c]:.2f}" if isinstance(row[c], float) else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_auditable_evaluation_report(
    dataset_info: Dict[str, Any],
    split_info: Any,
    tuning_df: pd.DataFrame,
    best_tuning_cfg: Dict[str, Any],
    val_leaderboard_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    selection_info: Dict[str, Any],
    interval_cov_df: pd.DataFrame,
    bias_df: pd.DataFrame,
    bias_investigation: Dict[str, Any],
    unusual_days_df: pd.DataFrame,
    explanation_validations: List[Dict[str, Any]],
    reports_dir: Path = RESULTS_DIR / "reports",
) -> Path:
    """Compile and persist unified auditable evaluation report covering all required evidence."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dr = dataset_info["date_range"]
    md_lines = [
        "# CycleSense AI — Auditable Evaluation Report",
        "",
        "## 1. Dataset & Chronological Separation",
        f"- **Dataset Source:** UCI Bike Sharing Dataset (`data/raw/hour.csv`), `{dataset_info['shape']['rows']:,}` observed hourly records across `{dr['calendar_days']}` days (`{dr['start']}` to `{dr['end']}`).",
        f"- **Hourly Grid Alignment:** `{dr['expected_hourly_rows']:,}` continuous 1-hour timestamps (`{dr['missing_hourly_timestamps']}` missing raw gaps preserved as `NaN` in observed evaluation targets; zero missing hours silently converted to `0`).",
        f"- **Training Split:** `{split_info.train_start}` to `{split_info.train_end}` (`{split_info.train_rows:,}` hours).",
        f"- **Pre-Test Validation Split (Tuning & Model Selection Only):** `{split_info.val_start}` to `{split_info.val_end}` (`{split_info.val_days}` days, `{split_info.val_rows}` hours).",
        f"- **Held-Out Test Split (Untouched Until Final Evaluation):** `{split_info.test_start}` to `{split_info.test_end}` (`{split_info.test_days}` days, `{split_info.test_rows}` grid hours / `670` observed hours).",
        "",
        "## 2. Hyperparameter Experiments (Pre-Test Only — Ranked by 2-Fold Validation RMSE)",
        _df_to_markdown(tuning_df[[c for c in ["experiment_id", "group", "val_rmse", "val_mse", "val_mae", "fold1_val_rmse", "fold2_val_rmse", "runtime_sec", "observations"] if c in tuning_df.columns]].round(2)),
        "",
        f"**Tuning Rationale:** {best_tuning_cfg.get('rationale', '')}",
        "",
        "## 3. Pre-Test 2-Fold Validation Leaderboard (3 Compared Models — Selection Criterion: Lowest Pooled Validation RMSE)",
        _df_to_markdown(val_leaderboard_df[[c for c in ["model_name", "fold1_val_rmse", "fold2_val_rmse", "val_mae", "val_mse", "val_rmse", "val_bias", "val_daily_total_mae", "val_total_runtime_sec", "selection_status"] if c in val_leaderboard_df.columns]].round(2)),
        "",
        f"**Frozen Selection Decision (Before Test Access):** `{selection_info['selected_model_name']}` (`val_RMSE={selection_info['val_rmse']:.2f}`).",
        "",
        "## 4. Final Held-Out 28-Day Test Results & Runtime Comparison (3 Compared Models)",
        _df_to_markdown(comparison_df[["model_name", "mae", "mse", "rmse", "bias", "daily_total_mae", "train_runtime_sec", "forecast_runtime_sec", "total_runtime_sec", "selection_status"]].round(2)),
        "",
        f"- **Full Evaluation Pipeline CPU Runtime:** `{selection_info['total_evaluation_pipeline_runtime_sec']:.2f}s` (`< 600s` limit: `{selection_info['under_10_min_cpu_limit']}`).",
        "",
        "## 5. HistGradientBoosting Positive Bias Investigation (No Unvalidated Bias Correction Applied)",
        f"- **Finding:** {bias_investigation.get('explanation', '')}",
        _df_to_markdown(
            bias_df[
                (bias_df["model_key"] == "hist_gradient_boosting")
                & (bias_df["dimension"].isin(["Overall", "Schedule", "Period", "Holiday", "Weather (Post-Hoc)", "Hour Window"]))
            ][["dimension", "segment", "hours", "bias_pred_minus_actual", "overpred_share_pct", "mae", "rmse"]].round(2)
        ),
        "",
        "## 6. Empirical Prediction Interval Coverage on Test Set (80% Nominal Pre-Test Residual Bands)",
        _df_to_markdown(interval_cov_df[["model_name", "hourly_coverage_pct", "mean_hourly_width", "daily_coverage_all_days_pct", "daily_coverage_complete_24h_pct", "mean_daily_width"]].round(2)),
        "",
        "- **Methodology Note:** Hourly intervals use `(workingday)`-stratified 10th–90th percentile pre-test validation residuals; daily intervals use **daily-total validation residuals** over complete 24-hour validation days (scaled proportionally on `Dec 24` & `Dec 25` which have 23 observed hours).",
        "",
        "## 7. Explainability Validation (Faithfulness, Stability & Permutation Consistency)",
    ]

    ev_rows = []
    for rec in explanation_validations:
        check_map = {c["check_name"]: c["status"] for c in rec.get("checks", [])}
        svp = [v for k, v in check_map.items() if "Permutation" in k]
        cf = [v for k, v in check_map.items() if "Counterfactual" in k]
        stab = [v for k, v in check_map.items() if "Stability" in k]
        ev_rows.append(
            {
                "model": rec["model_name"],
                "date": rec["forecast_date"],
                "overall": rec["overall_status"],
                "faithfulness": rec.get("explanation_faithfulness", ""),
                "exp_confidence": rec.get("explanation_confidence", ""),
                "pred_uncertainty": rec.get("prediction_uncertainty", ""),
                "counterfactual": cf[0] if cf else "N/A",
                "stability": stab[0] if stab else "N/A",
                "shap_vs_perm": svp[0] if svp else "N/A (Non-Tree)",
            }
        )
    md_lines.extend([_df_to_markdown(pd.DataFrame(ev_rows)), ""])

    md_lines.extend([
        "## 8. Retrospective Holiday, Holiday-Adjacent & Adverse-Weather Evaluation",
        "- *Weather Availability Note:* Actual weather listed below was recorded post-hoc and strictly excluded from all forecasting models at `D-1 23:00`.",
        _df_to_markdown(
            unusual_days_df[unusual_days_df["model_key"] == selection_info["selected_model_key"]][
                ["forecast_date", "observed_hours", "actual_total", "predicted_total", "mae", "rmse", "bias", "holiday", "is_bad_weather"]
            ].round(2)
        ),
        "",
        "## 9. Key Limitations",
        "- **Historical Backtest Weather Assumption:** Realized next-day observed weather on Day `D` is strictly excluded during historical validation and test backtesting (`mask_future_observations` masks `> D-1 23:00`); weather inputs in backtesting use causal `<= D-1 23:00` persistence (`t-24h` / `t-48h` / `D-1 23:00`), whereas live forecasting and the Forecast Planner inject Open-Meteo Washington, D.C. weather forecasts or interactive operator weather scenarios.",
        "- **Aggregate City-Level Counts:** UCI `hour.csv` lacks station IDs or live dock inventory; recommendations and capacity scenarios apply city-wide only.",
        "- **Incomplete Test Days:** `2012-12-24 04:00` and `2012-12-25 03:00` are missing raw timestamps (`23` observed hours each); metrics and daily coverage exclude unobserved hours cleanly.",
    ])

    md_path = reports_dir / "evaluation_audit_report.md"
    report_text = "\n".join(md_lines)
    md_path.write_text(report_text, encoding="utf-8")
    final_eval_path = reports_dir / "final_evaluation_report.md"
    final_eval_path.write_text(report_text.replace("# CycleSense AI — Auditable Evaluation Report", "# CycleSense AI — Final Evaluation Report"), encoding="utf-8")

    json_payload = {
        "dataset": dr,
        "split": split_info.to_dict(),
        "selection_frozen": selection_info,
        "bias_investigation": bias_investigation,
        "validation_leaderboard": val_leaderboard_df.to_dict(orient="records"),
        "test_comparison": comparison_df.to_dict(orient="records"),
        "interval_coverage": interval_cov_df.to_dict(orient="records"),
        "explanation_validation": explanation_validations,
    }
    json_path = reports_dir / "evaluation_audit_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    return md_path
