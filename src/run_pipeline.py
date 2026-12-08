"""End-to-end reproducible training, validation-RMSE selection, evaluation, and audit report runner."""

import json

import pandas as pd

from src.data.eda import generate_and_save_eda_figures
from src.data.loader import load_raw_data
from src.data.preprocessing import load_and_prepare_data, split_chronological
from src.data.validation import inspect_dataset
from src.evaluation.audit_report import generate_auditable_evaluation_report
from src.evaluation.comparison import run_final_evaluation
from src.evaluation.tuning import run_hyperparameter_tuning
from src.explainability.explanation_validator import validate_explanation_for_day
from src.models.model_registry import load_saved_model
from src.utils.config import METRICS_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Execute the full reproducible CycleSense AI ML, validation, and audit pipeline."""
    raw_df = load_raw_data()
    dataset_info = inspect_dataset(raw_df)
    generate_and_save_eda_figures(raw_df)
    full_df = load_and_prepare_data()
    _, _, _, split_info = split_chronological(full_df)
    pre_test_df = full_df.loc[full_df.index <= split_info.val_end].copy()

    logger.info("Running pre-test hyperparameter tuning (selected by val_rmse)...")
    tuning_df, best_cfg = run_hyperparameter_tuning(full_df)

    logger.info("Running Validation-RMSE selection and 28-day rolling test evaluation...")
    comp_df, _, selection_info = run_final_evaluation(full_df, best_cfg)

    # Validate explanations on normal weekday (2012-12-11) & Christmas holiday (2012-12-25) for all 5 models
    sample_dates = [pd.Timestamp("2012-12-11"), pd.Timestamp("2012-12-25")]
    val_records = []
    for mkey in comp_df["model_key"].tolist():
        model = load_saved_model(mkey)
        for d in sample_dates:
            res = validate_explanation_for_day(model, full_df, d, pre_test_df)
            val_records.append(
                {
                    "model_key": res["model_key"],
                    "model_name": res["model_name"],
                    "forecast_date": res["forecast_date"],
                    "overall_status": res["overall_status"],
                    "overall_passed": res["overall_passed"],
                    "explanation_faithfulness": res["explanation_faithfulness"],
                    "explanation_confidence": res["explanation_confidence"],
                    "prediction_uncertainty": res["prediction_uncertainty"],
                    "checks": res["checks"],
                    "counterfactual": res["counterfactual"],
                    "stability": res["stability"],
                }
            )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "explanation_validation.json", "w", encoding="utf-8") as f:
        json.dump(val_records, f, indent=2)

    # Load generated summaries and emit unified auditable report
    val_leaderboard_df = pd.read_csv(METRICS_DIR / "validation_leaderboard.csv")
    interval_cov_df = pd.read_csv(METRICS_DIR / "interval_coverage.csv")
    bias_df = pd.read_csv(METRICS_DIR / "bias_breakdown.csv")
    unusual_days_df = pd.read_csv(METRICS_DIR / "unusual_days_evaluation.csv")
    with open(METRICS_DIR / "bias_investigation.json", "r", encoding="utf-8") as f:
        bias_investigation = json.load(f)

    report_path = generate_auditable_evaluation_report(
        dataset_info=dataset_info,
        split_info=split_info,
        tuning_df=tuning_df,
        best_tuning_cfg=best_cfg,
        val_leaderboard_df=val_leaderboard_df,
        comparison_df=comp_df,
        selection_info=selection_info,
        interval_cov_df=interval_cov_df,
        bias_df=bias_df,
        bias_investigation=bias_investigation,
        unusual_days_df=unusual_days_df,
        explanation_validations=val_records,
    )
    logger.info(
        "Pipeline complete. Validation-RMSE Winner: %s (Test MAE=%.2f, Test RMSE=%.2f, Runtime=%.2fs). Audit report: %s",
        selection_info["selected_model_name"],
        selection_info["mae"],
        selection_info["rmse"],
        selection_info["total_evaluation_pipeline_runtime_sec"],
        report_path,
    )


if __name__ == "__main__":
    main()
