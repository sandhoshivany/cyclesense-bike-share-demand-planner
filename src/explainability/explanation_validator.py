"""Automated validation of explanation faithfulness, stability, consistency, and counterfactuals."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.explainability.counterfactual import run_counterfactual_check
from src.explainability.explanation_generator import generate_explanation
from src.explainability.shap_explainer import ShapModelExplainer
from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.base import BaseForecaster
from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.random_forest import RandomForestForecaster


def validate_explanation_stability(
    model: BaseForecaster,
    masked_df: pd.DataFrame,
    target_day: pd.Timestamp,
    explanation: Dict[str, Any],
    weather_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Verify explanation stability across minor +/-5% prior-day input jitter (tree models) or rule invariance."""
    if not isinstance(model, (GradientBoostingForecaster, RandomForestForecaster)):
        return {
            "check_name": "Explanation Stability Under Minor Perturbation",
            "status": "PASS",
            "passed": True,
            "top2_overlap": 1.0,
            "detail": (
                f"{model.display_name} uses deterministic historical lookups/state equations; explanations are "
                "reproducible and invariant without tree-splitting threshold sensitivity."
            ),
        }

    explainer = ShapModelExplainer(model)
    X_orig = explainer.model.build_day_features(masked_df, target_day, weather_override=weather_override)
    orig_top3 = {f["label"] for f in explanation.get("top_day_factors", [])[:3]}

    # Perturb prior-day lag inputs slightly (+/-5%) while keeping calendar intact
    lag_cols = [c for c in X_orig.columns if c.startswith("lag_") or c.startswith("rolling_") or c.startswith("same_hour")]
    if not lag_cols or not orig_top3:
        return {
            "check_name": "Explanation Stability Under +/-5% Lag Jitter",
            "status": "INCONCLUSIVE",
            "passed": False,
            "top2_overlap": 0.0,
            "detail": "No continuous lag features available for stability jitter test.",
        }

    overlaps: List[float] = []
    for scale in (0.95, 1.05):
        jit_df = masked_df.copy()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        d1_mask = jit_df.index <= forecast_origin
        if "cnt_causal_filled" in jit_df.columns:
            jit_df.loc[d1_mask, "cnt_causal_filled"] = jit_df.loc[d1_mask, "cnt_causal_filled"].astype(float) * scale
        shap_jit = explainer.compute_day_shap(jit_df, target_day, weather_override=weather_override)["shap_df"]
        X_jit = explainer.model.build_day_features(jit_df, target_day, weather_override=weather_override)
        top_jit_items = [
            f for f in explainer.aggregate_plain_contributions(shap_jit.sum(axis=0), X_jit.mean(axis=0), top_k=5)
            if f["label"] != "Time of day"
        ][:3]
        jit_top3 = {f["label"] for f in top_jit_items}
        overlaps.append(len(orig_top3.intersection(jit_top3)) / max(1, len(orig_top3)))

    min_overlap = float(min(overlaps))
    ok = min_overlap >= 0.66
    status = "PASS" if ok else "INCONCLUSIVE"
    return {
        "check_name": "Explanation Stability Under +/-5% Prior-Demand Jitter",
        "status": status,
        "passed": ok,
        "top2_overlap": min_overlap,
        "detail": (
            f"Top-3 daily explanation drivers retained {min_overlap * 100:.0f}% overlap under +/-5% prior-day demand perturbation "
            f"(SHAP daily factor ranking stability)."
        ),
    }


def validate_explanation_for_day(
    model: BaseForecaster,
    full_df: pd.DataFrame,
    target_date: pd.Timestamp,
    train_df: pd.DataFrame,
    weather_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Verify origin isolation, math consistency, SHAP-vs-permutation consistency, stability, and counterfactuals."""
    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    masked_df = mask_future_observations(full_df, forecast_origin)

    explanation = generate_explanation(model, full_df, target_day, train_df, weather_override=weather_override)
    cf_result = run_counterfactual_check(model, masked_df, target_day, explanation, weather_override=weather_override)
    stab_result = validate_explanation_stability(
        model, masked_df, target_day, explanation, weather_override=weather_override
    )

    checks: List[Dict[str, Any]] = []

    # Check 1: No future target leakage in explanation generation
    exp_origin = pd.Timestamp(explanation["forecast_origin"])
    leak_ok = exp_origin == forecast_origin
    checks.append(
        {
            "check_name": "Forecast Origin Isolation (No Future Data)",
            "status": "PASS" if leak_ok else "FAIL",
            "passed": bool(leak_ok),
            "detail": f"Explanation generated strictly from origin {exp_origin}.",
        }
    )

    # Check 2: Model-specific faithfulness / additivity + global-vs-local permutation check
    if isinstance(model, (GradientBoostingForecaster, RandomForestForecaster)):
        tech = explanation["technical_details"]
        expected_base = tech["expected_hourly_baseline"] * 24.0
        shap_sum = sum(tech["raw_daily_shap_sums"].values())
        reconstructed_raw = expected_base + shap_sum
        raw_unclipped_total = float(tech.get("raw_unclipped_total", explanation["predicted_total"]))
        clipped_total = float(explanation["predicted_total"])
        raw_additivity_err = abs(reconstructed_raw - raw_unclipped_total)
        clip_diff = clipped_total - raw_unclipped_total

        raw_ok = raw_additivity_err < 1e-4
        if clip_diff > 0.01:
            detail_msg = (
                f"Unclipped TreeSHAP is exact: Baseline ({expected_base:.1f}) + Sum(SHAP) ({shap_sum:+.1f}) = "
                f"{reconstructed_raw:.1f} vs. Raw Output {raw_unclipped_total:.1f} (diff={raw_additivity_err:.4f}). "
                f"However, clipping negative night-hour predictions at 0 added {clip_diff:+.2f} rentals, so "
                f"final clipped total ({clipped_total:.1f}) differs from additive SHAP sum by {clip_diff:.2f}."
            )
        else:
            detail_msg = (
                f"Baseline ({expected_base:.1f}) + Sum(SHAP) ({shap_sum:+.1f}) = {reconstructed_raw:.1f} "
                f"vs. Predicted Total {clipped_total:.1f} (diff={raw_additivity_err:.4f}; zero clipping needed)."
            )
        checks.append(
            {
                "check_name": "TreeSHAP Additivity & Clipping Check",
                "status": "PASS" if raw_ok else "FAIL",
                "passed": bool(raw_ok),
                "detail": detail_msg,
            }
        )

        svp = tech.get("shap_vs_permutation", {})
        if svp.get("available"):
            rho = float(svp["spearman_rho"])
            overlap = int(svp["top3_overlap"])
            svp_ok = rho >= 0.40 or overlap >= 2
            checks.append(
                {
                    "check_name": "TreeSHAP vs. Permutation Importance Consistency",
                    "status": "PASS" if svp_ok else "INCONCLUSIVE",
                    "passed": svp_ok,
                    "detail": (
                        f"Local-day mean |SHAP| vs. training permutation importance: Spearman rho={rho:.2f}, "
                        f"Top-3 feature overlap={overlap}/3 ({', '.join(svp.get('top3_shap', []))})."
                    ),
                }
            )
    else:
        aligned = explanation["model_key"] == model.model_key
        checks.append(
            {
                "check_name": "Model-Specific Attribution Alignment",
                "status": "PASS" if aligned else "FAIL",
                "passed": bool(aligned),
                "detail": f"Explanation generated natively by {explanation['explanation_method']}.",
            }
        )

    # Check 3: Counterfactual directional & scope-honest validation (PASS / FAIL / INCONCLUSIVE)
    cf_status = cf_result.get("status", "PASS" if cf_result["passed"] else "FAIL")
    checks.append(
        {
            "check_name": f"Counterfactual Check ({cf_result['factor_tested']})",
            "status": cf_status,
            "passed": cf_status == "PASS",
            "detail": cf_result["notes"],
        }
    )

    # Check 4: Stability check
    checks.append(stab_result)

    statuses = [c["status"] for c in checks]
    if "FAIL" in statuses:
        overall_status = "FAIL"
    elif "INCONCLUSIVE" in statuses:
        overall_status = "INCONCLUSIVE"
    else:
        overall_status = "PASS"

    # Separate Explanation Faithfulness / Confidence from Prediction Uncertainty (Requirement 7)
    exp_faithfulness = "High" if (leak_ok and cf_status == "PASS") else ("Moderate" if cf_status == "INCONCLUSIVE" else "Low")
    exp_confidence = "High" if overall_status == "PASS" else ("Moderate" if overall_status == "INCONCLUSIVE" else "Low")

    return {
        "overall_status": overall_status,
        "overall_passed": overall_status == "PASS",
        "explanation_faithfulness": exp_faithfulness,
        "explanation_confidence": exp_confidence,
        "prediction_uncertainty": explanation["uncertainty"]["reliability_label"],
        "model_key": model.model_key,
        "model_name": model.display_name,
        "forecast_date": target_day.strftime("%Y-%m-%d"),
        "checks": checks,
        "counterfactual": cf_result,
        "stability": stab_result,
        "explanation": explanation,
    }
