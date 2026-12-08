"""SHAP-based faithful explanations for the feature-based Gradient Boosting model."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap

from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.random_forest import RandomForestForecaster
from src.utils.config import FEATURE_PLAIN_LABELS, TARGET_COLUMN
from src.utils.formatting import format_hour_dual

# Group cyclical/paired technical features into unified operator-friendly concepts
FEATURE_GROUP_MAP = {
    "hr": "Time of day",
    "hr_sin": "Time of day",
    "hr_cos": "Time of day",
    "weekday": "Day of the week",
    "weekday_sin": "Day of the week",
    "weekday_cos": "Day of the week",
    "mnth": "Time of year / season",
    "mnth_sin": "Time of year / season",
    "mnth_cos": "Time of year / season",
    "season": "Time of year / season",
    "day_of_month": "Day of the month",
    "is_weekend": "Weekend vs. weekday schedule",
    "workingday": "Working-day commuter schedule",
    "holiday": "Public holiday status",
    "yr": "Long-term year-over-year ridership growth",
    "lag_24": "Demand at the same hour yesterday",
    "lag_48": "Demand at the same hour two days ago",
    "lag_72": "Demand at the same hour three days ago",
    "lag_168": "Demand at the same hour one week ago",
    "lag_336": "Demand at the same hour two weeks ago",
    "lag_672": "Demand at the same hour four weeks ago",
    "rolling_mean_3h": "Average demand before midnight (prior 3 hours)",
    "rolling_mean_6h": "Evening demand before midnight (prior 6 hours)",
    "rolling_mean_24": "Average hourly demand over the prior 24 hours",
    "rolling_std_24": "Hourly demand spread over the prior 24 hours",
    "rolling_max_24": "Peak hourly demand over the prior 24 hours",
    "rolling_min_24": "Lowest hourly demand over the prior 24 hours",
    "rolling_mean_168": "Average hourly demand over the prior 7 days",
    "rolling_std_168": "Demand variability over the prior 7 days",
    "same_hour_7d_mean": "Average demand at this same hour over the past 7 days",
    "same_hour_window_mean": "Recent demand at this same hour",
    "trend_24_48": "Recent one-day demand change at this hour",
    "daily_momentum_24_168": "Yesterday demand level compared with 7-day average",
    "is_commute_peak": "Commuter peak-hour window",
    "workingday_morning_rush": "Working-day morning commute rush",
    "workingday_evening_rush": "Working-day evening commute rush",
    "weekend_midday": "Weekend midday leisure window",
    "season_workingday": "Time of year / season",
    "season_hr_sin": "Time of year / season",
    "season_hr_cos": "Time of year / season",
    "workingday_hr": "Working-day commuter schedule",
    "wx_temp": "Weather conditions",
    "wx_hum": "Weather conditions",
    "wx_windspeed": "Weather conditions",
    "wx_weathersit": "Weather conditions",
}


class ShapModelExplainer:
    """Computes exact TreeSHAP explanations relative to a training-only background sample."""

    def __init__(self, model) -> None:
        if not isinstance(model, (GradientBoostingForecaster, RandomForestForecaster)):
            raise TypeError(f"TreeSHAP supports GradientBoostingForecaster or RandomForestForecaster, got {type(model)}")
        if not model.is_fitted or model.background_features is None:
            raise RuntimeError(f"{type(model).__name__} must be fitted with background features.")
        self.model = model
        self.background = model.background_features[model.feature_names]
        self.explainer = shap.TreeExplainer(
            self.model.model,
            feature_perturbation="tree_path_dependent",
        )
        expected = self.explainer.expected_value
        if isinstance(expected, (list, np.ndarray)):
            expected = float(np.asarray(expected).ravel()[0])
        self.expected_hourly_value = float(expected)

    @staticmethod
    def compare_shap_vs_permutation(
        shap_df: pd.DataFrame,
        perm_importances: Dict[str, float],
    ) -> Dict[str, Any]:
        """Compare local day mean |SHAP| against global training permutation importance."""
        mean_abs_shap = shap_df.abs().mean(axis=0).to_dict()
        common = [k for k in mean_abs_shap.keys() if k in perm_importances]
        if len(common) < 3:
            return {"available": False, "spearman_rho": 0.0, "top3_overlap": 0, "comparison_table": []}

        shap_vals = [float(mean_abs_shap[k]) for k in common]
        perm_vals = [float(perm_importances[k]) for k in common]
        rho_res = spearmanr(shap_vals, perm_vals)
        rho = 0.0 if np.isnan(rho_res.statistic) else float(rho_res.statistic)

        top3_shap = {k for k, _ in sorted(mean_abs_shap.items(), key=lambda x: x[1], reverse=True)[:3]}
        top3_perm = {k for k, _ in sorted(perm_importances.items(), key=lambda x: x[1], reverse=True)[:3]}
        overlap = len(top3_shap.intersection(top3_perm))

        rows = sorted(
            [
                {
                    "feature": k,
                    "plain_label": FEATURE_PLAIN_LABELS.get(k, k),
                    "mean_abs_shap": round(float(mean_abs_shap[k]), 3),
                    "permutation_importance": round(float(perm_importances[k]), 3),
                }
                for k in common
            ],
            key=lambda r: r["mean_abs_shap"],
            reverse=True,
        )
        return {
            "available": True,
            "spearman_rho": round(rho, 4),
            "top3_overlap": int(overlap),
            "top3_shap": sorted(top3_shap),
            "top3_perm": sorted(top3_perm),
            "comparison_table": rows,
        }

    def compute_day_shap(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Compute 24xF SHAP matrix for target_date strictly from forecast origin D-1 23:00 (or scenario)."""
        X_day = self.model.build_day_features(full_df, target_date, weather_override=weather_override)
        shap_matrix = self.explainer.shap_values(X_day)
        if isinstance(shap_matrix, list):
            shap_matrix = shap_matrix[0]
        shap_df = pd.DataFrame(shap_matrix, index=X_day.index, columns=X_day.columns)
        raw_preds = self.model.model.predict(X_day[self.model.feature_names])
        preds = np.clip(raw_preds, 0.0, None)

        return {
            "X_day": X_day,
            "shap_df": shap_df,
            "raw_predictions": np.asarray(raw_preds, dtype=float),
            "predictions": preds,
            "expected_hourly_value": self.expected_hourly_value,
        }

    @staticmethod
    def aggregate_plain_contributions(
        shap_series: pd.Series,
        raw_feature_series: pd.Series,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Group technical SHAP values into operator-friendly reason phrases."""
        grouped: Dict[str, Dict[str, Any]] = {}
        for feat_name, val in shap_series.items():
            plain = FEATURE_GROUP_MAP.get(feat_name, FEATURE_PLAIN_LABELS.get(feat_name, feat_name))
            if plain not in grouped:
                grouped[plain] = {
                    "label": plain,
                    "contribution": 0.0,
                    "raw_features": [],
                    "primary_feature": feat_name,
                    "primary_abs": -1.0,
                }
            grouped[plain]["contribution"] += float(val)
            grouped[plain]["raw_features"].append(
                {
                    "feature": feat_name,
                    "value": float(raw_feature_series.get(feat_name, np.nan)),
                    "shap_value": float(val),
                }
            )
            if abs(float(val)) > grouped[plain]["primary_abs"]:
                grouped[plain]["primary_abs"] = abs(float(val))
                grouped[plain]["primary_feature"] = feat_name

        items = sorted(grouped.values(), key=lambda x: abs(x["contribution"]), reverse=True)
        return items[:top_k]

    def explain_day(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        train_df: pd.DataFrame,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Generate faithful day-level and top-3 peak-hour SHAP explanations."""
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        shap_res = self.compute_day_shap(full_df, target_day, weather_override=weather_override)
        X_day = shap_res["X_day"]
        shap_df = shap_res["shap_df"]
        raw_preds = shap_res["raw_predictions"]
        preds = shap_res["predictions"]

        # Comparable reference day from training data only (never test data!)
        is_working = int(X_day["workingday"].iloc[0])
        season_val = int(X_day["season"].iloc[0])
        train_obs = train_df.dropna(subset=[TARGET_COLUMN]).copy()
        train_obs["date"] = train_obs.index.normalize()
        daily_train = train_obs.groupby(["date", "workingday", "season"])[TARGET_COLUMN].sum().reset_index()

        same_season_comp = daily_train[
            (daily_train["workingday"] == is_working) & (daily_train["season"] == season_val)
        ]
        if len(same_season_comp) >= 5:
            comp_day_total = float(same_season_comp[TARGET_COLUMN].mean())
            comp_label = "typical comparable day in this season"
        else:
            comp_day_total = float(daily_train[daily_train["workingday"] == is_working][TARGET_COLUMN].mean())
            comp_label = "typical comparable day"

        predicted_total = float(np.sum(preds))
        raw_unclipped_total = float(np.sum(raw_preds))
        clipping_adjustment = predicted_total - raw_unclipped_total
        diff_total = predicted_total - comp_day_total
        pct_diff = (diff_total / comp_day_total * 100.0) if comp_day_total > 0 else 0.0

        # Sum SHAP contributions across 24 hours across ALL mutually exclusive groups (zero double-counting)
        daily_shap_sums = shap_df.sum(axis=0)
        mean_features = X_day.mean(axis=0)
        all_grouped_factors = self.aggregate_plain_contributions(
            daily_shap_sums, mean_features, top_k=len(daily_shap_sums)
        )
        top_day_factors = all_grouped_factors[:5]
        # Filter out pure "Time of day" for prominent top-3 summary, keeping top meaningful non-clock drivers
        non_clock_factors = [f for f in all_grouped_factors if f["label"] != "Time of day"][:3]
        if not non_clock_factors:
            non_clock_factors = top_day_factors[:3]

        # Build complete non-overlapping driver reconciliation (Top 3 + required core categories + Other factors)
        essential_groups = [
            {"Demand at the same hour yesterday"},
            {"Weather conditions"},
            {
                "Recent demand at this same hour",
                "Average hourly demand over the prior 7 days",
                "Average demand at this same hour over the past 7 days",
                "Average hourly demand over the prior 24 hours",
                "Average demand before midnight (prior 3 hours)",
                "Evening demand before midnight (prior 6 hours)",
            },
            {
                "Public holiday status",
                "Working-day commuter schedule",
                "Weekend vs. weekday schedule",
                "Time of year / season",
                "Day of the week",
            },
        ]
        featured_drivers: List[Dict[str, Any]] = []
        used_labels = set()
        for f in non_clock_factors:
            used_labels.add(f["label"])
            featured_drivers.append({**f, "prominent": True})
        for cand_set in essential_groups:
            if any(lbl in used_labels for lbl in cand_set):
                continue
            for item in all_grouped_factors:
                if item["label"] in cand_set and item["label"] not in used_labels:
                    used_labels.add(item["label"])
                    featured_drivers.append({**item, "prominent": False})
                    break

        other_factors_val = float(
            sum(item["contribution"] for item in all_grouped_factors if item["label"] not in used_labels)
        )
        model_baseline_daily = float(self.expected_hourly_value * 24.0)
        featured_sum = float(sum(item["contribution"] for item in featured_drivers))
        reconciled_total = model_baseline_daily + featured_sum + other_factors_val + float(clipping_adjustment)
        driver_reconciliation = {
            "is_additive": True,
            "model_baseline": model_baseline_daily,
            "model_baseline_label": "Model Expected Baseline (24 x E[f(X)])",
            "featured_drivers": featured_drivers,
            "other_factors": other_factors_val,
            "other_factors_label": "Other factors (remaining calendar, time-of-day & growth effects)",
            "clipping_adjustment": float(clipping_adjustment),
            "reconciled_total": reconciled_total,
            "predicted_total": predicted_total,
            "residual_diff": float(predicted_total - reconciled_total),
        }

        direction_word = "higher" if diff_total >= 0 else "lower"
        if non_clock_factors:
            top1 = non_clock_factors[0]
            top1_dir = "upward" if top1["contribution"] >= 0 else "downward"
            reason_clause = (
                f"The strongest model driver relative to the training baseline is "
                f"{top1['label'].lower()} ({top1['contribution']:+.0f} rentals, {top1_dir} pressure)"
            )
            if len(non_clock_factors) > 1:
                top2 = non_clock_factors[1]
                reason_clause += (
                    f", followed by {top2['label'].lower()} ({top2['contribution']:+.0f} rentals)."
                )
            else:
                reason_clause += "."
        else:
            reason_clause = "Demand drivers align closely with historical norms."

        day_narrative = (
            f"Expected demand on {target_day.strftime('%Y-%m-%d')} is {predicted_total:,.0f} rentals, "
            f"which is {abs(pct_diff):.1f}% {direction_word} ({diff_total:+,.0f} rentals) than a {comp_label} "
            f"({comp_day_total:,.0f} rentals). {reason_clause}"
        )

        # Comparable hour averages from training data (matching workingday + season if available)
        comp_hr_season = (
            train_obs[(train_obs["workingday"] == is_working) & (train_obs["season"] == season_val)]
            .groupby("hr")[TARGET_COLUMN]
            .mean()
            .to_dict()
        )
        comp_hr_all = (
            train_obs[train_obs["workingday"] == is_working]
            .groupby("hr")[TARGET_COLUMN]
            .mean()
            .to_dict()
        )

        # Top 3 peak hours
        hr_order = np.argsort(preds)[::-1][:3]
        peak_explanations: List[Dict[str, Any]] = []
        for rank, idx in enumerate(hr_order, start=1):
            ts = X_day.index[idx]
            hr = int(ts.hour)
            pred_hr = float(preds[idx])
            comp_hr_val = float(comp_hr_season.get(hr, comp_hr_all.get(hr, self.expected_hourly_value)))
            hr_diff = pred_hr - comp_hr_val
            hr_factors = self.aggregate_plain_contributions(shap_df.iloc[idx], X_day.iloc[idx], top_k=3)

            hr_label = format_hour_dual(hr)
            lead = hr_factors[0] if hr_factors else None
            if lead:
                hr_text = (
                    f"Demand is expected to peak at {hr_label} with approximately {pred_hr:.0f} rentals "
                    f"({hr_diff:+.0f} vs. comparable historical hour of {comp_hr_val:.0f}). "
                    f"The strongest model contribution comes from {lead['label'].lower()} "
                    f"({lead['contribution']:+.0f} rentals relative to model baseline)."
                )
            else:
                hr_text = f"Demand is expected to reach {pred_hr:.0f} rentals at {hr_label}."

            peak_explanations.append(
                {
                    "rank": rank,
                    "hr": hr,
                    "hour_label": hr_label,
                    "timestamp": str(ts),
                    "predicted_rentals": pred_hr,
                    "comparable_hour_avg": comp_hr_val,
                    "difference_vs_comparable": hr_diff,
                    "top_factors": hr_factors,
                    "plain_explanation": hr_text,
                }
            )

        shap_vs_perm = self.compare_shap_vs_permutation(
            shap_df, getattr(self.model, "feature_importances_", {})
        )
        how_text = (
            "The Recommended Forecasting Approach learns repeating patterns across daily schedules "
            "(hour, weekday, season, public holiday), recent rental activity, and weather conditions "
            "(using prior-evening weather history in historical evaluation or active scenario inputs in simulation mode)."
            if getattr(self.model.feature_config, "include_weather", False)
            else "The Recommended Forecasting Approach learns repeating patterns across calendar schedules "
            "(hour, weekday, season, public holiday) and recent rental activity."
        )

        return {
            "model_key": self.model.model_key,
            "model_name": self.model.display_name,
            "explanation_method": "Factor Impact Breakdown (Recommended Forecasting Approach)",
            "how_model_predicts": how_text,
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "forecast_origin": str(forecast_origin),
            "predicted_total": predicted_total,
            "raw_unclipped_total": raw_unclipped_total,
            "clipping_adjustment": float(clipping_adjustment),
            "comparable_day_total": comp_day_total,
            "comparable_day_label": comp_label,
            "difference_total": diff_total,
            "pct_difference": pct_diff,
            "model_baseline_daily_expected": float(self.expected_hourly_value * 24.0),
            "model_baseline_label": "Model's Overall Historical Starting Baseline",
            "reference_comparison_note": (
                "Two distinct reference points are shown: (A) Similar-Day Reference is the average of similar historical days "
                "(used for the daily percentage difference); (B) Model Starting Baseline is the model's average historical "
                "output, from which each factor adds or subtracts expected rentals."
            ),
            "top_day_factors": non_clock_factors,
            "all_day_factors": all_grouped_factors,
            "driver_reconciliation": driver_reconciliation,
            "day_narrative": day_narrative,
            "peak_hours": peak_explanations,
            "technical_details": {
                "expected_hourly_baseline": self.expected_hourly_value,
                "raw_unclipped_total": raw_unclipped_total,
                "clipping_adjustment": float(clipping_adjustment),
                "raw_daily_shap_sums": {k: float(v) for k, v in daily_shap_sums.items()},
                "shap_vs_permutation": shap_vs_perm,
                "hourly_shap_table": shap_df.round(2),
                "feature_values_table": X_day.round(3),
            },
        }
