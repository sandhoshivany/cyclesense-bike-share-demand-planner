"""Faithful explanation generator for the Seasonal-Naive Baseline model."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.baseline import SeasonalNaiveBaseline
from src.models.hourly_mean import HourlyMeanBaseline
from src.utils.config import TARGET_COLUMN
from src.utils.formatting import format_hour_dual


class BaselineExplainer:
    """Derives exact numerical explanations from the previous week's observations (lag_168)."""

    def __init__(self, model: SeasonalNaiveBaseline) -> None:
        if not model.is_fitted:
            raise RuntimeError("SeasonalNaiveBaseline must be fitted before explaining.")
        self.model = model

    def explain_day(
        self,
        masked_df: pd.DataFrame,
        target_date: pd.Timestamp,
        train_df: pd.DataFrame,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Explain baseline forecasts using exact t-168h values vs. comparable training averages."""
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        prev_week_day = target_day - pd.Timedelta(days=7)

        pred_df = self.model.predict_day(masked_df, target_day)
        preds = pred_df["predicted_demand"].to_numpy(dtype=float)

        is_working = int(masked_df.loc[target_day, "workingday"])
        season_val = int(masked_df.loc[target_day, "season"])

        train_obs = train_df.dropna(subset=[TARGET_COLUMN]).copy()
        train_obs["date"] = train_obs.index.normalize()
        daily_train = train_obs.groupby(["date", "workingday", "season"])[TARGET_COLUMN].sum().reset_index()

        same_season = daily_train[(daily_train["workingday"] == is_working) & (daily_train["season"] == season_val)]
        if len(same_season) >= 5:
            comp_day_total = float(same_season[TARGET_COLUMN].mean())
            comp_label = "typical comparable day in this season"
        else:
            comp_day_total = float(daily_train[daily_train["workingday"] == is_working][TARGET_COLUMN].mean())
            comp_label = "typical comparable day"

        predicted_total = float(np.sum(preds))
        diff_total = predicted_total - comp_day_total
        pct_diff = (diff_total / comp_day_total * 100.0) if comp_day_total > 0 else 0.0

        comp_hr_season = (
            train_obs[(train_obs["workingday"] == is_working) & (train_obs["season"] == season_val)]
            .groupby("hr")[TARGET_COLUMN]
            .mean()
            .to_dict()
        )

        # Quantify hourly deviations from comparable training hour averages
        hourly_deltas = []
        for idx, row in pred_df.iterrows():
            hr = int(row["hr"])
            pred_val = float(row["predicted_demand"])
            comp_val = float(
                comp_hr_season.get(
                    hr,
                    self.model.comparable_hour_means.get((is_working, hr), self.model.global_hour_means.get(hr, 0.0)),
                )
            )
            hourly_deltas.append((hr, pred_val, comp_val, pred_val - comp_val, row["lag_source"]))

        # Top contributing hours driving the day's difference from typical comparable day
        sorted_by_abs_delta = sorted(hourly_deltas, key=lambda x: abs(x[3]), reverse=True)
        top_day_factors = [
            {
                "label": f"Previous week's {format_hour_dual(hr)} observation ({prev_week_day.strftime('%b %d')})",
                "contribution": float(delta),
                "primary_feature": "lag_168",
                "hr": hr,
            }
            for hr, _, _, delta, _ in sorted_by_abs_delta[:3]
        ]

        direction_word = "higher" if diff_total >= 0 else "lower"
        wx_note = (
            " Active weather scenarios do not modify this forecast because Seasonal Naive copies rentals strictly from seven days earlier."
            if weather_override is not None
            else ""
        )
        day_narrative = (
            f"The Seasonal-Naive Baseline copies hourly rentals from one week earlier "
            f"({prev_week_day.strftime('%Y-%m-%d')}), predicting {predicted_total:,.0f} total rentals—"
            f"{abs(pct_diff):.1f}% {direction_word} ({diff_total:+,.0f}) than a {comp_label} ({comp_day_total:,.0f}).{wx_note}"
        )

        hr_order = np.argsort(preds)[::-1][:3]
        peak_explanations: List[Dict[str, Any]] = []
        for rank, idx in enumerate(hr_order, start=1):
            hr, pred_val, comp_val, hr_diff, lag_src = hourly_deltas[idx]
            hr_label = format_hour_dual(hr)
            factor = {
                "label": f"Observed demand at {hr_label} one week earlier ({prev_week_day.strftime('%Y-%m-%d')})",
                "contribution": float(hr_diff),
                "primary_feature": "lag_168",
                "lag_value": float(pred_val),
                "reference_value": float(comp_val),
            }
            hr_text = (
                f"At {hr_label}, the baseline predicts {pred_val:.0f} rentals because exact demand one week ago "
                f"({prev_week_day.strftime('%b %d')}) was {pred_val:.0f}, which is {hr_diff:+.0f} compared with the "
                f"comparable training hour average ({comp_val:.0f})."
            )
            peak_explanations.append(
                {
                    "rank": rank,
                    "hr": hr,
                    "hour_label": hr_label,
                    "timestamp": str(pred_df.loc[idx, "timestamp"]),
                    "predicted_rentals": pred_val,
                    "comparable_hour_avg": comp_val,
                    "difference_vs_comparable": hr_diff,
                    "top_factors": [factor],
                    "plain_explanation": hr_text,
                }
            )

        featured_snaive = [{**f, "prominent": True} for f in top_day_factors]
        other_snaive = float(predicted_total - comp_day_total - sum(f["contribution"] for f in featured_snaive))
        snaive_reconciled = comp_day_total + sum(f["contribution"] for f in featured_snaive) + other_snaive
        driver_reconciliation = {
            "is_additive": True,
            "model_baseline": comp_day_total,
            "model_baseline_label": f"Typical Comparable Historical Day ({comp_label})",
            "featured_drivers": featured_snaive,
            "other_factors": other_snaive,
            "other_factors_label": "Other factors (remaining 21 hours vs. typical historical hour averages)",
            "clipping_adjustment": 0.0,
            "reconciled_total": float(snaive_reconciled),
            "predicted_total": predicted_total,
            "residual_diff": float(predicted_total - snaive_reconciled),
        }

        return {
            "model_key": self.model.model_key,
            "model_name": self.model.display_name,
            "explanation_method": "Last-Week Same-Hour Reference Rule",
            "how_model_predicts": (
                "Seasonal-Naive predicts each hour tomorrow using the exact rental count observed at the "
                "same hour seven days earlier, with no machine-learning parameters."
            ),
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "forecast_origin": str(forecast_origin),
            "predicted_total": predicted_total,
            "comparable_day_total": comp_day_total,
            "comparable_day_label": comp_label,
            "difference_total": diff_total,
            "pct_difference": pct_diff,
            "model_baseline_daily_expected": comp_day_total,
            "model_baseline_label": f"Typical Similar-Day Historical Average (vs. {prev_week_day.strftime('%Y-%m-%d')} lookup)",
            "reference_comparison_note": (
                f"The Seasonal-Naive forecast equals the exact rental count recorded on {prev_week_day.strftime('%Y-%m-%d')}. "
                "Differences above or below typical demand are measured against the average of similar historical days."
            ),
            "top_day_factors": top_day_factors,
            "all_day_factors": top_day_factors,
            "driver_reconciliation": driver_reconciliation,
            "day_narrative": day_narrative,
            "peak_hours": peak_explanations,
            "technical_details": {
                "reference_date_used": prev_week_day.strftime("%Y-%m-%d"),
                "hourly_lookup_table": pred_df[["hr", "predicted_demand", "lag_source"]],
            },
        }


class HourlyMeanExplainer:
    """Direct non-ML reference explanation for HourlyMeanBaseline."""

    def __init__(self, model: HourlyMeanBaseline) -> None:
        if not model.is_fitted:
            raise RuntimeError("HourlyMeanBaseline must be fitted before explaining.")
        self.model = model

    def explain_day(
        self,
        masked_df: pd.DataFrame,
        target_date: pd.Timestamp,
        train_df: pd.DataFrame,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        pred_df = self.model.predict_day(masked_df, target_day)
        preds = pred_df["predicted_demand"].to_numpy(dtype=float)

        is_working = int(masked_df.loc[target_day, "workingday"])
        predicted_total = float(np.sum(preds))

        # Global all-day average baseline across training hours (ignoring workingday differentiation)
        global_day_total = float(sum(self.model.global_hour_means.get(h, self.model.overall_mean) for h in range(24)))
        diff_total = predicted_total - global_day_total
        pct_diff = (diff_total / global_day_total * 100.0) if global_day_total > 0 else 0.0

        schedule_label = "Working-day commuter average" if is_working == 1 else "Weekend/holiday leisure average"
        top_day_factors = [
            {
                "label": schedule_label,
                "contribution": float(diff_total),
                "primary_feature": "workingday",
            }
        ]
        direction_word = "higher" if diff_total >= 0 else "lower"
        day_narrative = (
            f"The Hourly Mean Reference predicts {predicted_total:,.0f} total rentals using historical averages "
            f"matched to the day's schedule ({schedule_label})—{abs(pct_diff):.1f}% {direction_word} "
            f"({diff_total:+,.0f}) than the overall all-day training average ({global_day_total:,.0f})."
        )

        hr_order = np.argsort(preds)[::-1][:3]
        peak_explanations: List[Dict[str, Any]] = []
        for rank, idx in enumerate(hr_order, start=1):
            hr = int(pred_df.loc[idx, "hr"])
            pred_val = float(preds[idx])
            global_hr = float(self.model.global_hour_means.get(hr, pred_val))
            hr_diff = pred_val - global_hr
            hr_label = format_hour_dual(hr)
            factor = {
                "label": f"{schedule_label} at {hr_label}",
                "contribution": float(hr_diff),
                "primary_feature": "workingday",
            }
            hr_text = (
                f"At {hr_label}, historical records for this schedule type average {pred_val:.0f} rentals "
                f"({hr_diff:+.0f} compared with the overall {hr_label} average of {global_hr:.0f})."
            )
            peak_explanations.append(
                {
                    "rank": rank,
                    "hr": hr,
                    "hour_label": hr_label,
                    "timestamp": str(pred_df.loc[idx, "timestamp"]),
                    "predicted_rentals": pred_val,
                    "comparable_hour_avg": global_hr,
                    "difference_vs_comparable": hr_diff,
                    "top_factors": [factor],
                    "plain_explanation": hr_text,
                }
            )

        return {
            "model_key": self.model.model_key,
            "model_name": self.model.display_name,
            "explanation_method": "Direct Historical Hour-by-Schedule Lookup",
            "how_model_predicts": (
                "Hourly Mean Reference forecasts each hour as the historical training-period average for that "
                "hour of day and working-day vs. weekend/holiday schedule, without recent demand lags."
            ),
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "forecast_origin": str(forecast_origin),
            "predicted_total": predicted_total,
            "comparable_day_total": global_day_total,
            "comparable_day_label": "all-day historical training average",
            "difference_total": diff_total,
            "pct_difference": pct_diff,
            "model_baseline_daily_expected": global_day_total,
            "model_baseline_label": "Overall Historical 24-Hour Training Average",
            "reference_comparison_note": (
                "Contributions reflect the difference between schedule-matched hourly historical averages "
                "(working day vs. weekend/holiday) and overall hourly averages."
            ),
            "top_day_factors": top_day_factors,
            "all_day_factors": top_day_factors,
            "day_narrative": day_narrative,
            "peak_hours": peak_explanations,
            "technical_details": {
                "hourly_lookup_table": pred_df[["hr", "predicted_demand"]],
            },
        }
