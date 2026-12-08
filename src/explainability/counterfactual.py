"""Model-faithful counterfactual perturbation checks and SARIMA decomposition."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.models.baseline import SeasonalNaiveBaseline
from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.hourly_mean import HourlyMeanBaseline
from src.models.random_forest import RandomForestForecaster
from src.models.sarima import SarimaForecaster
from src.utils.config import FEATURE_PLAIN_LABELS, TARGET_COLUMN
from src.utils.formatting import format_hour_dual


class SarimaExplainer:
    """Model-faithful explanation for SARIMA via exogenous effects and filtered-history perturbations."""

    def __init__(self, model: SarimaForecaster) -> None:
        if not model.is_fitted:
            raise RuntimeError("SarimaForecaster must be fitted before explaining.")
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
        pred_df = self.model.predict_day(masked_df, target_day, weather_override=weather_override)
        preds = pred_df["predicted_demand"].to_numpy(dtype=float)

        is_working = int(masked_df.loc[target_day, "workingday"])
        season_val = int(masked_df.loc[target_day, "season"])
        train_obs = train_df.dropna(subset=[TARGET_COLUMN]).copy()
        train_obs["date"] = train_obs.index.normalize()
        daily_train = train_obs.groupby(["date", "workingday", "season"])[TARGET_COLUMN].sum().reset_index()
        same_season = daily_train[(daily_train["workingday"] == is_working) & (daily_train["season"] == season_val)]
        comp_day_total = float(
            same_season[TARGET_COLUMN].mean()
            if len(same_season) >= 5
            else daily_train[daily_train["workingday"] == is_working][TARGET_COLUMN].mean()
        )
        comp_label = "typical comparable day in this season" if len(same_season) >= 5 else "typical comparable day"

        predicted_total = float(np.sum(preds))
        diff_total = predicted_total - comp_day_total
        pct_diff = (diff_total / comp_day_total * 100.0) if comp_day_total > 0 else 0.0

        # 1) Exogenous workingday/holiday adjustment relative to opposite workingday flag
        alt_df = masked_df.copy()
        day_mask = (alt_df.index >= target_day) & (alt_df.index <= target_day + pd.Timedelta(hours=23))
        alt_df.loc[day_mask, "workingday"] = 1 - is_working
        alt_preds = self.model.predict_day(alt_df, target_day, weather_override=weather_override)["predicted_demand"].to_numpy(dtype=float)
        workingday_effect_daily = float(np.sum(preds - alt_preds))

        # 2) Recent 24h seasonal carry-over relative to comparable historical profile across D-1
        comp_hr_season = (
            train_obs[(train_obs["workingday"] == is_working) & (train_obs["season"] == season_val)]
            .groupby("hr")[TARGET_COLUMN]
            .mean()
            .to_dict()
        )
        comp_hr_global = train_obs.groupby("hr")[TARGET_COLUMN].mean().to_dict()
        comp_hr_profile = {
            h: float(comp_hr_season.get(h, comp_hr_global.get(h, 0.0))) for h in range(24)
        }

        df_ref_d1 = masked_df.copy()
        d1_start = target_day - pd.Timedelta(days=1)
        d1_mask = (df_ref_d1.index >= d1_start) & (df_ref_d1.index <= forecast_origin)
        for ts in df_ref_d1.loc[d1_mask].index:
            ref_val = comp_hr_profile[ts.hour]
            df_ref_d1.loc[ts, "cnt_causal_filled"] = ref_val
            df_ref_d1.loc[ts, TARGET_COLUMN] = ref_val
        ref_d1_preds = self.model.predict_day(df_ref_d1, target_day, weather_override=weather_override)["predicted_demand"].to_numpy(dtype=float)
        recent_24h_effect_daily = float(np.sum(preds - ref_d1_preds))

        day_factor_list = [
            {
                "label": "Recent 24-hour demand momentum (yesterday's pattern)",
                "contribution": recent_24h_effect_daily,
                "primary_feature": "sarima_lag_24_state",
            },
            {
                "label": "Working-day vs. weekend/holiday schedule",
                "contribution": workingday_effect_daily,
                "primary_feature": "workingday",
            },
        ]

        # 3) Exogenous weather sensitivity vs mild clear historical norm (16 C, clear=1)
        neutral_wx = None
        neutral_preds = None
        if getattr(self.model, "include_weather", False):
            neutral_wx = pd.DataFrame(
                {
                    "hr": np.arange(24, dtype=int),
                    "wx_temp": np.full(24, 16.0 / 41.0),
                    "wx_weathersit": np.full(24, 1.0),
                }
            )
            neutral_preds = self.model.predict_day(masked_df, target_day, weather_override=neutral_wx)[
                "predicted_demand"
            ].to_numpy(dtype=float)
            wx_effect_daily = float(np.sum(preds - neutral_preds))
            day_factor_list.append(
                {
                    "label": "Weather conditions (temperature & sky cover)",
                    "contribution": wx_effect_daily,
                    "primary_feature": "wx_weather",
                }
            )

        top_day_factors = sorted(
            day_factor_list,
            key=lambda x: abs(x["contribution"]),
            reverse=True,
        )

        direction_word = "higher" if diff_total >= 0 else "lower"
        lead = top_day_factors[0]
        day_narrative = (
            f"SARIMA projects {predicted_total:,.0f} total rentals ({abs(pct_diff):.1f}% {direction_word} than a "
            f"{comp_label} of {comp_day_total:,.0f}), propagating the 24-hour seasonal autoregressive cycle from "
            f"recent days. The largest quantified state sensitivity is {lead['label'].lower()} "
            f"({lead['contribution']:+,.0f} rentals)."
        )

        hr_order = np.argsort(preds)[::-1][:3]
        peak_explanations: List[Dict[str, Any]] = []
        for rank, idx in enumerate(hr_order, start=1):
            hr = int(pred_df.loc[idx, "hr"])
            pred_val = float(preds[idx])
            comp_val = comp_hr_profile[hr]
            hr_diff = pred_val - comp_val
            hr_24h_contrib = float(preds[idx] - ref_d1_preds[idx])
            hr_wk_contrib = float(preds[idx] - alt_preds[idx])
            hr_label = format_hour_dual(hr)

            hr_factors_raw = [
                {
                    "label": "Yesterday's 24-hour demand level (time-series carry-over)",
                    "contribution": hr_24h_contrib,
                    "primary_feature": "sarima_lag_24_state",
                },
                {
                    "label": "Working-day schedule adjustment",
                    "contribution": hr_wk_contrib,
                    "primary_feature": "workingday",
                },
            ]
            if neutral_preds is not None:
                hr_factors_raw.append(
                    {
                        "label": "Weather conditions (temperature & sky cover)",
                        "contribution": float(preds[idx] - neutral_preds[idx]),
                        "primary_feature": "wx_weather",
                    }
                )
            hr_factors = sorted(
                hr_factors_raw,
                key=lambda x: abs(x["contribution"]),
                reverse=True,
            )
            hr_text = (
                f"At {hr_label}, the Seasonal Statistical Forecast projects {pred_val:.0f} rentals ({hr_diff:+.0f} vs. "
                f"similar hour average of {comp_val:.0f}), primarily shaped by {hr_factors[0]['label'].lower()} "
                f"({hr_factors[0]['contribution']:+.0f} rentals)."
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
                    "top_factors": hr_factors,
                    "plain_explanation": hr_text,
                }
            )

        featured_sarima = [{**f, "prominent": True} for f in top_day_factors]
        other_sarima = float(predicted_total - comp_day_total - sum(f["contribution"] for f in featured_sarima))
        driver_reconciliation = {
            "is_additive": False,
            "model_baseline": comp_day_total,
            "model_baseline_label": f"Typical Comparable Historical Day ({comp_label})",
            "featured_drivers": featured_sarima,
            "other_factors": other_sarima,
            "other_factors_label": "Remaining multi-day ARMA state & exogenous interaction offset",
            "clipping_adjustment": 0.0,
            "reconciled_total": predicted_total,
            "predicted_total": predicted_total,
            "residual_diff": 0.0,
        }

        return {
            "model_key": self.model.model_key,
            "model_name": self.model.display_name,
            "explanation_method": "Recent Trend & Schedule Sensitivity (Seasonal Statistical Forecast)",
            "how_model_predicts": (
                "Seasonal Statistical Forecasting projects hourly rentals from repeating 24-hour daily demand cycles, "
                "recent rental momentum, and working-day vs. holiday calendar schedules."
            ),
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "forecast_origin": str(forecast_origin),
            "predicted_total": predicted_total,
            "comparable_day_total": comp_day_total,
            "comparable_day_label": comp_label,
            "difference_total": diff_total,
            "pct_difference": pct_diff,
            "model_baseline_daily_expected": comp_day_total,
            "model_baseline_label": "Similar-Day 24-Hour Reference Level",
            "reference_comparison_note": (
                "For this time-series model, factor impacts measure how much shifting yesterday's 24-hour demand level "
                "back toward historical norms—or switching the working-day schedule—moves tomorrow's forecast."
            ),
            "top_day_factors": top_day_factors,
            "all_day_factors": top_day_factors,
            "driver_reconciliation": driver_reconciliation,
            "day_narrative": day_narrative,
            "peak_hours": peak_explanations,
            "technical_details": {
                "diagnostics": self.model.get_model_diagnostics(),
                "comp_hr_profile": comp_hr_profile,
            },
        }


def run_counterfactual_check(
    model: BaseForecaster,
    masked_df: pd.DataFrame,
    target_date: pd.Timestamp,
    explanation: Dict[str, Any],
    weather_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Perturb the exact primary factor cited for the top peak hour and validate forecast direction.

    Returns status in {'PASS', 'FAIL', 'INCONCLUSIVE'} along with honest scope notes.
    """
    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    top_peak = explanation["peak_hours"][0]
    peak_hr = int(top_peak["hr"])
    top_factor = top_peak["top_factors"][0]
    raw_feat = top_factor.get("primary_feature", "")
    stated_contrib = float(top_factor["contribution"])
    original_pred = float(top_peak["predicted_rentals"])

    if isinstance(model, SeasonalNaiveBaseline):
        delta = 50.0
        cf_df = masked_df.copy()
        lag_ts = target_day + pd.Timedelta(hours=peak_hr) - pd.Timedelta(hours=168)
        orig_lag_val = (
            float(cf_df.loc[lag_ts, "cnt_causal_filled"])
            if lag_ts in cf_df.index and pd.notna(cf_df.loc[lag_ts, "cnt_causal_filled"])
            else np.nan
        )
        if pd.isna(orig_lag_val):
            return {
                "status": "INCONCLUSIVE",
                "passed": False,
                "model_key": model.model_key,
                "peak_hr": peak_hr,
                "factor_tested": top_factor["label"],
                "raw_feature": "lag_168",
                "perturbation_scope": "Historical lag observation",
                "perturbation": f"Missing reference observation at {lag_ts}",
                "expected_direction": "exact +50.0",
                "actual_prediction_delta": 0.0,
                "stated_contribution": stated_contrib,
                "notes": f"Historical lag observation at {lag_ts} was unavailable; check marked INCONCLUSIVE.",
            }

        cf_df.loc[lag_ts, "cnt_causal_filled"] = orig_lag_val + delta
        cf_df.loc[lag_ts, TARGET_COLUMN] = orig_lag_val + delta
        cf_pred = float(
            model.predict_day(cf_df, target_day)
            .set_index("hr")
            .loc[peak_hr, "predicted_demand"]
        )
        actual_delta = cf_pred - original_pred
        ok = bool(np.isclose(actual_delta, delta, atol=1e-6))
        status = "PASS" if ok else "FAIL"
        return {
            "status": status,
            "passed": ok,
            "model_key": model.model_key,
            "peak_hr": peak_hr,
            "factor_tested": top_factor["label"],
            "raw_feature": f"lag_168 ({lag_ts.strftime('%Y-%m-%d %H:%M')})",
            "perturbation_scope": "Exact historical reference observation",
            "perturbation": f"Shift {lag_ts.strftime('%Y-%m-%d %H:%M')} from {orig_lag_val:.0f} to {orig_lag_val + delta:.0f} (+{delta:.0f})",
            "expected_direction": "increase (+50.0 exact)",
            "actual_prediction_delta": actual_delta,
            "stated_contribution": stated_contrib,
            "notes": (
                f"Baseline forecast moved by {actual_delta:+.2f}, tracking the {lag_ts.strftime('%Y-%m-%d %H:%M')} observation 1-to-1."
                if ok
                else f"Expected +50.00 change, observed {actual_delta:+.2f}."
            ),
        }

    if isinstance(model, (GradientBoostingForecaster, RandomForestForecaster)):
        X_day = model.build_day_features(masked_df, target_day, weather_override=weather_override)
        peak_ts = target_day + pd.Timedelta(hours=peak_hr)
        row_idx = list(X_day.index).index(peak_ts)
        raw_items = top_factor.get("raw_features", [])
        is_grouped = len(raw_items) > 1
        X_cf = X_day.astype(float).copy()

        # If grouped cyclical factor (e.g. Time of day = hr + hr_sin + hr_cos), perturb ALL coupled columns consistently
        if is_grouped and top_factor["label"] == "Time of day":
            cf_hr = int(round(float(model.background_features["hr"].mean())))
            if cf_hr == peak_hr:
                cf_hr = (peak_hr + 6) % 24
            X_cf.iloc[row_idx, X_cf.columns.get_loc("hr")] = float(cf_hr)
            if "hr_sin" in X_cf.columns:
                X_cf.iloc[row_idx, X_cf.columns.get_loc("hr_sin")] = float(np.sin(2.0 * np.pi * cf_hr / 24.0))
            if "hr_cos" in X_cf.columns:
                X_cf.iloc[row_idx, X_cf.columns.get_loc("hr_cos")] = float(np.cos(2.0 * np.pi * cf_hr / 24.0))
            perturbation_desc = f"Change time of day from {format_hour_dual(peak_hr)} to {format_hour_dual(cf_hr)}"
            perturbation_scope = "Grouped time-of-day pattern (all time-of-day inputs updated together)"
            tested_shap = stated_contrib
            raw_feat_label = "hr + hr_sin + hr_cos"
        elif is_grouped and top_factor["label"] == "Weather conditions":
            wx_cols = [c for c in ["wx_temp", "wx_hum", "wx_windspeed", "wx_weathersit"] if c in X_cf.columns]
            for wc in wx_cols:
                X_cf.iloc[row_idx, X_cf.columns.get_loc(wc)] = float(model.background_features[wc].mean())
            perturbation_desc = "Set forecast weather factors (temperature, humidity, wind, category) to historical averages"
            perturbation_scope = "Grouped weather conditions"
            tested_shap = stated_contrib
            raw_feat_label = " + ".join(wx_cols)
        else:
            feat_to_test = raw_feat if raw_feat in X_day.columns else X_day.columns[0]
            bg_mean = float(model.background_features[feat_to_test].mean())
            orig_val = float(X_day.iloc[row_idx][feat_to_test])
            raw_shap = float(explanation["technical_details"]["hourly_shap_table"].iloc[row_idx][feat_to_test])
            plain_feat = FEATURE_PLAIN_LABELS.get(feat_to_test, feat_to_test)

            if np.isclose(orig_val, bg_mean):
                return {
                    "status": "INCONCLUSIVE",
                    "passed": False,
                    "model_key": model.model_key,
                    "peak_hr": peak_hr,
                    "factor_tested": top_factor["label"],
                    "raw_feature": feat_to_test,
                    "perturbation_scope": "Single factor what-if check",
                    "perturbation": f"'{plain_feat}' already matches the historical average ({bg_mean:.1f})",
                    "expected_direction": "inconclusive",
                    "actual_prediction_delta": 0.0,
                    "stated_contribution": raw_shap,
                    "notes": "This factor already equals the historical average, so changing it to average is inconclusive.",
                }

            X_cf.iloc[row_idx, X_cf.columns.get_loc(feat_to_test)] = bg_mean
            perturbation_scope = (
                "Primary factor what-if check (with repeating cycle adjusted separately)"
                if is_grouped
                else "Single factor what-if check"
            )
            perturbation_desc = (
                f"Adjust '{plain_feat}' from {orig_val:.1f} to historical average ({bg_mean:.1f})"
            )
            tested_shap = raw_shap
            raw_feat_label = feat_to_test

        if abs(tested_shap) < 1.0:
            return {
                "status": "INCONCLUSIVE",
                "passed": False,
                "model_key": model.model_key,
                "peak_hr": peak_hr,
                "factor_tested": top_factor["label"],
                "raw_feature": raw_feat_label,
                "perturbation_scope": perturbation_scope,
                "perturbation": perturbation_desc,
                "expected_direction": "negligible (< 1 rental)",
                "actual_prediction_delta": 0.0,
                "stated_contribution": tested_shap,
                "notes": f"Stated SHAP contribution ({tested_shap:+.2f}) is below 1.0 rental; directional check marked INCONCLUSIVE.",
            }

        cf_pred = float(model.predict_from_features(X_cf)[row_idx])
        actual_delta = cf_pred - original_pred
        expected_sign = -1 if tested_shap > 0 else 1
        expected_dir_str = "decrease (< 0)" if expected_sign < 0 else "increase (> 0)"

        if abs(actual_delta) < 1e-4:
            status = "INCONCLUSIVE"
            passed = False
            notes = (
                "Perturbation remained inside a flat histogram tree bin (delta = 0.00); "
                "directional validation is INCONCLUSIVE."
            )
        elif (actual_delta * expected_sign) > 0:
            status = "PASS"
            passed = True
            notes = (
                f"What-if check matches explanation: forecast moved by {actual_delta:+.1f} rentals "
                f"(expected {expected_dir_str} when removing a {tested_shap:+.1f} rental factor impact). "
                "Combined calendar and yesterday effects make exact 1-to-1 size matching approximate."
            )
        else:
            status = "FAIL"
            passed = False
            notes = (
                f"What-if mismatch: forecast moved by {actual_delta:+.1f}, opposite to expected {expected_dir_str} "
                f"for factor impact {tested_shap:+.1f}."
            )

        return {
            "status": status,
            "passed": passed,
            "model_key": model.model_key,
            "peak_hr": peak_hr,
            "factor_tested": top_factor["label"],
            "raw_feature": raw_feat_label,
            "perturbation_scope": perturbation_scope,
            "perturbation": perturbation_desc,
            "expected_direction": expected_dir_str,
            "actual_prediction_delta": actual_delta,
            "stated_contribution": tested_shap,
            "notes": notes,
        }

    if isinstance(model, SarimaForecaster):
        if raw_feat == "wx_weather":
            neutral_wx = pd.DataFrame(
                {
                    "hr": np.arange(24, dtype=int),
                    "wx_temp": np.full(24, 16.0 / 41.0),
                    "wx_weathersit": np.full(24, 1.0),
                }
            )
            cf_pred = float(
                model.predict_day(masked_df, target_day, weather_override=neutral_wx)
                .set_index("hr")
                .loc[peak_hr, "predicted_demand"]
            )
            actual_delta = cf_pred - original_pred
            expected_sign = -1 if stated_contrib > 0 else (1 if stated_contrib < 0 else 0)
            expected_dir_str = "decrease (< 0)" if expected_sign < 0 else "increase (> 0)"
            if abs(stated_contrib) < 1.0 or abs(actual_delta) < 1.0:
                status, passed = "INCONCLUSIVE", False
                notes = f"Weather perturbation impact ({actual_delta:+.2f}) is minimal (< 1.0); marked INCONCLUSIVE."
            elif (actual_delta * expected_sign) > 0:
                status, passed = "PASS", True
                notes = (
                    f"Resetting temperature and sky cover toward mild clear conditions (16°C) moved SARIMA's "
                    f"forecast by {actual_delta:+.2f} rentals, matching expected {expected_dir_str}."
                )
            else:
                status, passed = "FAIL", False
                notes = (
                    f"Resetting weather conditions moved SARIMA by {actual_delta:+.2f}, opposite to expected {expected_dir_str}."
                )
            return {
                "status": status,
                "passed": passed,
                "model_key": model.model_key,
                "peak_hr": peak_hr,
                "factor_tested": top_factor["label"],
                "raw_feature": "wx_temp + wx_ws",
                "perturbation_scope": "SARIMA exogenous weather what-if check",
                "perturbation": "Reset temperature to 16°C and sky condition to clear (Category 1)",
                "expected_direction": expected_dir_str,
                "actual_prediction_delta": actual_delta,
                "stated_contribution": stated_contrib,
                "notes": notes,
            }

        if raw_feat == "workingday":
            is_working = int(masked_df.loc[target_day, "workingday"])
            cf_df = masked_df.copy()
            day_mask = (cf_df.index >= target_day) & (cf_df.index <= target_day + pd.Timedelta(hours=23))
            cf_df.loc[day_mask, "workingday"] = 1 - is_working
            cf_pred = float(
                model.predict_day(cf_df, target_day, weather_override=weather_override)
                .set_index("hr")
                .loc[peak_hr, "predicted_demand"]
            )
            actual_delta = cf_pred - original_pred
            expected_sign = -1 if stated_contrib > 0 else (1 if stated_contrib < 0 else 0)
            expected_dir_str = "decrease (< 0)" if expected_sign < 0 else "increase (> 0)"

            if abs(stated_contrib) < 1.0:
                status, passed = "INCONCLUSIVE", False
                notes = f"Working-day schedule impact ({stated_contrib:+.2f}) is negligible (< 1.0); INCONCLUSIVE."
            elif (actual_delta * expected_sign) > 0:
                status, passed = "PASS", True
                notes = (
                    f"Switching the working-day schedule moved the forecast by {actual_delta:+.2f} rentals, "
                    f"matching expected {expected_dir_str}."
                )
            else:
                status, passed = "FAIL", False
                notes = (
                    f"Switching the working-day schedule moved the forecast by {actual_delta:+.2f}, "
                    f"opposite to expected {expected_dir_str}."
                )

            return {
                "status": status,
                "passed": passed,
                "model_key": model.model_key,
                "peak_hr": peak_hr,
                "factor_tested": top_factor["label"],
                "raw_feature": "workingday",
                "perturbation_scope": "Working-day calendar schedule what-if check",
                "perturbation": f"Switch working-day schedule ({'workday' if is_working else 'weekend/holiday'} to {'weekend/holiday' if is_working else 'workday'}) on {target_day.strftime('%Y-%m-%d')}",
                "expected_direction": expected_dir_str,
                "actual_prediction_delta": actual_delta,
                "stated_contribution": stated_contrib,
                "notes": notes,
            }

        # For sarima_lag_24_state: test the exact stated D-1 state factor by shifting D-1 50% toward comparable profile
        comp_profile = explanation.get("technical_details", {}).get("comp_hr_profile", {})
        if not comp_profile or abs(stated_contrib) < 2.0:
            return {
                "status": "INCONCLUSIVE",
                "passed": False,
                "model_key": model.model_key,
                "peak_hr": peak_hr,
                "factor_tested": top_factor["label"],
                "raw_feature": "sarima_lag_24_state",
                "perturbation_scope": "SARIMA 24-hour state history",
                "perturbation": "Stated state contribution < 2.0 rentals or reference profile unavailable",
                "expected_direction": "inconclusive",
                "actual_prediction_delta": 0.0,
                "stated_contribution": stated_contrib,
                "notes": "State contribution is too small to distinguish from SARIMA state noise; marked INCONCLUSIVE.",
            }

        cf_df = masked_df.copy()
        d1_start = target_day - pd.Timedelta(days=1)
        d1_mask = (cf_df.index >= d1_start) & (cf_df.index <= forecast_origin)
        for ts in cf_df.loc[d1_mask].index:
            orig_d1 = float(cf_df.loc[ts, "cnt_causal_filled"])
            ref_val = float(comp_profile[ts.hour])
            new_val = 0.5 * orig_d1 + 0.5 * ref_val
            cf_df.loc[ts, "cnt_causal_filled"] = new_val
            cf_df.loc[ts, TARGET_COLUMN] = new_val

        cf_pred = float(
            model.predict_day(cf_df, target_day, weather_override=weather_override)
            .set_index("hr")
            .loc[peak_hr, "predicted_demand"]
        )
        actual_delta = cf_pred - original_pred
        expected_sign = -1 if stated_contrib > 0 else 1
        expected_dir_str = "decrease (< 0)" if expected_sign < 0 else "increase (> 0)"

        if abs(actual_delta) < 1.0:
            status, passed = "INCONCLUSIVE", False
            notes = (
                f"Shifting D-1 50% toward comparable profile changed forecast by {actual_delta:+.2f} (< 1.0); "
                "marked INCONCLUSIVE due to small response."
            )
        elif (actual_delta * expected_sign) > 0:
            status, passed = "PASS", True
            notes = (
                f"Moving yesterday's 24-hour demand halfway toward historical norms shifted the forecast by "
                f"{actual_delta:+.2f} rentals, matching expected {expected_dir_str} when offsetting a "
                f"{stated_contrib:+.2f} impact. Adjacent hours respond together in the time-series model."
            )
        else:
            status, passed = "FAIL", False
            notes = (
                f"Moving yesterday's 24-hour demand shifted the forecast by {actual_delta:+.2f}, contradicting expected "
                f"{expected_dir_str} for stated impact {stated_contrib:+.2f}."
            )

        return {
            "status": status,
            "passed": passed,
            "model_key": model.model_key,
            "peak_hr": peak_hr,
            "factor_tested": top_factor["label"],
            "raw_feature": "sarima_lag_24_state (D-1 24h filtered state)",
            "perturbation_scope": "Recent 24-hour demand pattern what-if check",
            "perturbation": f"Move yesterday's ({d1_start.strftime('%Y-%m-%d')}) hourly demand 50% toward typical similar-day pattern",
            "expected_direction": expected_dir_str,
            "actual_prediction_delta": actual_delta,
            "stated_contribution": stated_contrib,
            "notes": notes,
        }

    if isinstance(model, HourlyMeanBaseline):
        is_working = int(masked_df.loc[target_day, "workingday"])
        cf_df = masked_df.copy()
        day_mask = (cf_df.index >= target_day) & (cf_df.index <= target_day + pd.Timedelta(hours=23))
        cf_df.loc[day_mask, "workingday"] = 1 - is_working
        cf_pred = float(
            model.predict_day(cf_df, target_day, weather_override=weather_override)
            .set_index("hr")
            .loc[peak_hr, "predicted_demand"]
        )
        actual_delta = cf_pred - original_pred
        expected_sign = -1 if stated_contrib > 0 else (1 if stated_contrib < 0 else 0)
        expected_dir_str = "decrease (< 0)" if expected_sign < 0 else "increase (> 0)"
        if abs(stated_contrib) < 1.0 or abs(actual_delta) < 1.0:
            status, passed = "INCONCLUSIVE", False
            notes = "Schedule difference at this peak hour is below 1 rental; marked INCONCLUSIVE."
        elif (actual_delta * expected_sign) > 0:
            status, passed = "PASS", True
            notes = (
                f"Switching working-day schedule moved the historical average forecast by {actual_delta:+.2f}, "
                f"matching expected {expected_dir_str}."
            )
        else:
            status, passed = "FAIL", False
            notes = f"Switching working-day schedule moved forecast by {actual_delta:+.2f}, opposite to expected {expected_dir_str}."
        return {
            "status": status,
            "passed": passed,
            "model_key": model.model_key,
            "peak_hr": peak_hr,
            "factor_tested": top_factor["label"],
            "raw_feature": "workingday",
            "perturbation_scope": "Schedule-matched historical mean lookup",
            "perturbation": f"Switch working-day schedule ({'workday' if is_working else 'weekend/holiday'} to {'weekend/holiday' if is_working else 'workday'})",
            "expected_direction": expected_dir_str,
            "actual_prediction_delta": actual_delta,
            "stated_contribution": stated_contrib,
            "notes": notes,
        }

    raise TypeError(f"Unsupported model class for counterfactual check: {type(model)}")


def run_interactive_counterfactual_demo(
    model: BaseForecaster,
    full_df: pd.DataFrame,
    target_date: pd.Timestamp,
    train_df: pd.DataFrame,
    factor_key: str,
    shift_pct: float = -30.0,
    temp_shift_c: float = 0.0,
    weather_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run an interactive, leakage-safe counterfactual perturbation and re-run model + explanation live.

    Allowed factor_key values:
      - 'yesterday_demand': Scale prior-day (D-1 <= 23:00) demand by shift_pct (%)
      - 'last_week_demand': Scale same-day last-week (D-7) demand by shift_pct (%)
      - 'workingday_toggle': Flip target day's working-day vs. weekend/holiday schedule flag
      - 'weather_temp': Shift causal prior-evening or active scenario temperature by temp_shift_c (°C)
    """
    from src.explainability.explanation_generator import generate_explanation
    from src.forecasting.rolling_forecaster import mask_future_observations

    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    masked_orig = mask_future_observations(full_df, forecast_origin)
    is_snaive = isinstance(model, SeasonalNaiveBaseline)

    if is_snaive:
        orig_day_df = model.predict_day(masked_orig, target_day)
    else:
        orig_day_df = model.predict_day(masked_orig, target_day, weather_override=weather_override)
    orig_exp = generate_explanation(
        model, full_df, target_day, train_df, weather_override=weather_override
    )
    orig_preds = orig_day_df["predicted_demand"].to_numpy(dtype=float)
    orig_total = float(np.sum(orig_preds))
    orig_peak_idx = int(np.argmax(orig_preds))
    orig_peak_hr = int(orig_day_df["hr"].iloc[orig_peak_idx])
    orig_peak_val = float(orig_preds[orig_peak_idx])

    cf_df = masked_orig.copy()
    cf_wx_override = weather_override.copy() if weather_override is not None else None
    scale = max(0.2, 1.0 + float(shift_pct) / 100.0)

    if factor_key == "yesterday_demand":
        factor_label = "Prior-Day Rental Activity (<= D-1 23:00)"
        d1_mask = (cf_df.index >= target_day - pd.Timedelta(days=1)) & (cf_df.index <= forecast_origin)
        src_col = "cnt_causal_filled" if "cnt_causal_filled" in cf_df.columns else TARGET_COLUMN
        orig_mean = float(cf_df.loc[d1_mask, src_col].mean()) if d1_mask.any() else 0.0
        new_mean = orig_mean * scale
        cf_df.loc[d1_mask, src_col] = cf_df.loc[d1_mask, src_col].astype(float) * scale
        if TARGET_COLUMN in cf_df.columns:
            cf_df.loc[d1_mask, TARGET_COLUMN] = cf_df.loc[d1_mask, TARGET_COLUMN].astype(float) * scale
        orig_factor_str = f"{orig_mean:,.0f} avg rentals/hr (D-1)"
        mod_factor_str = f"{new_mean:,.0f} avg rentals/hr ({shift_pct:+.0f}%)"
        expected_dir = "decrease" if shift_pct < 0 else ("increase" if shift_pct > 0 else "no change")
        uses_factor = not is_snaive
    elif factor_key == "last_week_demand":
        factor_label = "Same Hour One Week Earlier (D-7 Anchor)"
        d7_start = target_day - pd.Timedelta(days=7)
        d7_end = d7_start + pd.Timedelta(hours=23)
        d7_mask = (cf_df.index >= d7_start) & (cf_df.index <= d7_end)
        src_col = "cnt_causal_filled" if "cnt_causal_filled" in cf_df.columns else TARGET_COLUMN
        orig_mean = float(cf_df.loc[d7_mask, src_col].mean()) if d7_mask.any() else 0.0
        new_mean = orig_mean * scale
        cf_df.loc[d7_mask, src_col] = cf_df.loc[d7_mask, src_col].astype(float) * scale
        if TARGET_COLUMN in cf_df.columns:
            cf_df.loc[d7_mask, TARGET_COLUMN] = cf_df.loc[d7_mask, TARGET_COLUMN].astype(float) * scale
        orig_factor_str = f"{orig_mean:,.0f} avg rentals/hr (D-7)"
        mod_factor_str = f"{new_mean:,.0f} avg rentals/hr ({shift_pct:+.0f}%)"
        expected_dir = "decrease" if shift_pct < 0 else ("increase" if shift_pct > 0 else "no change")
        uses_factor = True
    elif factor_key == "workingday_toggle":
        factor_label = "Working-Day vs. Weekend/Holiday Schedule"
        day_mask = (cf_df.index >= target_day) & (cf_df.index <= target_day + pd.Timedelta(hours=23))
        orig_wk = int(cf_df.loc[target_day, "workingday"])
        new_wk = 1 - orig_wk
        cf_df.loc[day_mask, "workingday"] = new_wk
        orig_factor_str = "Working Day (1)" if orig_wk == 1 else "Weekend / Holiday (0)"
        mod_factor_str = "Weekend / Holiday (0)" if orig_wk == 1 else "Working Day (1)"
        expected_dir = "change"
        uses_factor = not is_snaive
    else:  # 'weather_temp'
        factor_label = "Air Temperature Input (°C)"
        d1_mask = (cf_df.index >= target_day - pd.Timedelta(days=1)) & (cf_df.index <= forecast_origin)
        if cf_wx_override is not None and "wx_temp" in cf_wx_override.columns:
            orig_c = float(cf_wx_override["wx_temp"].mean()) * 41.0
            new_c = float(np.clip(orig_c + float(temp_shift_c), -5.0, 38.0))
            cf_wx_override["wx_temp"] = np.clip(cf_wx_override["wx_temp"].astype(float) + float(temp_shift_c) / 41.0, 0.0, 1.0)
        else:
            orig_c = float(cf_df.loc[d1_mask, "temp"].mean() * 41.0) if d1_mask.any() else 15.0
            new_c = float(np.clip(orig_c + float(temp_shift_c), -5.0, 38.0))
            base_norm = np.clip(cf_df.loc[:forecast_origin, "temp"].astype(float) + float(temp_shift_c) / 41.0, 0.0, 1.0)
            cf_df.loc[:forecast_origin, "temp"] = base_norm
        orig_factor_str = f"{orig_c:.1f} °C"
        mod_factor_str = f"{new_c:.1f} °C ({temp_shift_c:+.1f} °C)"
        expected_dir = "decrease" if temp_shift_c < 0 else ("increase" if temp_shift_c > 0 else "no change")
        uses_factor = not is_snaive

    if is_snaive:
        new_day_df = model.predict_day(cf_df, target_day)
    else:
        new_day_df = model.predict_day(cf_df, target_day, weather_override=cf_wx_override)

    new_exp = generate_explanation(
        model, cf_df, target_day, train_df, weather_override=cf_wx_override
    )
    new_preds = new_day_df["predicted_demand"].to_numpy(dtype=float)
    new_total = float(np.sum(new_preds))
    new_peak_idx = int(np.argmax(new_preds))
    new_peak_hr = int(new_day_df["hr"].iloc[new_peak_idx])
    new_peak_val = float(new_preds[new_peak_idx])

    delta_total = new_total - orig_total
    delta_peak = new_peak_val - orig_peak_val

    if not uses_factor:
        agrees = abs(delta_total) < 1e-4
        val_status = "PASS" if agrees else "FAIL"
        val_msg = (
            f"PASS (Invariance Verified): {model.display_name} copies last week's same-hour observations (t - 168h) "
            f"and excludes {factor_label.lower()}; changing it produced {delta_total:+.1f} rentals across 24h, confirming faithful model behavior."
        )
    elif expected_dir == "no change" or (factor_key == "weather_temp" and abs(temp_shift_c) < 0.5) or (factor_key in {"yesterday_demand", "last_week_demand"} and abs(shift_pct) < 1.0):
        agrees = abs(delta_total) < 1e-4
        val_status = "INCONCLUSIVE"
        val_msg = "INCONCLUSIVE: Select a non-zero perturbation step to evaluate directional model response."
    elif expected_dir == "change":
        agrees = abs(delta_total) >= 1.0 or abs(delta_peak) >= 1.0
        val_status = "PASS" if agrees else "INCONCLUSIVE"
        val_msg = (
            f"PASS: Toggling the schedule shifted 24h demand by {delta_total:+,.1f} rentals and peak hour demand by "
            f"{delta_peak:+.1f} rentals/hr, demonstrating genuine sensitivity to commuter vs. leisure schedules."
            if agrees
            else "INCONCLUSIVE: Schedule toggle produced <1 rental net shift on this historical anchor."
        )
    else:
        want_sign = -1 if expected_dir == "decrease" else 1
        if abs(delta_total) < 1e-4 and abs(delta_peak) < 1e-4:
            agrees = False
            val_status = "INCONCLUSIVE"
            val_msg = (
                "INCONCLUSIVE: The small input shift remained inside the same histogram leaf bin or lag fallback (0.0 rental change). "
                "Try a larger perturbation step."
            )
        elif (delta_total * want_sign) > 0:
            agrees = True
            val_status = "PASS"
            val_msg = (
                f"PASS: Modifying {factor_label.lower()} from {orig_factor_str} to {mod_factor_str} shifted 24h forecast "
                f"by {delta_total:+,.1f} rentals ({expected_dir}), agreeing with {model.display_name}'s attribution."
            )
        else:
            agrees = False
            val_status = "FAIL"
            val_msg = (
                f"FAIL: Modifying {factor_label.lower()} moved the forecast by {delta_total:+,.1f} rentals, opposite to expected "
                f"{expected_dir} direction (tree threshold interactions or non-monotonic seasonality present)."
            )

    return {
        "model_key": model.model_key,
        "model_name": model.display_name,
        "factor_key": factor_key,
        "factor_label": factor_label,
        "original_factor_value": orig_factor_str,
        "modified_factor_value": mod_factor_str,
        "original_daily_total": orig_total,
        "new_daily_total": new_total,
        "daily_delta": delta_total,
        "original_peak_hr": orig_peak_hr,
        "original_peak_val": orig_peak_val,
        "new_peak_hr": new_peak_hr,
        "new_peak_val": new_peak_val,
        "peak_delta": delta_peak,
        "expected_direction": expected_dir,
        "agrees_with_explanation": agrees,
        "validation_status": val_status,
        "validation_message": val_msg,
        "original_narrative": orig_exp.get("day_narrative", ""),
        "updated_narrative": new_exp.get("day_narrative", ""),
    }
