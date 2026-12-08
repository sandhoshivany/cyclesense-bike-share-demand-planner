"""Historical Demand Anomaly Detection using pre-test IQR fences and causal rolling thresholds."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.utils.config import SEASON_MAP, TARGET_COLUMN, WEEKDAY_MAP


def _assign_period(ts: pd.Timestamp, split_info: Any) -> str:
    if ts <= split_info.train_end:
        return "Training"
    if ts <= split_info.val_end:
        return "Pre-Test Validation"
    return "Held-Out Test"


def detect_historical_anomalies(
    full_df: pd.DataFrame,
    split_info: Any,
    z_threshold: float = 2.5,
    iqr_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """Detect statistically unusual hourly and daily demand patterns using pre-test baselines only.

    Combines:
      1. Training-period (workingday, hour) IQR bounds (Q1 - k*IQR, Q3 + k*IQR)
      2. Causal 28-day same-hour rolling Z-scores (<= current timestamp)
      3. Training-period daily total quantiles (Q05 / Q95) for weekday/seasonal regime context

    Never feeds test-period observations into model training or forecasting.
    """
    obs = full_df[full_df["is_observed"] & full_df[TARGET_COLUMN].notna()].copy()

    # Baseline distributions computed strictly from pre-test training partition
    train_obs = obs.loc[obs.index <= split_info.train_end]
    grp_stats = (
        train_obs.groupby(["workingday", "hr"])[TARGET_COLUMN]
        .agg(
            ref_mean="mean",
            ref_std="std",
            ref_median="median",
            q25=lambda s: float(s.quantile(0.25)),
            q75=lambda s: float(s.quantile(0.75)),
        )
        .reset_index()
    )
    grp_stats["iqr"] = (grp_stats["q75"] - grp_stats["q25"]).clip(lower=1.0)
    grp_stats["iqr_low"] = (grp_stats["q25"] - iqr_multiplier * grp_stats["iqr"]).clip(lower=0.0)
    grp_stats["iqr_high"] = grp_stats["q75"] + iqr_multiplier * grp_stats["iqr"]

    # Causal 28-day same-(workingday, hour) rolling stats on observed records
    obs = obs.sort_index()
    obs["roll_mean_same"] = (
        obs.groupby(["workingday", "hr"])[TARGET_COLUMN]
        .transform(lambda s: s.shift(1).rolling(window=20, min_periods=5).mean())
    )
    obs["roll_std_same"] = (
        obs.groupby(["workingday", "hr"])[TARGET_COLUMN]
        .transform(lambda s: s.shift(1).rolling(window=20, min_periods=5).std())
    )

    merged = obs.reset_index().merge(grp_stats, on=["workingday", "hr"], how="left")

    # Daily totals for weekday/seasonal pattern context (computed per observed day)
    daily_tot = merged.groupby("dteday")[TARGET_COLUMN].transform("sum")
    train_daily = train_obs.groupby("dteday")[TARGET_COLUMN].sum()
    daily_q05 = float(train_daily.quantile(0.05))
    daily_q95 = float(train_daily.quantile(0.95))

    # Seasonal + hour expectation for seasonal context labeling
    seas_hr_mean = (
        train_obs.groupby(["season", "hr"])[TARGET_COLUMN].mean().rename("season_hr_mean").reset_index()
    )
    merged = merged.merge(seas_hr_mean, on=["season", "hr"], how="left")

    eff_std = merged["roll_std_same"].fillna(merged["ref_std"]).clip(lower=10.0)
    eff_mean = merged["roll_mean_same"].fillna(merged["ref_mean"])
    z_score = (merged[TARGET_COLUMN] - eff_mean) / eff_std

    high_iqr = merged[TARGET_COLUMN] > merged["iqr_high"]
    low_iqr = (merged[TARGET_COLUMN] < merged["iqr_low"]) & (merged["iqr_low"] > 0)
    high_z = z_score >= z_threshold
    low_z = z_score <= -z_threshold

    is_anom = high_iqr | low_iqr | high_z | low_z
    merged["z_score"] = z_score.round(2)
    merged["expected_demand"] = eff_mean.round(1)
    merged["deviation"] = (merged[TARGET_COLUMN] - eff_mean).round(1)
    merged["daily_total"] = daily_tot.round(0)
    merged["is_anomaly"] = is_anom
    merged["period"] = merged["timestamp"].apply(lambda ts: _assign_period(pd.Timestamp(ts), split_info))

    anomalies_df = merged[merged["is_anomaly"]].copy()

    def _classify_and_explain(row: pd.Series) -> Tuple[str, str]:
        actual = float(row[TARGET_COLUMN])
        exp_val = float(row["expected_demand"])
        z = float(row["z_score"])
        iqr_hi = float(row["iqr_high"])
        iqr_lo = float(row["iqr_low"])
        day_tot = float(row["daily_total"])
        wk_name = WEEKDAY_MAP.get(int(row["weekday"]), "Day")
        seas_name = SEASON_MAP.get(int(row["season"]), "Season")
        hr_str = f"{int(row['hr']):02d}:00"

        if actual > iqr_hi and z >= z_threshold + 1.0:
            cls = "Extreme High Spike"
        elif actual > exp_val and (actual > iqr_hi or z >= z_threshold):
            cls = "Unusually High Activity"
        elif z <= -(z_threshold + 1.0) or (iqr_lo > 0 and actual < 0.5 * iqr_lo):
            cls = "Extreme Low Drop"
        elif day_tot < daily_q05 or day_tot > daily_q95:
            cls = "Unusual Weekday/Seasonal Pattern"
        else:
            cls = "Unusually Low Activity"

        direction = "above" if actual >= exp_val else "below"
        reasons = [f"Observed {actual:.0f} rentals at {hr_str} ({wk_name}, {seas_name}) was {abs(actual - exp_val):.0f} {direction} rolling reference ({exp_val:.0f}, Z={z:+.2f})."]
        if actual > iqr_hi:
            reasons.append(f"Exceeded training IQR upper threshold ({iqr_hi:.0f}).")
        elif iqr_lo > 0 and actual < iqr_lo:
            reasons.append(f"Fell below training IQR lower threshold ({iqr_lo:.0f}).")
        if day_tot < daily_q05:
            reasons.append(f"Day total ({day_tot:.0f}) fell in bottom 5% of historical days (< {daily_q05:.0f}).")
        elif day_tot > daily_q95:
            reasons.append(f"Day total ({day_tot:.0f}) reached top 5% of historical days (> {daily_q95:.0f}).")
        return cls, " ".join(reasons)

    if not anomalies_df.empty:
        classified = anomalies_df.apply(_classify_and_explain, axis=1)
        anomalies_df["anomaly_type"] = [c[0] for c in classified]
        anomalies_df["explanation"] = [c[1] for c in classified]
    else:
        anomalies_df["anomaly_type"] = pd.Series(dtype=str)
        anomalies_df["explanation"] = pd.Series(dtype=str)

    display_cols = [
        "timestamp",
        "dteday",
        "hr",
        "period",
        TARGET_COLUMN,
        "expected_demand",
        "deviation",
        "z_score",
        "anomaly_type",
        "explanation",
        "holiday",
        "workingday",
        "season",
        "weekday",
    ]
    anomalies_clean = (
        anomalies_df[display_cols]
        .rename(columns={TARGET_COLUMN: "observed_rentals"})
        .sort_values("timestamp", ascending=False)
        .reset_index(drop=True)
    )

    # Also build daily observed summary for clean timeline plotting
    daily_summary = (
        merged.groupby(["dteday", "period"], as_index=False)
        .agg(
            observed_daily_total=(TARGET_COLUMN, "sum"),
            expected_daily_total=("expected_demand", "sum"),
            anomaly_hours=("is_anomaly", "sum"),
        )
        .sort_values("dteday")
    )

    type_counts = anomalies_clean["anomaly_type"].value_counts().to_dict() if not anomalies_clean.empty else {}

    return {
        "total_observed_hours": int(len(merged)),
        "total_anomalies": int(len(anomalies_clean)),
        "anomaly_rate_pct": float(len(anomalies_clean) / len(merged) * 100.0) if len(merged) else 0.0,
        "type_counts": type_counts,
        "anomalies_df": anomalies_clean,
        "daily_summary_df": daily_summary,
        "thresholds": {
            "z_threshold": z_threshold,
            "iqr_multiplier": iqr_multiplier,
            "daily_q05": daily_q05,
            "daily_q95": daily_q95,
        },
        "method_notice": (
            "Anomalies are identified statistically using pre-test (workingday, hour) IQR bounds and causal "
            "rolling same-hour Z-scores. An anomaly flags an unusual statistical level—it is not automatically "
            "a forecasting error or verified external event, and test-period anomalies never alter model training."
        ),
    }
