# CycleSense AI — Training Pipeline Correctness Audit

**Audit & Remediation Date:** 2026-12-07
**Status:** All 5 audit findings resolved and verified before Phase 6 optimization and untouched final test evaluation.
**Scope:** End-to-end inspection of raw data loading, preprocessing, feature engineering, chronological splitting, model fitting, hyperparameter tuning, validation, model selection, final testing, serialization, and deployed Streamlit inference.

---

## 1. Executive Summary
A line-by-line source inspection of `src/` and `app/` verified that the core chronological splits (`Train` / `Validation` / `Test`), `D-1 23:00` forecast-origin masking, realized weather exclusion, and SARIMA state-space serialization parity (`max_abs_diff = 0.0`) are soundly implemented. However, **five concrete engineering defects / missing safeguards** were identified before feature/model optimization:

1. **[MODERATE — Offline vs. Deployed Inference Mismatch / In-Sample Residual Leakage (`AUDIT-01`)]:** Deployed Streamlit Prediction Interval Explorer (`app/streamlit_app.py:148-171`) called `compute_validation_forecasts_for_intervals()` using the `Train+Val`-refitted serialized model, evaluating **in-sample training residuals** (`q10=-53.03, q90=+50.92` for HistGBM) rather than true **out-of-sample pre-test validation residuals** from `results/forecasts/validation_forecasts.parquet` (`q10=-86.04, q90=+84.29`).
2. **[MODERATE — Missing 1h Grid Alignment Safeguard in `build_features` (`AUDIT-02`)]:** Positional `.shift(24/168/336/672)` and `.rolling(window=168)` in `src/features/feature_engineering.py` assumed a contiguous `1h` grid without checking or aligning irregular indices.
3. **[MODERATE — Single-Window Validation Variance (`AUDIT-03`)]:** `tuning.py` and `comparison.py` evaluated models only on one 28-day window (`2012-11-06`–`2012-12-03`, immediately post-Hurricane Sandy), making validation-RMSE selection sensitive to single-month volatility.
4. **[LOW — Missing SARIMA Future-Exog Shape/NaN Guard (`AUDIT-04`)]:** `SarimaForecaster._filter_to_origin` lacked explicit `len(future_cal_df) == 24` and non-`NaN` exogenous checks before `.forecast(steps=24)`.
5. **[LOW — Defense-in-Depth Drift Feature Call & Reproducibility Manifest (`AUDIT-05`)]:** `compute_drift_monitoring` invoked `build_features(full_df)` without explicit partition masking, and `experiment_configuration.json` schema manifest was absent.

---

## 2. Detailed Audit by Pipeline Stage

### Stage A: Raw Data & Preprocessing (`src/data/loader.py`, `src/data/validation.py`, `src/data/preprocessing.py`)
- **Dataset:** `17,379` observed hourly rows across `731` calendar days (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`), `0` duplicate timestamps, `0` negative `cnt` values, `165` missing raw hourly timestamps.
- **Chronological Splitting:** Strict non-overlapping partition (`assert train.max() < val.min()` and `val.max() < test.min()`):
  - `Train`: `2011-01-01 00:00`–`2012-11-05 23:00` (`16,200` rows)
  - `Validation`: `2012-11-06 00:00`–`2012-12-03 23:00` (`28` days, `672` rows)
  - `Test`: `2012-12-04 00:00`–`2012-12-31 23:00` (`28` days, `672` grid / `670` observed hours)
- **Missing Observations:** Missing gaps stay `cnt = NaN` (`is_observed = False`) and are excluded from all metrics via `_observed_slice()`. Causal lag series `cnt_causal_filled` uses strictly backward shifts (`shift(168)` -> `shift(24)` -> `ffill()`) with zero future leakage and no silent zero fill.

### Stage B: Feature Engineering (`src/features/feature_engineering.py`, `src/models/_tabular_common.py`)
- **Leakage Guard:** Explicitly forbids `REALIZED_WEATHER_COLUMNS`, `casual`, `registered`, `cnt`, `cnt_causal_filled`.
- **Lag & Rolling Policy (`D-1 23:00`):** Verified empirically (`max_abs_diff <= 1.05e-12`) that batch training feature computation matches `D-1 23:00` masked rolling 24h inference across all columns (`hr`, cyclical transforms, `lag_24..lag_672`, daily `rolling_*_24` shifted by 1 day, EOD `23:00` `rolling_*_168` shifted by 1 day, `same_hour_7d_mean`, `same_hour_window_mean`).

### Stage C: Rolling 24h Simulation (`src/forecasting/rolling_forecaster.py`)
- Correctly simulates `H=24` prediction at `D-1 23:00` via `mask_future_observations(full_df, D-1 23:00)`, preventing actual demand from hour `D 00:00` leaking into `D 01:00..23:00`, and verifies structural invariants (`24` rows/day, `0` duplicates, `0` negatives, exact `D-1 23:00` origins).

### Stage D: Training, Tuning, Serialization & Inference (`src/models/`, `src/evaluation/`)
- **Training Isolation:** Zero scalers/encoders fitted on val or test; `y_all.notna()` excludes missing hours from training targets; `RANDOM_STATE = 42` fixes stochastic estimators.
- **Serialization Parity:** Tested fresh in-memory `SarimaForecaster` vs. `load_saved_model('sarima')` across 5 test dates (`2012-12-04`, `11`, `18`, `25`, `31`): `max_abs_diff = 0.0`.

---

## 3. Corrections Implemented & Verification
1. **Fixed `AUDIT-01` (Out-of-Sample Deployed Prediction Intervals):** Updated `load_application_artifacts()` and `get_cached_validation_obs()` in `app/streamlit_app.py`, plus `compute_validation_forecasts_for_intervals()` in `src/monitoring/performance_monitor.py`, to use true out-of-sample `results/forecasts/validation_forecasts.parquet` predictions (or a strict `<= train_end` clone fit if parquet is unavailable) rather than evaluating a `Train+Val`-refitted model back on `Val`. Verified via `test_deployed_interval_calibration_uses_out_of_sample_validation_residuals`.
2. **Fixed `AUDIT-02` (Strict 1h Grid Lag & Rolling Alignment):** Updated `build_features()` in `src/features/feature_engineering.py` to reindex `demand_series` onto a contiguous `1h` calendar grid before computing `lag_24`, `lag_48`, `lag_72`, `lag_168`, `lag_336`, `lag_672`, and rolling statistics, preventing row-index gap misalignment. Verified via `test_lag_alignment_resilient_to_gapped_index`.
3. **Fixed `AUDIT-03` (Multi-Window Chronological Validation):** Replaced single-window validation in `src/evaluation/tuning.py` and `src/evaluation/comparison.py` with two non-overlapping 28-day pre-test folds (`Fold1_OctNov: 2012-10-09..2012-11-05` and `Fold2_NovDec: 2012-11-06..2012-12-03`, `1,306` observed hours total) before freezing selection on pooled `val_rmse`.
4. **Fixed `AUDIT-04` (SARIMA Exogenous & Horizon Guard):** Added explicit `24`-row calendar horizon and non-`NaN` exogenous checks inside `SarimaForecaster._filter_to_origin()`.
5. **Fixed `AUDIT-05` (Origin-Safe Drift & Reproducibility Manifest):** Masked `compute_drift_monitoring()` inputs strictly at split boundaries (`train_end`, `val_end`, `test_end`) and generated `results/experiments/experiment_configuration.json` persisting `RANDOM_STATE=42`, fold timestamps, and feature schemas for all models.
