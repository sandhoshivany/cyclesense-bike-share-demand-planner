# Model Evaluation & Benchmark Report — CycleSense AI

## 1. Evaluation Protocol
- **Chronological Partition:**
  - **Training:** `2011-01-01 00:00` to `2012-11-05 23:00` (`16,200` grid hours)
  - **Pre-Test 2-Fold Validation:** `Fold 1: 2012-10-09–2012-11-05` (`636` observed hrs) + `Fold 2: 2012-11-06–2012-12-03` (`670` observed hrs) = **`1,306` pooled observed validation hours**
  - **Held-Out Test:** `2012-12-04 00:00` to `2012-12-31 23:00` (`28` days, `672` hourly slots / **`670` observed ground-truth hours**)
- **Missing Timestamps:** Exactly `2` hourly slots in the 28-day test window (`2012-12-24 04:00:00` and `2012-12-25 03:00:00`) are absent from raw UCI `hour.csv`. Both are preserved as `NaN` so metrics evaluate strictly observed ground truth without fabrication.
- **Metrics:**
  - **MAE (Mean Absolute Error):** Average absolute hourly error in bike rentals/hr; intuitive operational miss magnitude.
  - **MSE (Mean Squared Error):** Squared error penalty emphasizing large peak-hour or holiday misses.
  - **RMSE (Root Mean Squared Error):** Square root of MSE in bikes/hr; primary frozen model-selection criterion (`val_rmse`) because large peak misses disproportionately impact fleet readiness.

---

## 2. Verified 3-Model Comparison (`validation_leaderboard.csv` & `model_comparison.csv`)

| Model | Val MAE (`1,306` hrs) | Val MSE | Val RMSE | Test MAE (`670` hrs) | Test MSE | Test RMSE | Test Bias | Test Runtime | Selection Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **HistGradientBoosting Regressor** | **46.04** | **5,828.25** | **76.34** | **43.65** | **5,517.96** | **74.28** | `+8.89` | `3.53s` | **Selected (Lowest Val RMSE)** |
| **SARIMA (Statsmodels)** | `67.56` | `10,019.71` | `100.10` | `69.45` | `12,063.36` | `109.83` | `+31.37` | `6.15s` | Evaluated |
| **Seasonal-Naive Baseline (`t - 168h`)** | `74.11` | `14,464.51` | `120.27` | `62.88` | `12,140.41` | `110.18` | `+35.46` | `0.28s` | Baseline Reference |

- **Total End-to-End Evaluation Pipeline CPU Runtime:** **`29.15s`** (`29.1548s` recorded in `results/metrics/model_selection.json`, well below the `600s` CPU limit).

---

## 3. Model Selection Justification
`select_best_model()` (`src/evaluation/comparison.py`) freezes model selection strictly on pre-test pooled **Validation RMSE** within the `600s` CPU budget:
1. **Accuracy:** `HistGradientBoosting` achieved the lowest pre-test Validation RMSE (`76.34` vs. `100.10` SARIMA and `120.27` Seasonal Naive) and generalized cleanly to the untouched December test set (`74.28` RMSE, `43.65` MAE).
2. **Operational & Computational Suitability:** `3.53s` test inference runtime makes live interactive scenario simulation and counterfactual re-runs instantaneous on CPU.
3. **Explainability:** Supports exact path-dependent `TreeSHAP` attributions paired with permutation importance and counterfactual checks.

---

## 4. Empirical Interval Coverage (`interval_coverage.csv`, Nominal 80%)
Prediction intervals are calibrated strictly from out-of-sample pre-test validation residuals (never test data):
- **HistGradientBoosting:** `81.64%` hourly coverage (`127.60` mean hourly width) and `76.92%` across `26` complete-24h test days (`1,957.58` mean daily width).
- **SARIMA:** `78.36%` hourly coverage (`163.38` width); `69.23%` complete-24h daily coverage.
- **Seasonal Naive:** `84.93%` hourly coverage (`160.29` width); `76.92%` complete-24h daily coverage.

---

## 5. Rolling Evaluation & Limitations
- All `28` test dates (`2012-12-04`..`2012-12-31`) receive `24` hourly predictions issued from `D-1 23:00` (`mask_future_observations`), verified in `build_rolling_forecast_audit_table()`.
- **Evaluation Limitations:** Rare public holidays (`21` across 2 years, e.g., `2012-12-25`) and unobserved Day-D weather shifts drive larger residual errors than ordinary working days.
