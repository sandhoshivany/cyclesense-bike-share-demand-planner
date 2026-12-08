# CycleSense AI — Auditable Evaluation Report

## 1. Dataset & Chronological Separation
- **Dataset Source:** UCI Bike Sharing Dataset (`data/raw/hour.csv`), `17,379` observed hourly records across `731` days (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`).
- **Hourly Grid Alignment:** `17,544` continuous 1-hour timestamps (`165` missing raw gaps preserved as `NaN` in observed evaluation targets; zero missing hours silently converted to `0`).
- **Training Split:** `2011-01-01 00:00:00` to `2012-11-05 23:00:00` (`16,200` hours).
- **Pre-Test Validation Split (Tuning & Model Selection Only):** `2012-11-06 00:00:00` to `2012-12-03 23:00:00` (`28` days, `672` hours).
- **Held-Out Test Split (Untouched Until Final Evaluation):** `2012-12-04 00:00:00` to `2012-12-31 23:00:00` (`28` days, `672` grid hours / `670` observed hours).

## 2. Hyperparameter Experiments (Pre-Test Only — Ranked by 2-Fold Validation RMSE)
| experiment_id | group | val_rmse | val_mse | val_mae | fold1_val_rmse | fold2_val_rmse | runtime_sec | observations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E3_CAL_LAG24_FULL_ROLL | E. Feature Stages & Phase 3 | 76.34 | 5828.25 | 46.04 | 75.44 | 77.19 | 4.72 | Calendar + lag_24 + 3h/6h/24h/168h rolling + causal weather |
| ENS_HGBM_95_SNAIVE_5 | H. Weighted Ensemble | 76.88 | 5911.27 | 46.41 | 75.48 | 78.20 | 0.01 | Validation-only weighted ensemble check (retained ONLY if beats standalone HistGBM) |
| E1_CALENDAR_ONLY | E. Feature Stages & Phase 3 | 77.21 | 5961.47 | 44.54 | 69.88 | 83.58 | 2.85 | Calendar + cyclical + causal weather (zero lag/rolling) |
| ENS_HGBM_90_SNAIVE_10 | H. Weighted Ensemble | 77.66 | 6031.00 | 46.99 | 75.75 | 79.43 | 0.01 | Validation-only weighted ensemble check (retained ONLY if beats standalone HistGBM) |
| A3_TRAIN_365D | A/D. Training Window | 77.72 | 6041.16 | 46.84 | 74.25 | 80.89 | 4.66 | Rolling 365-day training history + causal weather |
| E4_CAL_LAG24_48_MOMENTUM | E. Feature Stages & Phase 3 | 77.77 | 6048.63 | 46.25 | 75.45 | 79.92 | 4.22 | Lags 24/48 + rolling + demand momentum + causal weather |
| A4_EXPANDING_BASE | A/D. Training Window | 78.14 | 6105.55 | 46.38 | 74.95 | 81.05 | 4.78 | Expanding training window + lag_24 + causal weather |
| B4_LAG_24_48_168_336 | B. Lag Config | 78.27 | 6126.53 | 48.42 | 77.03 | 79.43 | 2.94 | Calendar + 24h, 48h, 168h & 336h lags + causal weather |
| B3_LAG_24_48_168 | B. Lag Config | 78.49 | 6159.92 | 49.33 | 76.69 | 80.16 | 2.88 | Calendar + 24h, 48h & 168h lags + causal weather |
| ENS_HGBM_85_SNAIVE_15 | H. Weighted Ensemble | 78.66 | 6187.44 | 47.72 | 76.27 | 80.87 | 0.01 | Validation-only weighted ensemble check (retained ONLY if beats standalone HistGBM) |
| C1_ITER100_LR10_WX | C. HistGBM Hyperparams | 78.77 | 6205.07 | 47.29 | 77.74 | 79.74 | 2.80 | HistGBM 100 iter, lr=0.10 + causal D-1 weather |
| C6_LEAVES25_LEAF20_LR08 | C. HistGBM Hyperparams | 79.31 | 6289.39 | 47.83 | 76.88 | 81.54 | 3.04 | Balanced 25-leaf, lr=0.08, l2=1.5 + causal weather |
| C2_ITER150_LR08_WX | C. HistGBM Hyperparams | 79.37 | 6300.14 | 46.94 | 76.24 | 82.24 | 4.71 | HistGBM 150 iter, lr=0.08 + causal D-1 weather |
| C3_ITER200_LR05_WX | C. HistGBM Hyperparams | 79.63 | 6341.73 | 47.93 | 77.26 | 81.83 | 4.14 | HistGBM 200 iter, lr=0.05 + causal D-1 weather |
| ENS_HGBM_80_SNAIVE_20 | H. Weighted Ensemble | 79.88 | 6380.60 | 48.61 | 77.02 | 82.50 | 0.01 | Validation-only weighted ensemble check (retained ONLY if beats standalone HistGBM) |
| B2_LAG_24_48 | B. Lag Config | 79.96 | 6392.95 | 47.98 | 78.82 | 81.02 | 2.65 | Calendar + 24h & 48h lags + causal weather |
| C5_LEAVES31_LEAF25_L2_2 | C. HistGBM Hyperparams | 80.29 | 6446.65 | 47.81 | 77.60 | 82.76 | 2.95 | Regularized 31-leaf, min_leaf=25, l2=2 + causal weather |
| E5_CAL_LAG24_INTERACT | E. Feature Stages & Phase 3 | 80.30 | 6447.45 | 47.54 | 74.85 | 85.14 | 3.14 | Calendar + lag_24 + workingday/peak interactions + causal weather |
| C7_LEAVES45_LEAF20_LR07 | C. HistGBM Hyperparams | 80.52 | 6483.94 | 47.98 | 78.15 | 82.71 | 3.56 | Expressive 45-leaf, lr=0.07, l2=2.0 + causal weather |
| E0_NO_WEATHER_REF | E. Feature Stages & Phase 3 | 81.08 | 6573.51 | 48.75 | 82.18 | 80.02 | 2.33 | Prior C1_ITER100_LR10 baseline without weather features |
| C4_LEAVES15_LEAF30_L2_5 | C. HistGBM Hyperparams | 81.63 | 6663.82 | 50.74 | 82.50 | 80.80 | 4.21 | Compact leaves=15, min_leaf=30, l2=5 + causal weather |
| E2_CAL_LAG24_SHORT3_6 | E. Feature Stages & Phase 3 | 82.43 | 6794.79 | 49.50 | 76.99 | 87.28 | 3.86 | Calendar + lag_24 + origin-safe 3h/6h EOD rolling + causal weather |
| ENS_HGBM_70_SNAIVE_30 | H. Weighted Ensemble | 82.93 | 6877.07 | 50.72 | 79.19 | 86.33 | 0.01 | Validation-only weighted ensemble check (retained ONLY if beats standalone HistGBM) |
| A2_TRAIN_180D | A/D. Training Window | 84.24 | 7096.36 | 48.92 | 74.97 | 92.18 | 3.57 | Rolling 180-day training history + causal weather |
| A1_TRAIN_90D | A/D. Training Window | 87.05 | 7577.73 | 52.07 | 80.58 | 92.77 | 4.74 | Rolling 90-day training history + causal weather |
| SARIMA_K4_FOURIER_WX | F. SARIMA | 100.10 | 10019.71 | 67.56 | 104.79 | 95.43 | 14.59 | SARIMAX(2,0,1) + K=4 24h Fourier harmonics + workingday rush + causal weather |
| BASE_SEASONAL_NAIVE | G. Baselines | 120.27 | 14464.51 | 74.11 | 112.87 | 126.89 | 0.40 | Baseline comparator on identical 2-fold validation windows |

**Tuning Rationale:** Selected standalone E3_CAL_LAG24_FULL_ROLL for HistGradientBoosting by 2-fold validation RMSE (76.34, MSE=5828.3, MAE=46.04) and SARIMA_K4_FOURIER_WX for SARIMA (val RMSE=100.10, MSE=10019.7, MAE=67.56); weighted HistGBM+SeasonalNaive ensemble (val RMSE=76.34) was retained strictly as a validation benchmark experiment and not promoted to production in favor of standalone E3_CAL_LAG24_FULL_ROLL.

## 3. Pre-Test 2-Fold Validation Leaderboard (3 Compared Models — Selection Criterion: Lowest Pooled Validation RMSE)
| model_name | fold1_val_rmse | fold2_val_rmse | val_mae | val_mse | val_rmse | val_bias | val_daily_total_mae | val_total_runtime_sec | selection_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting Regressor | 75.44 | 77.19 | 46.04 | 5828.25 | 76.34 | 8.97 | 724.96 | 4.18 | Selected (Lowest Val RMSE) |
| SARIMA (Statsmodels) | 104.79 | 95.43 | 67.56 | 10019.71 | 100.10 | -5.38 | 814.24 | 14.42 | Evaluated |
| Seasonal-Naive Baseline (t - 168h) | 112.87 | 126.89 | 74.11 | 14464.51 | 120.27 | 6.40 | 1268.57 | 0.31 | Evaluated |

**Frozen Selection Decision (Before Test Access):** `HistGradientBoosting Regressor` (`val_RMSE=76.34`).

## 4. Final Held-Out 28-Day Test Results & Runtime Comparison (3 Compared Models)
| model_name | mae | mse | rmse | bias | daily_total_mae | train_runtime_sec | forecast_runtime_sec | total_runtime_sec | selection_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting Regressor | 43.65 | 5517.96 | 74.28 | 8.89 | 745.45 | 2.27 | 1.26 | 3.53 | Selected |
| SARIMA (Statsmodels) | 69.45 | 12063.36 | 109.83 | 31.37 | 935.54 | 4.82 | 1.33 | 6.15 | Evaluated |
| Seasonal-Naive Baseline (t - 168h) | 62.88 | 12140.41 | 110.18 | 35.46 | 1329.86 | 0.01 | 0.27 | 0.28 | Baseline Reference |

- **Full Evaluation Pipeline CPU Runtime:** `29.15s` (`< 600s` limit: `True`).

## 5. HistGradientBoosting Positive Bias Investigation (No Unvalidated Bias Correction Applied)
- **Finding:** HistGradientBoosting positive bias concentrates sharply in late December (Dec 18-31, school/winter break slowdown), adverse weather hours (rain/snow unavailable at D-1 23:00), and Christmas Day—when calendar patterns learned on warmer 2012 months overpredict without day-ahead weather alerts. No unvalidated bias correction is applied.
| dimension | segment | hours | bias_pred_minus_actual | overpred_share_pct | mae | rmse |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | All Test Hours (670 obs) | 670 | 8.89 | 51.79 | 43.65 | 74.28 |
| Schedule | Weekdays (Mon-Fri) | 478 | 6.65 | 50.21 | 45.52 | 79.35 |
| Schedule | Weekends (Sat-Sun) | 192 | 14.47 | 55.73 | 39.01 | 59.83 |
| Period | Early Test (Dec 4-17) | 336 | -12.81 | 39.88 | 36.71 | 54.81 |
| Period | Late Test (Dec 18-31) | 334 | 30.72 | 63.77 | 50.64 | 89.70 |
| Holiday | Public Holiday (Dec 25) | 23 | 20.64 | 56.52 | 35.52 | 51.61 |
| Holiday | Non-Holiday Days | 647 | 8.47 | 51.62 | 43.94 | 74.96 |
| Weather (Post-Hoc) | Adverse Weather Hours (Rain/Snow) | 69 | 98.20 | 88.41 | 104.59 | 151.63 |
| Weather (Post-Hoc) | Clear / Cloudy Hours (1-2) | 601 | -1.36 | 47.59 | 36.65 | 59.26 |
| Hour Window | Night (00-05) | 166 | 0.29 | 46.39 | 8.81 | 12.74 |
| Hour Window | Morning Rush (06-10) | 140 | 19.81 | 59.29 | 50.98 | 91.21 |
| Hour Window | Midday (11-15) | 140 | 4.93 | 48.57 | 55.39 | 76.22 |
| Hour Window | Evening Rush (16-20) | 140 | 12.42 | 50.00 | 72.80 | 104.92 |
| Hour Window | Late Evening (21-23) | 84 | 8.41 | 58.33 | 32.15 | 42.40 |

## 6. Empirical Prediction Interval Coverage on Test Set (80% Nominal Pre-Test Residual Bands)
| model_name | hourly_coverage_pct | mean_hourly_width | daily_coverage_all_days_pct | daily_coverage_complete_24h_pct | mean_daily_width |
| --- | --- | --- | --- | --- | --- |
| Seasonal-Naive Baseline (t - 168h) | 84.93 | 205.61 | 71.43 | 76.92 | 3903.28 |
| HistGradientBoosting Regressor | 81.64 | 127.60 | 75.00 | 76.92 | 1957.58 |
| SARIMA (Statsmodels) | 78.36 | 188.42 | 67.86 | 69.23 | 2406.70 |

- **Methodology Note:** Hourly intervals use `(workingday)`-stratified 10th–90th percentile pre-test validation residuals; daily intervals use **daily-total validation residuals** over complete 24-hour validation days (scaled proportionally on `Dec 24` & `Dec 25` which have 23 observed hours).

## 7. Explainability Validation (Faithfulness, Stability & Permutation Consistency)
| model | date | overall | faithfulness | exp_confidence | pred_uncertainty | counterfactual | stability | shap_vs_perm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting Regressor | 2012-12-11 | PASS | High | High | Use caution | PASS | PASS | PASS |
| HistGradientBoosting Regressor | 2012-12-25 | PASS | High | High | Lower reliability | PASS | PASS | PASS |
| SARIMA (Statsmodels) | 2012-12-11 | PASS | High | High | Use caution | PASS | PASS | N/A (Non-Tree) |
| SARIMA (Statsmodels) | 2012-12-25 | PASS | High | High | Lower reliability | PASS | PASS | N/A (Non-Tree) |
| Seasonal-Naive Baseline (t - 168h) | 2012-12-11 | PASS | High | High | Use caution | PASS | PASS | N/A (Non-Tree) |
| Seasonal-Naive Baseline (t - 168h) | 2012-12-25 | PASS | High | High | Lower reliability | PASS | PASS | N/A (Non-Tree) |

## 8. Retrospective Holiday, Holiday-Adjacent & Adverse-Weather Evaluation
- *Weather Availability Note:* Actual weather listed below was recorded post-hoc and strictly excluded from all forecasting models at `D-1 23:00`.
| forecast_date | observed_hours | actual_total | predicted_total | mae | rmse | bias | holiday | is_bad_weather |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-12-05 | 24 | 5729.00 | 5851.47 | 31.71 | 44.11 | 5.10 | 0 | True |
| 2012-12-07 | 24 | 5008.00 | 4918.41 | 34.29 | 53.17 | -3.73 | 0 | True |
| 2012-12-09 | 24 | 3228.00 | 4540.89 | 61.65 | 89.08 | 54.70 | 0 | True |
| 2012-12-10 | 24 | 5170.00 | 4665.53 | 45.59 | 66.84 | -21.02 | 0 | True |
| 2012-12-11 | 24 | 5501.00 | 4542.12 | 46.23 | 64.98 | -39.95 | 0 | True |
| 2012-12-16 | 24 | 3786.00 | 3857.06 | 24.56 | 37.46 | 2.96 | 0 | True |
| 2012-12-17 | 24 | 4585.00 | 4893.44 | 24.58 | 35.15 | 12.85 | 0 | True |
| 2012-12-18 | 24 | 5557.00 | 4217.83 | 57.32 | 77.15 | -55.80 | 0 | True |
| 2012-12-20 | 24 | 4128.00 | 4602.67 | 35.93 | 56.02 | 19.78 | 0 | True |
| 2012-12-21 | 24 | 3623.00 | 3985.14 | 24.37 | 34.03 | 15.09 | 0 | True |
| 2012-12-22 | 24 | 1749.00 | 2905.29 | 50.18 | 67.39 | 48.18 | 0 | False |
| 2012-12-23 | 24 | 1787.00 | 1921.05 | 18.48 | 22.47 | 5.59 | 0 | False |
| 2012-12-24 | 23 | 920.00 | 3754.97 | 125.10 | 197.03 | 123.26 | 0 | True |
| 2012-12-25 | 23 | 1013.00 | 1487.80 | 35.52 | 51.61 | 20.64 | 1 | True |
| 2012-12-26 | 24 | 441.00 | 3574.59 | 130.66 | 179.24 | 130.57 | 0 | True |
| 2012-12-27 | 24 | 2114.00 | 2753.88 | 29.23 | 54.65 | 26.66 | 0 | True |
| 2012-12-29 | 24 | 1341.00 | 2943.60 | 66.92 | 91.71 | 66.77 | 0 | True |
| 2012-12-30 | 24 | 1796.00 | 1836.73 | 12.67 | 15.84 | 1.70 | 0 | False |
| 2012-12-31 | 24 | 2729.00 | 3137.83 | 60.78 | 90.69 | 17.03 | 0 | False |

## 9. Key Limitations
- **Historical Backtest Weather Assumption:** Realized next-day observed weather on Day `D` is strictly excluded during historical validation and test backtesting (`mask_future_observations` masks `> D-1 23:00`); weather inputs in backtesting use causal `<= D-1 23:00` persistence (`t-24h` / `t-48h` / `D-1 23:00`), whereas live forecasting and the Forecast Planner inject Open-Meteo Washington, D.C. weather forecasts or interactive operator weather scenarios.
- **Aggregate City-Level Counts:** UCI `hour.csv` lacks station IDs or live dock inventory; recommendations and capacity scenarios apply city-wide only.
- **Incomplete Test Days:** `2012-12-24 04:00` and `2012-12-25 03:00` are missing raw timestamps (`23` observed hours each); metrics and daily coverage exclude unobserved hours cleanly.