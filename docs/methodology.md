# Modeling & Evaluation Methodology — CycleSense AI

## 1. Problem Formulation
Predict hourly bike-share rental demand (`cnt`) for all 24 hours of day $D$ (`D 00:00` through `D 23:00`) from a single daily forecast origin at `D-1 23:00`.

## 2. Data Splitting Strategy
- **Training Period:** `2011-01-01 00:00` to `2012-11-05 23:00` (`16,200` hourly grid rows).
- **Pre-Test Validation Period:** `Fold 1: 2012-10-09` to `2012-11-05` & `Fold 2: 2012-11-06` to `2012-12-03` (`1,306` observed hours across 2 non-overlapping 28-day folds).
- **Held-Out Test Period:** `2012-12-04 00:00` to `2012-12-31 23:00` (`28` days, `672` hourly grid rows / `670` observed ground-truth hours).

## 3. Compared Forecasting Models (Strictly Three Models)
1. **HistGradientBoosting Regressor (`GradientBoostingForecaster` — Validation-Selected Production Model, `E3_CAL_LAG24_FULL_ROLL`):** Histogram-based gradient boosted trees (`max_iter=100, learning_rate=0.10, max_depth=8, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0`, expanding history, `history_window_days=28`, `lag_mode="lag_24"`, `include_rolling=True`, `include_short_rolling=True`, `include_weather=True`).
2. **SARIMA (`SarimaForecaster` — State-Space Time-Series Model):** `SARIMAX(2, 0, 1)` with `K=4` 24-hour Fourier harmonics, workingday rush/weekend midday indicators, and `wx_temp`/`wx_ws` weather covariates fitted on trailing `120` pre-test days and updated via Kalman filtering (`model.filter(fitted_params)`) at each origin `D-1 23:00`.
3. **Seasonal-Naive Baseline (`SeasonalNaiveBaseline` — Rule-Based Baseline):** Non-ML rule forecasting $\hat{y}_{D,h} = y_{D-7,h}$ (`lag_168`) with causal fallback if an earlier observation is missing.

## 4. Causal Weather Backtesting vs. Live / Scenario Weather
- **Historical Backtesting (`Validation` & `Test`):** Realized Day-D weather is strictly masked (`> D-1 23:00` set to `NaN`). Both `HistGradientBoosting` and `SARIMA` construct `wx_*` covariates strictly from `<= D-1 23:00` causal persistence so benchmark accuracy involves zero future-weather leakage.
- **Live Forecasting & Scenario Simulation:** `src/data/weather_api.py` fetches live hourly Washington, D.C. weather forecasts from Open-Meteo (`38.9072°N, 77.0369°W`, with offline fallback) and builds user-controlled weather scenarios (*Normal*, *Rainy*, *Hot*, *Cold*, *Windy*, custom sliders), injecting `weather_override` directly into `HistGradientBoosting` and `SARIMA`.

## 5. Strict Validation-RMSE Model Selection & Final Held-Out Test Results
Model selection (`select_best_model` in `src/evaluation/comparison.py`) is frozen strictly on 2-fold pre-test `val_rmse` prior to evaluating the untouched held-out test set:
- **2-Fold Validation Leaderboard (`1,306` obs hrs):**
  - `HistGradientBoosting Regressor`: `MAE = 46.04`, `MSE = 5,828.25`, `RMSE = 76.34` (**Selected**)
  - `SARIMA (Statsmodels)`: `MAE = 67.56`, `MSE = 10,019.71`, `RMSE = 100.10`
  - `Seasonal-Naive Baseline (t - 168h)`: `MAE = 74.11`, `MSE = 14,464.51`, `RMSE = 120.27`
- **Held-Out 28-Day Test Results (`670` obs hrs):**
  - `HistGradientBoosting Regressor`: `MAE = 43.65`, `MSE = 5,517.96`, `RMSE = 74.28`, `Bias = +8.89`
  - `SARIMA (Statsmodels)`: `MAE = 69.45`, `MSE = 12,063.36`, `RMSE = 109.83`, `Bias = +31.37`
  - `Seasonal-Naive Baseline (t - 168h)`: `MAE = 62.88`, `MSE = 12,140.41`, `RMSE = 110.18`, `Bias = +35.46`
- **Total Evaluation Pipeline CPU Runtime:** `29.15s` (`29.1548s` recorded in `results/metrics/model_selection.json`, well under the `600s` CPU limit).
