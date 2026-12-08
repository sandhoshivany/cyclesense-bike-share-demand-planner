# Data Leakage Prevention Documentation — CycleSense AI

## 1. Chronological Train / Validation / Test Split
Random splitting (`train_test_split`) is strictly prohibited because hourly bike rentals exhibit strong autocorrelation, seasonality, and year-over-year trend. The dataset (`2011-01-01` to `2012-12-31`, 731 calendar days, 17,544 hourly grid rows / 17,379 observed records) is partitioned chronologically:

- **Training Period:** `2011-01-01 00:00` to `2012-11-05 23:00` (16,200 grid hours).
- **Validation / Tuning Period:** `2012-11-06 00:00` to `2012-12-03 23:00` (28 days, 672 hours).
- **Final Held-Out Test Period:** `2012-12-04 00:00` to `2012-12-31 23:00` (28 days, 672 grid hours / 670 observed hours).

The 28-day test set remains completely untouched during exploratory feature selection and hyperparameter tuning (`src/evaluation/tuning.py`).

## 2. Daily Forecast Origin (`D-1 23:00`) & Information Boundary
To mirror real-world day-ahead operations, every 24-hour forecast for target calendar date `D` (`D 00:00` through `D 23:00`) is issued from a single daily **forecast origin**: `D-1 23:00`.

```mermaid
flowchart TB
    subgraph ALLOWED["ALLOWED AT ORIGIN (<= D-1 23:00 & Known Calendar)"]
        A1["Historical Rentals <= D-1 23:00<br/>(lag_24, lag_168, rolling <= 23:00)"]
        A2["Deterministic Calendar Schedule<br/>(hr, weekday, mnth, season, yr, holiday, workingday)"]
        A3["Causal Prior-Evening Weather Proxies<br/>(wx_temp, wx_hum, wx_windspeed, wx_weathersit <= D-1 23:00)"]
    end
    subgraph PROHIBITED["BLOCKED / MASKED TO NaN (> D-1 23:00)"]
        P1["Day-D Realized Rental Counts (cnt)"]
        P2["Target Breakdowns (casual, registered)"]
        P3["Day-D Realized UCI Weather (temp, atemp, hum, windspeed, weathersit)"]
    end
    ALLOWED --> M["mask_future_observations() + Feature Matrix"]
    PROHIBITED -. "Blocked (NaN + RuntimeError guard)" .-> M
```

## 3. Historical Feature Availability & Intraday Rolling Fix
A common subtle form of time-series leakage occurs when computing `shift(1).rolling(24).mean()` for a 24-hour-ahead forecast: at `D 08:00`, `shift(1)` accesses `D 07:00`, which lies *after* the forecast origin `D-1 23:00`.

CycleSense AI eliminates this completely in `src/features/feature_engineering.py`:
- All hourly lags use shifts `>= 24` hours (`lag_24`, `lag_168`, `lag_336`, `lag_672`), ensuring even `D 23:00` looks back no later than `D-1 23:00`.
- All rolling summary features (`rolling_mean_24`, `rolling_max_24`, `rolling_min_24`, `rolling_mean_168`, `rolling_std_168`) are anchored at `D-1 23:00` and broadcast across all 24 hours of day `D`.
- Preprocessing of the 165 missing raw timestamps uses strictly causal lag fill (`lag_168` -> `lag_24` -> forward fill) and never backward-fills or interpolates across future observations.

## 4. Weather Availability Decision
Realized hourly weather columns in UCI `hour.csv` (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) are actual measurements recorded *on* day `D`, not archived 24-hour-ahead weather forecasts. Feeding them directly into day-ahead models would constitute future-information leakage and artificially inflate test accuracy. Therefore:
1. Raw realized columns (`REALIZED_WEATHER_COLUMNS`) and target breakdown columns (`casual`, `registered`) are explicitly blocked from model feature matrices (`RuntimeError` assertion in `src/features/feature_engineering.py`) and masked to `NaN` for all timestamps `> D-1 23:00` by `mask_future_observations()`.
2. When `include_weather=True`, both `HistGradientBoosting` (`wx_temp`, `wx_hum`, `wx_windspeed`, `wx_weathersit`) and `SARIMA` (`wx_temp`, `wx_ws`) construct strictly causal lagged persistence proxies from observations `<= D-1 23:00` (`0.7 * lag_24 + 0.3 * lag_48` for temperature/humidity; damped persistence `0.35 * lag_24 + 0.65 * base` for wind/sky cover) during historical evaluation.
3. Interactive weather presets, sliders, and live Open-Meteo forecasts enter only through explicit scenario overrides in the Forecast Planner and never alter the untouched 28-day historical benchmark (`results/metrics/model_comparison.csv`).

## 5. Rolling Evaluation Protocol
In `src/forecasting/rolling_forecaster.py`, for each day `D` in the 28-day test window:
1. `mask_future_observations(full_df, origin=D-1 23:00)` sets `cnt`, `cnt_causal_filled`, `casual`, `registered`, and all weather columns for timestamps `> D-1 23:00` to `NaN`.
2. Only deterministic calendar fields (`hr`, `weekday`, `mnth`, `season`, `yr`, `holiday`, `workingday`) remain visible on day `D`.
3. Fitted models generate 24 hourly predictions using fixed pre-test parameters (SARIMA updates Kalman state only on `<= D-1 23:00` without refitting parameters on test data).
4. Actual test rentals are joined *after* prediction solely to compute MAE and RMSE on observed test hours.

## 6. Explanation & Validation Leakage Prevention
Explanations (`src/explainability/explanation_generator.py`) run strictly on `mask_future_observations(full_df, D-1 23:00)`, and comparable-day/hour reference baselines are computed strictly from pre-test training data. Actual test-day rentals never appear in operator explanations or recommendations.

## 7. Automated Leakage Tests
`tests/test_no_leakage.py` verifies:
- Corrupting all `cnt` values strictly after `D-1 23:00` to `888,888` produces bit-for-bit identical feature vectors for all 24 hours of day `D`.
- Forbidden weather and target breakdown columns never appear in model feature matrices.
- `mask_future_observations()` leaves future calendar flags intact while nullifying future targets and weather.
