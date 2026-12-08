# System Architecture — CycleSense AI

## 1. System Overview
**CycleSense AI** is a modular, leakage-safe 24-hour-ahead bike-share demand forecasting and explainable decision-support system built for city-wide Capital Bikeshare operations (Washington, D.C.). The architecture cleanly separates the UI presentation layer (`app/`) from the machine learning, forecasting, evaluation, explainability, and operational planning engine (`src/`).

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart LR
    A["Historical Data<br/>UCI hour.csv (17,379 obs hrs)"] --> B["Data Processing<br/>preprocessing.py<br/>(17,544 1h grid, NaN preserved)"]
    B --> C["Feature Engineering<br/>feature_engineering.py<br/>(Calendar + >=24h lags + causal wx)"]
    C --> D["Forecasting Models<br/>HistGradientBoosting · SARIMA · Seasonal Naive"]
    D --> E["Model Evaluation<br/>tuning.py (27 runs) -> comparison.py<br/>(Frozen Val RMSE -> 28d Test)"]
    E --> F["Explainability & Validation<br/>TreeSHAP · Kalman · Lag Delta<br/>Counterfactuals & 3-Tier Uncertainty"]
    F --> G["Operator Dashboard<br/>Streamlit 3-Page App<br/>Overview · Forecast Planner · Model Insights"]
```

---

## 3. Component Responsibilities

| Layer | Directory / Key Modules | Responsibility |
|---|---|---|
| **Presentation (`app/`)** | `streamlit_app.py`, `sidebar.py`, `dashboard.py`, `forecast_planner.py`, `model_comparison.py`, `peak_hours.py`, `recommendation_panel.py`, `forecast_chart.py` | 3-page dark UI, persistent global date/model state, 6-tab operational planner, interactive counterfactuals, Plotly charts, CSV/PDF downloads |
| **Data & Ingestion (`src/data/`)** | `loader.py`, `preprocessing.py`, `validation.py`, `eda.py`, `holidays.py`, `weather_api.py` | UCI download/schema check, continuous 1h reindexing, D.C. public holiday engine, Open-Meteo live D.C. weather feed (with offline fallback) |
| **Feature Engineering (`src/features/`)** | `feature_engineering.py` | Deterministic calendar/cyclical features, `>=24h` demand lags, `D-1 23:00` rolling stats, causal weather proxies, `RuntimeError` leakage guard |
| **Models (`src/models/`)** | `base.py`, `gradient_boosting.py`, `sarima.py`, `baseline.py`, `model_registry.py`, `_tabular_common.py` | Unified `BaseForecaster` interface, `HistGradientBoostingRegressor`, `SARIMAX(2,0,1)+Fourier`, `SeasonalNaiveBaseline`, joblib serialization |
| **Rolling Forecasting (`src/forecasting/`)** | `rolling_forecaster.py` | Daily `D-1 23:00` origin masking (`mask_future_observations`), 28-day rolling evaluation, 28-day audit & feature-legitimacy tables |
| **Evaluation & Monitoring (`src/evaluation/`, `src/monitoring/`)** | `tuning.py`, `comparison.py`, `metrics.py`, `audit_report.py`, `performance_monitor.py`, `anomaly_detector.py` | 2-fold pre-test tuning (`27` experiments), frozen `val_rmse` selection, observed-only `MAE/MSE/RMSE`, empirical interval coverage, PSI drift |
| **Explainability (`src/explainability/`)** | `shap_explainer.py`, `baseline_explainer.py`, `counterfactual.py`, `explanation_validator.py`, `uncertainty.py`, `explanation_generator.py` | Model-faithful attribution, automated & interactive counterfactual checks, `±5%` stability tests, 3-tier causal uncertainty |
| **Planning & Decision Support (`src/planning/`, `src/decision_support/`)** | `availability.py`, `recommendations.py`, `briefing_generator.py`, `fleet_simulator.py`, `scenario_lab.py`, `weather_scenario.py` | Peak reserve capacity formula, 24h UTF-8 BOM CSV export, city-wide operating actions, hourly capacity simulator, PDF briefings |

---

## 4. UI-to-Engine Communication
1. On startup, `app/streamlit_app.py` loads cached precomputed artifacts (`hour_processed.parquet`, `test_forecasts.parquet`, `validation_leaderboard.csv`, `model_comparison.csv`, `model_selection.json`, `interval_coverage.csv`, `tuning_results.csv`, `explanation_validation.json`) and serialized models (`models/saved_models/*.joblib`).
2. `sidebar.py` maintains one global `Evaluation Date (28-Day Window)` and `Active Model` across all three pages.
3. Whenever the operator switches models, dates, weather scenarios, planning buffer, or counterfactual perturbations, the UI calls `active_model.predict_day(masked_df, target_day, ...)` and `src/explainability` / `src/planning` dynamically from origin `D-1 23:00` without ever mutating saved held-out test metrics.

---

## 5. Technology Stack
- **Language & Core:** Python 3.13, `pandas`, `numpy`, `scipy`
- **ML & Time Series:** `scikit-learn` (`HistGradientBoostingRegressor`), `statsmodels` (`SARIMAX`), `shap` (`TreeExplainer`), `joblib`
- **Dashboard & Visualization:** `streamlit`, `plotly`, `matplotlib`, `seaborn`
- **Testing & CI:** `pytest`, Streamlit `AppTest`, GitHub Actions
