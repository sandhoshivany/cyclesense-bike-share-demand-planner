# CycleSense AI — Bike-Share Demand Planner with Explainable Forecasts

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-60%20Tests-0A9EDC)

**CycleSense AI** is an end-to-end machine learning, time-series forecasting, explainable AI, and weather scenario planning platform designed for city bike-share operations teams (Washington, D.C. — Capital Bikeshare). It delivers leakage-free 24-hour-ahead hourly demand forecasts from a strict `D-1 23:00` daily cutoff, backed by model-faithful explanations, counterfactual sanity checks, uncertainty classification, and exportable operational schedules.

---

## 1. Problem Statement & Objectives
City bike-share operations teams need reliable next-day hourly rental forecasts to stage bicycles, schedule rebalancing crews ahead of peak commuter waves, and anticipate low-demand maintenance windows.

**Core Objectives:**
1. Generate leakage-safe 24-hour-ahead hourly rental forecasts (`00:00–23:00`) from a strict `D-1 23:00` origin.
2. Benchmark three distinct forecasting paradigms (**HistGradientBoosting**, **SARIMA**, **Seasonal Naive**) chronologically with model selection frozen strictly on pre-test validation RMSE.
3. Provide model-faithful, plain-language explanations (`TreeSHAP`, Kalman state perturbations, `t - 168h` weekly deltas) without exposing raw feature keys to non-technical operators.
4. Validate explanations through automated and interactive counterfactual perturbations and communicate honest 3-tier uncertainty on holidays and unusual conditions.

---

## 2. Key Features
- **3-Page Consolidated Streamlit Workspace:** `01 · Overview`, `02 · Forecast Planner` (6 operational tabs: *Configure*, *Forecast*, *Weather Scenario*, *Operational Insights*, *Validation*, *Export*), and `03 · Model Performance & Insights` (Benchmark, Historical Insights, XAI Audits).
- **Persistent Global Date & Model State:** Changing the evaluation date or active model in the sidebar synchronizes across all three pages immediately.
- **Structured Top-3 Peak Hour Cards:** Displays **Time (`12h / 24h`)**, **Expected rentals**, **Typical demand comparison**, **Main reason**, **Quantified impact**, and **Operator action** directly in the Forecast Planner.
- **Interactive Counterfactual Validator & Model-Switch Demo:** Lets operators perturb legitimate forecast-time inputs (`D-1` activity, `D-7` anchor, prior-evening temperature, or workday flag), re-run the active model live, and verify `PASS` / `INCONCLUSIVE` / `FAIL` directional agreement.
- **Weather Scenario Simulation & Live Feed:** Separates historical UCI backtest proxies (`<= D-1 23:00`) from Open-Meteo Washington, D.C. weather (`38.9072°N, 77.0369°W`) and hypothetical what-if presets (*Normal*, *Rainy*, *Hot*, *Cold*, *Windy*, custom sliders).
- **Operational Exports:** Configurable peak reserve buffer (`ceil(peak * (1 + buffer%))`), 24-hour UTF-8 BOM + `QUOTE_NONNUMERIC` CSV schedule (with missing actuals left blank), and downloadable PDF Operations Briefings.

---

## 3. System Architecture & Data Flow

```mermaid
flowchart LR
    A["UCI hour.csv<br/>(17,379 obs hrs)"] --> B["Preprocessing<br/>(17,544 1h grid, NaN preserved)"]
    B --> C["Feature Engineering<br/>(Calendar + >=24h lags + causal wx)"]
    C --> D["3 Forecasting Models<br/>HistGBM · SARIMA · Seasonal Naive"]
    D --> E["Pre-Test 2-Fold Tuning<br/>(27 runs -> Val RMSE Winner)"]
    E --> F["28-Day Rolling Test<br/>(D-1 23:00 Origin Masking)"]
    F --> G["Explainability & Audits<br/>TreeSHAP · Kalman · Lag Delta"]
    G --> H["Streamlit 3-Page App<br/>Overview · Planner · Insights"]
```

Detailed architectural documentation: [docs/architecture.md](docs/architecture.md)

---

## 4. Forecasting Methodology & Verified Model Comparison

### Chronological Partition
- **Training:** `2011-01-01 00:00` to `2012-11-05 23:00` (`16,200` grid hours)
- **Pre-Test 2-Fold Validation:** `2012-10-09–2012-11-05` & `2012-11-06–2012-12-03` (`1,306` pooled observed hours; `27` tuning experiments)
- **Final Held-Out Test:** `2012-12-04 00:00` to `2012-12-31 23:00` (`28` days, `672` hourly slots / `670` observed records; `2` missing raw timestamps preserved as `NaN`)

### Verified Validation & Held-Out Test Metrics

| Model | Category | Val MAE | Val RMSE | Test MAE | Test MSE | Test RMSE | Test Runtime | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **HistGradientBoosting Regressor** | Feature-Based ML | **46.04** | **76.34** | **43.65** | **5,517.96** | **74.28** | `3.53s` | **Selected (Val RMSE)** |
| **SARIMA (Statsmodels)** | Classical Time Series | `67.56` | `100.10` | `69.45` | `12,063.36` | `109.83` | `6.15s` | Evaluated |
| **Seasonal-Naive Baseline (`t - 168h`)** | Weekly Baseline | `74.11` | `120.27` | `62.88` | `12,140.41` | `110.18` | `0.28s` | Baseline Reference |

- **Total End-to-End Evaluation Pipeline CPU Runtime:** `29.15s` (`< 600s` CPU limit).
- Full methodology & benchmark details: [docs/methodology.md](docs/methodology.md) | [docs/model_evaluation.md](docs/model_evaluation.md)

---

## 5. Explainability, Counterfactuals & Data Leakage Prevention
- **Model-Faithful Explainability:** Uses `shap.TreeExplainer` (`tree_path_dependent`) + Permutation Importance consistency for `HistGradientBoosting`, Kalman-filtered state & `workingday`/weather perturbations for `SARIMA`, and exact `t - 168h` weekly comparisons for `Seasonal Naive`.
- **Counterfactual Validation:** Automated and live interactive perturbations verify directional agreement (`PASS` / `INCONCLUSIVE` / `FAIL`) and `±5%` prior-day jitter stability.
- **Anti-Leakage Protocol:** `mask_future_observations()` masks all targets (`cnt`, `casual`, `registered`) and realized Day-D weather strictly `> D-1 23:00`. All demand lags use shifts `>= 24h`, and baseline weather uses causal `<= D-1 23:00` proxies.
- **Uncertainty Estimation:** 3-tier causal reliability flags (`Normal forecast conditions`, `Use caution`, `Lower reliability`) plus empirical 80% prediction intervals calibrated strictly from pre-test validation residuals (`81.64%` hourly test coverage for HistGBM).
- Deep-dive docs: [docs/explainability.md](docs/explainability.md) | [docs/data_leakage.md](docs/data_leakage.md)

---

## 6. Visual Overview

| Model Error Comparison (`MAE` & `RMSE`) | 28-Day Held-Out Test Alignment | Forecast Planner Export View |
| :---: | :---: | :---: |
| ![Model Comparison](results/figures/model_comparison_mae_rmse.png) | ![Test Alignment](results/figures/actual_vs_predicted_test.png) | ![Forecast Planner Export](docs/screenshots/01_forecast_planner_export.png) |

---

## 7. Repository Structure

```text
├── .github/workflows/ci.yml       # Automated pytest CI on push / PR to main
├── app/                           # 3-page Streamlit application & custom CSS
├── src/                           # Modular ML, forecasting, XAI, planning & monitoring engine
├── docs/                          # Architecture, methodology, evaluation, XAI, leakage & screenshots
├── data/                          # Raw UCI hour.csv & processed Parquet dataset
├── models/saved_models/           # Lightweight serialized joblib models (~180 KB total)
├── results/                       # Pre-test tuning, 28d forecasts, metrics, figures & core audits
├── notebooks/                     # Exploratory & modeling notebooks (01–04)
└── tests/                         # Automated pytest suite (60 tests)
```

---

## 8. Installation, Execution & Testing

```bash
# 1. Create & activate virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run the complete automated test suite
pytest tests -v

# 4. Launch the Streamlit dashboard
streamlit run app/streamlit_app.py
```

*(Optional)* Re-run the full training, validation selection, and 28-day evaluation pipeline (~30s on CPU):
```bash
## 8. Execution & Project Links

### Run the Project Locally

Execute the following command from the project root directory to run the forecasting pipeline:

```bash
python -m src.run_pipeline
```

### Project Resources

- **Demo Video:** [Watch CycleSense AI Demonstration](https://youtu.be/Bs0jKLKfyys)
- **Live Cloud Application:** [Launch CycleSense AI](https://cyclesense-bike-share-demand-planner-xbjjmf5yvuv2x3czmjkfjp.streamlit.app/)
- **GitHub Repository:** [CycleSense AI Source Code](https://github.com/sandhoshivany/cyclesense-ai)

---

## 9. Limitations & Future Improvements

### Known Limitations

- **Weather Data Availability:** Actual Day-D weather forecasts are not archived in the UCI `hour.csv` dataset. Therefore, historical backtesting relies on causal weather proxies using information available up to D-1 at 23:00.
- **City-Wide Dataset:** The UCI dataset provides city-wide hourly trip-start counts rather than station-level demand or real-time bicycle and dock inventory.
- **Limited Holiday Observations:** Only 21 public-holiday observations are available across the two-year dataset, resulting in greater prediction uncertainty for rare holiday conditions.

### Future Improvements

- **Station-Level Demand Forecasting:** Incorporate GBFS (General Bikeshare Feed Specification) dock and availability feeds for station-level demand disaggregation.
- **Multi-City Transfer Learning:** Extend the forecasting framework to multiple cities and geographical environments.
- **Automated Model Retraining:** Implement scheduled retraining pipelines to adapt models to changing demand patterns.
- **Real-Time Data Integration:** Integrate live weather conditions and bike availability feeds to improve operational decision-making.

---

## 10. Dataset Acknowledgement & Author

### Dataset Acknowledgement

Fanaee-T, Hadi, and João Gama. *Bike Sharing Dataset*. UCI Machine Learning Repository. Capital Bikeshare, Washington, D.C., 2011–2012.

**Dataset Source:** [UCI Machine Learning Repository – Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

### Author

**SandhoShivany**

Project: **CycleSense AI – Bike Sharing Demand Forecasting & Intelligent Decision Support**

Developed using Python, Machine Learning, Time-Series Forecasting, Explainable AI, and Streamlit.
