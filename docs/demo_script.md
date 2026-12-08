# CycleSense AI — Submission Demo Script (3–5 Minutes, No Unrelated Audio)

## Pre-Recording Setup
1. Confirm full test suite passes (`.\.venv\Scripts\python.exe -m pytest tests -v`).
2. Start the dashboard per `README.md`:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
   ```
3. Open at normal desktop resolution (`1440×900`, 100% zoom) with the sidebar expanded.

---

## Demonstration Flow (~4 Minutes Total)

1. **0:00 – 0:50 | Normal Working Day (`01 · Overview` -> `02 · Forecast Planner` on `2012-12-11`)**
   - On `01 · Overview`, point out the clean typography (`Manrope` headings + `Inter` body), the **`HISTORICAL WEATHER DATA — UCI DATASET (2011–2012)`** boundary indicator (explicitly separated from live 2026 weather reference), key 24h KPIs (`4,542` predicted rentals, dual `12h (24h)` peak/low windows), and Historical Demand Patterns snapshot.
   - Click `02 · Forecast Planner` in the sidebar and walk briefly through **Sections A–F**:
     - **Section A** (shared `Evaluation Date (28-Day Window)` + Planning Buffer slider + `670 / 672` observed-slot note).
     - **Section B** (5-metric Daily Demand Summary) & **Section C** (Actual vs. Predicted 24-hour curve).
     - Expand **Section D (Weather What-If Analysis)** and switch preset to **Rainy conditions** (`~2,845` scenario-adjusted demand vs `4,542` baseline) — then collapse Section D or scroll to **Section E** to show synchronized cautions, peak hours, recommendations, and **Download Selected Day CSV** (24 complete Excel-ready rows).

2. **0:50 – 1:35 | Baseline Comparison — Switching to Seasonal Naive**
   - In the sidebar `Active Model` dropdown, select **Seasonal Naive** on `2012-12-11`.
   - Confirm Sections A–E (`Baseline Daily Demand`, chart, Peak Hours, plain-language explanation `Last-Week Same-Hour Baseline`, accuracy card `MAE 62.88 / RMSE 110.18`) update immediately, and point out the explicit weather-invariance notice inside Section D.

3. **1:35 – 2:20 | Holiday Day Forecast (`2012-12-25` — Christmas Day)**
   - Switch `Active Model` back to **HistGradientBoosting Regressor** and change `Evaluation Date (28-Day Window)` in the sidebar to `2012-12-25`.
   - Highlight the **`🎄 25 December 2012 — Christmas Day`** (`HOLIDAY`) banner and dynamic caution box explaining irregular leisure travel on rare public holidays (`21` holiday days in 2011–2012 history).
   - Navigate briefly to `01 · Overview` or `03 · Model Performance & Insights` to prove `2012-12-25` stays synchronized globally across all pages.

4. **2:20 – 3:05 | Model Comparison & Validation-Based Selection (`03 · Model Performance & Insights`)**
   - Open `03 · Model Performance & Insights`.
   - Show the **Pre-Test Validation Leaderboard** (`1,306 hrs`: `HistGradientBoosting` `Val RMSE 76.34` < `SARIMA 100.10` < `Seasonal Naive 120.27`) vs. **Held-Out 28-Day Test Results** (`670 / 672` observed hrs: `HistGradientBoosting` `MAE 43.65`, `MSE 5,517.96`, `RMSE 74.28`).
   - Emphasize that `HistGradientBoosting` was frozen strictly by lowest pre-test Validation RMSE before evaluating December test data.

5. **3:05 – 3:45 | Counterfactual & Invariance Explanation Checks (`Section F1` & `XAI Audits`)**
   - Open `Section F1` on `02 · Forecast Planner` (or `XAI Audits, Coverage & Methods` tab on Page 3) to show the **One-Factor Counterfactual Test** table (`Original` vs. `Modified factor`, numerical delta, `PASS`) and verify that `Seasonal Naive` shows exactly `0.0` change under weather overrides.

6. **3:45 – 4:15 | 30-Second Information Availability & Leakage Prevention Statement**
   - Deliver concisely: *"For every forecast date, CycleSense AI enforces a strict 11:00 PM prior-evening cutoff (`D-1 23:00`). Future targets and realized next-day weather are masked completely (`mask_future_observations`). Historical evaluation uses strictly UCI prior-evening weather history rather than live current-year Open-Meteo data, keeps missing hours (`670` observed of `672` slots) blank without fabrication, and selects the production model strictly on pre-test validation folds."*
