# Explainable AI Methodology — CycleSense AI

## 1. Why Explainability Matters for Bike-Share Operations
City bike-share operations staff must understand *why* tomorrow's demand is forecast to rise or fall before staging bicycles and scheduling rebalancing crews. Every explanation in CycleSense AI is computed directly from the active model using only information available at `D-1 23:00`, ensuring operators can audit peak windows, holiday caveats, and model behavior without exposing raw internal feature names.

---

## 2. Model-Specific Attribution Methods (No Shared Fake SHAP)
CycleSense AI **never** applies `TreeSHAP` to non-tree models. Each model uses an explanation method faithful to its actual mathematical mechanism:

| Model | Explanation Mechanism | Numerical Contribution Calculation |
|---|---|---|
| **HistGradientBoosting Regressor** | `shap.TreeExplainer(..., feature_perturbation="tree_path_dependent")` + Permutation Importance consistency (`Spearman rho`) | Exact additive SHAP values relative to training expected baseline ($E[f(X)] + \sum_j \phi_j = \hat{y}_{\text{raw}}$), grouped into plain-language concepts (e.g., `lag_24` -> *"Demand at the same hour yesterday"*). Any $\ge 0$ clipping on negative overnight outputs is disclosed explicitly when `> 0.01` rentals. |
| **Seasonal-Naive Baseline (`t - 168h`)** | Direct weekly lookup (`BaselineExplainer`) | Compares exact observed rentals from 7 days earlier (`D-7`) against training-period `(workingday, hr)` averages. Zero weather or tree-feature attributions are fabricated. |
| **SARIMA (`Statsmodels`)** | Exogenous toggling & Kalman-filtered state perturbation (`SarimaExplainer`) | Quantifies sensitivities by (a) toggling deterministic `workingday`, (b) shifting `D-1` filtered history toward comparable historical profiles, and (c) resetting exogenous weather (`wx_temp`, `wx_ws`) to mild clear norms. |

---

## 3. Day-Level & Top-3 Peak-Hour Explanations
- **Day-Level:** Reports predicted 24h total, comparable historical day total (same `workingday` & `season` in training data), absolute/percentage difference, and top non-clock drivers.
- **Top-3 Peak Hours:** Ranks the top 3 predicted hours and displays **Time (`12h / 24h`)**, **Expected rentals**, **Typical demand comparison**, **Main reason**, **Quantified impact**, and **Operator action** directly inside the Forecast Planner.

---

## 4. Honest Uncertainty & Leakage Prevention
- **3-Tier Causal Uncertainty (`uncertainty.py`):** Evaluates missing prior-day hours (`< 12` obs), public holidays (`holiday == 1`), rare calendar combinations (`< 5` training days), extreme prior-day demand (`<5th` or `>95th` pct), abrupt shifts (`>1.5σ`), causal prior-day bad weather, and inter-model disagreement without inventing synthetic confidence percentages.
- **Leakage Isolation:** `generate_explanation()` enforces `mask_future_observations(full_df, D-1 23:00)` before any attribution or counterfactual run; actual Day-D rentals never enter explanations.

---

## 5. Counterfactual Validation & Known Limitations
- **Automated & Interactive Counterfactuals (`counterfactual.py`, `explanation_validator.py`):** Perturbs legitimate forecast-time inputs (e.g., `D-1` demand, `D-7` anchor, `workingday` flag, or prior-evening temperature), re-runs the active model live, verifies directional agreement (`PASS` / `FAIL` / `INCONCLUSIVE`), and tests `±5%` prior-day jitter stability.
- **Known Limitations:** Realized Day-D weather is unavailable at forecast cutoff (`D-1 23:00`), and UCI `hour.csv` provides city-wide aggregate rentals without station/dock inventory.
