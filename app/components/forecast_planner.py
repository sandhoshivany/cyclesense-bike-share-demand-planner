"""02 · Forecast Planner — Compact 6-Tab Operational Workspace."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from app.components.forecast_chart import render_forecast_chart_block
from app.components.peak_hours import render_peak_and_low_windows
from app.components.recommendation_panel import (
    render_operator_summary_and_recommendations,
    render_technical_explanations_section,
)
from app.components.sidebar import OPERATOR_MODEL_LABELS
from src.data.holidays import get_holiday_context
from src.data.weather_api import (
    WEATHER_CATEGORY_LABELS,
    WEATHER_SCENARIO_PRESETS,
    get_live_weather_for_target_date,
    resolve_active_scenario_override,
)
from src.decision_support.briefing_generator import (
    build_daily_operations_briefing,
    generate_briefing_pdf_bytes,
)
from src.decision_support.fleet_simulator import simulate_fleet_preparation
from src.explainability.counterfactual import run_interactive_counterfactual_demo
from src.explainability.explanation_generator import generate_explanation
from src.explainability.explanation_validator import validate_explanation_for_day
from src.explainability.uncertainty import assess_retrospective_weather_context
from src.forecasting.rolling_forecaster import (
    build_feature_leakage_audit_table,
    mask_future_observations,
)
from src.planning.availability import (
    build_selected_day_export_csv,
    compute_peak_bike_requirement,
)
from src.utils.formatting import format_hour_dual


def _persist_wx_mode() -> None:
    if "planner_wx_mode_select" in st.session_state:
        st.session_state["_persisted_wx_mode"] = st.session_state["planner_wx_mode_select"]


def _persist_wx_sliders() -> None:
    for wkey, pkey in (
        ("wx_slider_temp", "_persisted_wx_temp"),
        ("wx_slider_hum", "_persisted_wx_hum"),
        ("wx_slider_wind", "_persisted_wx_wind"),
        ("wx_slider_ws", "_persisted_wx_ws"),
    ):
        if wkey in st.session_state:
            st.session_state[pkey] = st.session_state[wkey]


def render_forecast_planner_page(
    selected_date: str,
    active_model: Any,
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    official_day_df: pd.DataFrame,
    pi_info: Dict[str, Any],
    live_weather: Dict[str, Any],
    active_model_metrics: Optional[Dict[str, Any]] = None,
    daily_predictions_by_model: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """Render compact 6-tab Forecast Planner preserving shared date/model and full pipeline parity."""
    target_day = pd.Timestamp(selected_date).normalize()
    origin = target_day - pd.Timedelta(hours=1)
    masked_df = mask_future_observations(full_df, origin)
    holiday_ctx = get_holiday_context(target_day, full_df=full_df)
    horizon_info = get_live_weather_for_target_date(live_weather, selected_date)

    is_snaive = active_model.model_key == "seasonal_naive"
    op_model_label = OPERATOR_MODEL_LABELS.get(active_model.model_key, active_model.display_name)
    m_mae = float((active_model_metrics or {}).get("mae", 0.0))
    m_rmse = float((active_model_metrics or {}).get("rmse", 0.0))
    metrics_str = f"Test MAE {m_mae:.2f} &bull; RMSE {m_rmse:.2f}" if active_model_metrics else "28-Day Evaluation"

    # Resolve causal baseline weather & active Weather Scenario session values cleanly upfront
    d1_slice = masked_df.loc[(masked_df.index >= target_day - pd.Timedelta(days=1)) & (masked_df.index <= origin)]
    base_temp_c = float(d1_slice["temp"].mean() * 41.0) if not d1_slice.empty else 15.0
    base_hum_pct = float(d1_slice["hum"].mean() * 100.0) if not d1_slice.empty else 62.0
    base_wind_kmh = float(d1_slice["windspeed"].mean() * 67.0) if not d1_slice.empty else 12.0
    base_ws = int(round(float(d1_slice["weathersit"].mean()))) if not d1_slice.empty else 1

    preset_options = ["baseline", "live_dc", "normal", "rainy", "hot", "cold", "windy", "custom"]
    preset_labels = {
        "baseline": "Historical Baseline (UCI Dataset Prior-Evening Proxy)",
        "live_dc": "Simulated Open-Meteo Weather Profile (Hypothetical)",
        "normal": WEATHER_SCENARIO_PRESETS["normal"]["label"],
        "rainy": WEATHER_SCENARIO_PRESETS["rainy"]["label"],
        "hot": WEATHER_SCENARIO_PRESETS["hot"]["label"],
        "cold": WEATHER_SCENARIO_PRESETS["cold"]["label"],
        "windy": WEATHER_SCENARIO_PRESETS["windy"]["label"],
        "custom": "Custom Hypothetical Sliders",
    }

    if "_persisted_wx_mode" not in st.session_state or st.session_state["_persisted_wx_mode"] not in preset_options:
        st.session_state["_persisted_wx_mode"] = "baseline"
    if "planner_wx_mode_select" not in st.session_state or st.session_state["planner_wx_mode_select"] not in preset_options:
        st.session_state["planner_wx_mode_select"] = st.session_state["_persisted_wx_mode"]
    else:
        st.session_state["_persisted_wx_mode"] = st.session_state["planner_wx_mode_select"]
    current_mode = st.session_state["_persisted_wx_mode"]

    live_hourly_ready = (
        current_mode == "live_dc"
        and bool(live_weather.get("available"))
        and live_weather.get("hourly_df") is not None
        and not live_weather["hourly_df"].empty
    )

    if live_hourly_ready:
        lw_df = live_weather["hourly_df"].head(24).copy()
        init_temp = float(lw_df["temp_c"].mean())
        init_hum = float(lw_df["humidity_pct"].mean())
        init_wind = float(lw_df["wind_kmh"].mean())
        init_ws = int(lw_df["weathersit"].mode().iloc[0])
        source_badge = (
            f"Hypothetical Projection: Live Open-Meteo 24h profile ({live_weather.get('fetched_at', '')}) "
            f"simulated onto {selected_date}"
        )
    elif current_mode in WEATHER_SCENARIO_PRESETS:
        p = WEATHER_SCENARIO_PRESETS[current_mode]
        init_temp = float(p["temp_c"])
        init_hum = float(p["humidity_pct"])
        init_wind = float(p["wind_kmh"])
        init_ws = int(p["weathersit"])
        source_badge = f"Hypothetical Scenario: {p['label']}"
    else:
        init_temp = round(base_temp_c, 1)
        init_hum = round(base_hum_pct, 0)
        init_wind = round(base_wind_kmh, 0)
        init_ws = max(1, min(4, base_ws))
        source_badge = (
            "Live Feed Offline — Historical UCI Prior-Evening Proxy Active"
            if current_mode == "live_dc"
            else "HISTORICAL WEATHER DATA — UCI DATASET"
        )

    sync_token = f"{selected_date}::{current_mode}"
    init_tuple = (
        round(float(np.clip(init_temp, -5.0, 38.0)), 1),
        round(float(np.clip(init_hum, 20.0, 100.0)), 0),
        round(float(np.clip(init_wind, 0.0, 50.0)), 0),
        int(max(1, min(4, init_ws))),
    )
    if st.session_state.get("_wx_sync_token") != sync_token:
        st.session_state["wx_slider_temp"] = init_tuple[0]
        st.session_state["wx_slider_hum"] = float(init_tuple[1])
        st.session_state["wx_slider_wind"] = float(init_tuple[2])
        st.session_state["wx_slider_ws"] = init_tuple[3]
        st.session_state["_persisted_wx_temp"] = init_tuple[0]
        st.session_state["_persisted_wx_hum"] = float(init_tuple[1])
        st.session_state["_persisted_wx_wind"] = float(init_tuple[2])
        st.session_state["_persisted_wx_ws"] = init_tuple[3]
        st.session_state["_wx_sync_defaults"] = init_tuple
        st.session_state["_wx_sync_token"] = sync_token
    else:
        if "wx_slider_temp" not in st.session_state and "_persisted_wx_temp" in st.session_state:
            st.session_state["wx_slider_temp"] = st.session_state["_persisted_wx_temp"]
        if "wx_slider_hum" not in st.session_state and "_persisted_wx_hum" in st.session_state:
            st.session_state["wx_slider_hum"] = st.session_state["_persisted_wx_hum"]
        if "wx_slider_wind" not in st.session_state and "_persisted_wx_wind" in st.session_state:
            st.session_state["wx_slider_wind"] = st.session_state["_persisted_wx_wind"]
        if "wx_slider_ws" not in st.session_state and "_persisted_wx_ws" in st.session_state:
            st.session_state["wx_slider_ws"] = st.session_state["_persisted_wx_ws"]

    temp_c = float(st.session_state.get("wx_slider_temp", init_tuple[0]))
    humidity_pct = float(st.session_state.get("wx_slider_hum", init_tuple[1]))
    wind_kmh = float(st.session_state.get("wx_slider_wind", init_tuple[2]))
    weathersit = int(st.session_state.get("wx_slider_ws", init_tuple[3]))
    st.session_state["_persisted_wx_temp"] = temp_c
    st.session_state["_persisted_wx_hum"] = humidity_pct
    st.session_state["_persisted_wx_wind"] = wind_kmh
    st.session_state["_persisted_wx_ws"] = weathersit
    sync_defs = st.session_state.get("_wx_sync_defaults", init_tuple)

    scen_resolved = resolve_active_scenario_override(
        mode=current_mode,
        temp_c=temp_c,
        humidity_pct=humidity_pct,
        wind_kmh=wind_kmh,
        weathersit=weathersit,
        sync_defaults=sync_defs,
        selected_date=selected_date,
        live_weather=live_weather,
    )
    wx_override = scen_resolved["wx_override"]
    scenario_label = scen_resolved["scenario_label"]

    if wx_override is not None:
        if is_snaive:
            scenario_day_df = official_day_df.copy()
        else:
            scenario_day_df = active_model.predict_day(masked_df, target_day, weather_override=wx_override)
            if "actual_demand" in official_day_df.columns:
                scenario_day_df = scenario_day_df.merge(
                    official_day_df[["hr", "actual_demand"]], on="hr", how="left"
                )
    else:
        scenario_day_df = official_day_df.copy()

    base_interval_df = pi_info["interval_df"].sort_values("hr").copy()
    if wx_override is not None and not is_snaive:
        q_lo = float(pi_info.get("q_low_offset", -40.0))
        q_hi = float(pi_info.get("q_high_offset", 40.0))
        scen_preds = scenario_day_df.sort_values("hr")["predicted_demand"].to_numpy(dtype=float)
        scenario_interval_df = base_interval_df.copy()
        scenario_interval_df["central_forecast"] = np.round(scen_preds, 1)
        scenario_interval_df["lower_bound"] = np.round(np.clip(scen_preds + q_lo, 0.0, None), 1)
        scenario_interval_df["upper_bound"] = np.round(np.maximum(scen_preds, np.clip(scen_preds + q_hi, 0.0, None)), 1)
    else:
        scenario_interval_df = base_interval_df

    scen_hourly_sum_lo = float(scenario_interval_df["lower_bound"].sum())
    scen_hourly_sum_hi = float(scenario_interval_df["upper_bound"].sum())
    base_cal_lo = float(pi_info.get("daily_lower_sum", max(0.0, float(official_day_df["predicted_demand"].sum()) * 0.85)))
    base_cal_hi = float(pi_info.get("daily_upper_sum", float(official_day_df["predicted_demand"].sum()) * 1.15))
    scenario_active_for_model = bool(wx_override is not None and not is_snaive)

    buffer_pct = int(st.session_state.get("planner_buffer_pct", 10))
    base_total = float(official_day_df["predicted_demand"].sum())
    scen_total = float(scenario_day_df["predicted_demand"].sum())
    delta_total = scen_total - base_total
    delta_pct = (delta_total / base_total * 100.0) if base_total > 0 else 0.0
    scen_peak_row = scenario_day_df.loc[scenario_day_df["predicted_demand"].idxmax()]
    buffer_info = compute_peak_bike_requirement(scenario_day_df, buffer_pct=float(buffer_pct))

    explanation = generate_explanation(
        active_model,
        full_df,
        target_day,
        train_df,
        daily_predictions_by_model=daily_predictions_by_model,
        weather_override=wx_override,
    )
    validation_report = validate_explanation_for_day(
        active_model,
        full_df,
        target_day,
        train_df,
        weather_override=wx_override,
    )
    retro_wx = assess_retrospective_weather_context(full_df, target_day)
    unc = explanation["uncertainty"]
    rel_label = unc["reliability_label"]

    wx_status_pill = (
        "LIVE OPEN-METEO FORECAST"
        if horizon_info.get("matched")
        else ("SIMULATED WEATHER SCENARIO" if wx_override is not None else "HISTORICAL WEATHER DATA — UCI DATASET")
    )

    # Compact Header + Holiday Banner
    st.markdown(
        f"""
        <div class="cs-page-header">
            <h1 class="cs-page-title">02 · Forecast Planner</h1>
            <div class="cs-meta-strip" style="border-top:none; margin-top:0.35rem; padding-top:0;">
                <div>Date: <strong>{selected_date}</strong> ({holiday_ctx['weekday_name']})</div>
                <div>Approach: <strong>{op_model_label}</strong></div>
                <div>{metrics_str}</div>
                <div><span class="cs-badge cs-badge-teal">{wx_status_pill}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    banner_type = holiday_ctx.get("banner_type", "workingday")
    banner_badge_cls = (
        "cs-badge-inconclusive"
        if banner_type in {"holiday", "holiday_eve"}
        else ("cs-badge-lime" if banner_type == "post_holiday" else "cs-badge-teal")
    )
    banner_notice_cls = "cs-notice cs-notice-warn" if banner_type == "holiday" else "cs-notice"
    st.markdown(
        f"""
        <div class="{banner_notice_cls}" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; padding:0.65rem 1rem; margin:0.35rem 0 0.7rem 0;">
            <div><strong>{holiday_ctx['banner_title']}</strong> &mdash; <span style="color:#CBD5E1;">{holiday_ctx['banner_message']}</span></div>
            <span class="cs-badge {banner_badge_cls}">{holiday_ctx['calendar_badge']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Compact 6-Section Planner Navigation ──
    tab_cfg, tab_fc, tab_wx, tab_ops, tab_val, tab_exp = st.tabs(
        [
            "Configure",
            "Forecast",
            "Weather Scenario",
            "Operational Insights",
            "Validation",
            "Export",
        ]
    )

    # ── 1. CONFIGURE ──
    with tab_cfg:
        cfg_left, cfg_right = st.columns([1.45, 1.0], gap="medium")
        with cfg_left:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="cs-card-title">Forecast Configuration</div>
                    <div class="cs-table-wrap">
                        <table class="cs-clean-table">
                            <tbody>
                                <tr><td style="color:#94A3B8; width:205px;">Selected Forecast Date</td><td><strong>{selected_date}</strong> ({holiday_ctx['weekday_name']} &bull; {holiday_ctx['calendar_badge']}) &mdash; synced globally from sidebar</td></tr>
                                <tr><td style="color:#94A3B8;">Forecasting Approach</td><td><strong>{op_model_label}</strong></td></tr>
                                <tr><td style="color:#94A3B8;">Historical Data Period</td><td>2011–2012 UCI Capital Bikeshare (17,379 observed hours; 28-day evaluation covers 670 / 672 slots)</td></tr>
                                <tr><td style="color:#94A3B8;">Weather Data Source</td><td><strong>{wx_status_pill}</strong> (prior-evening 11:00 PM history for baseline; open-ended what-if in Scenario tab)</td></tr>
                            </tbody>
                        </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with cfg_right:
            with st.container(border=True):
                st.markdown('<div class="cs-card-title">Operational Planning Buffer</div>', unsafe_allow_html=True)
                buffer_pct = st.slider(
                    "Operational Planning Buffer (%)",
                    min_value=0,
                    max_value=40,
                    value=10,
                    step=5,
                    key="planner_buffer_pct",
                    help="Safety margin added on top of expected peak hourly rentals when staging city-wide bicycle supply.",
                )
                buffer_info = compute_peak_bike_requirement(scenario_day_df, buffer_pct=float(buffer_pct))
                st.markdown(
                    f"""
                    <div style="font-size:15px; color:#CBD5E1; line-height:1.6; margin-top:0.35rem;">
                        Peak Demand Hour: <strong style="color:#F8FAFC;">{buffer_info['peak_hour_label']}</strong> ({buffer_info['expected_peak_rounded']:,} rentals/hr)<br/>
                        Reserve Margin (+{buffer_pct}%): <strong style="color:#5EEAD4;">+{buffer_info['additional_buffer']:,} bikes</strong><br/>
                        Suggested City-Wide Capacity: <strong style="color:#BEF264;">{buffer_info['suggested_planning_capacity']:,} bikes</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── 2. FORECAST (Two Prominent Demand Panels + Comparison Strip + Large Chart) ──
    with tab_fc:
        delta_cls = "cs-kpi-delta-lime" if delta_total >= 0 else "cs-kpi-delta-warn"
        st.markdown(
            f"""
            <div class="cs-demand-duo">
                <div class="cs-demand-panel">
                    <div class="cs-demand-lbl">Expected Baseline Demand</div>
                    <div class="cs-demand-val">{base_total:,.0f}<span class="cs-demand-unit">rentals / 24h</span></div>
                    <div class="cs-demand-def">Historical UCI prior-evening (11:00 PM) forecast baseline &mdash; unchanged by hypothetical weather overrides.</div>
                </div>
                <div class="cs-demand-panel cs-demand-panel-scenario">
                    <div class="cs-demand-lbl">Scenario-Adjusted Demand</div>
                    <div class="cs-demand-val">{scen_total:,.0f}<span class="cs-demand-unit">rentals / 24h</span></div>
                    <div class="cs-demand-def">Active displayed forecast under: <strong>{scenario_label}</strong>.</div>
                </div>
            </div>
            <div class="cs-compare-strip">
                <div>
                    <div class="cs-compare-item-lbl">Absolute Change</div>
                    <div class="cs-compare-item-val">{delta_total:+,.0f} rentals</div>
                    <div class="cs-compare-item-sub">Scenario vs. baseline 24h sum</div>
                </div>
                <div>
                    <div class="cs-compare-item-lbl">Percentage Change</div>
                    <div class="cs-compare-item-val"><span class="{delta_cls}">{delta_pct:+.1f}%</span></div>
                    <div class="cs-compare-item-sub">Net simulated weather effect</div>
                </div>
                <div>
                    <div class="cs-compare-item-lbl">Peak Demand Hour</div>
                    <div class="cs-compare-item-val">{format_hour_dual(int(scen_peak_row["hr"]))}</div>
                    <div class="cs-compare-item-sub"><span class="cs-kpi-delta-teal">{float(scen_peak_row["predicted_demand"]):,.0f}</span> predicted rentals/hr</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            render_forecast_chart_block(
                baseline_df=official_day_df,
                scenario_df=scenario_day_df if wx_override is not None else None,
                interval_df=scenario_interval_df,
                scenario_label=scenario_label,
                selected_date=selected_date,
            )

    # ── 3. WEATHER SCENARIO ──
    with tab_wx:
        st.markdown(
            f'<div class="cs-notice" style="margin-top:0;">'
            f'<strong>Hypothetical Weather Simulation ({source_badge}):</strong> Adjusting conditions below simulates '
            f'hypothetical Day-D weather impact without overwriting the original historical baseline or implying a live weather forecast for 2012.</div>',
            unsafe_allow_html=True,
        )
        wx_ctrl, wx_comp = st.columns([1.35, 1.0], gap="medium")
        with wx_ctrl:
            with st.container(border=True):
                st.markdown('<div class="cs-card-title">Weather What-If Analysis Controls</div>', unsafe_allow_html=True)
                st.selectbox(
                    "Weather Input Source / Scenario Preset",
                    options=preset_options,
                    format_func=lambda k: preset_labels[k],
                    key="planner_wx_mode_select",
                    on_change=_persist_wx_mode,
                )
                s1, s2 = st.columns(2, gap="medium")
                with s1:
                    st.slider("Temperature (°C)", min_value=-5.0, max_value=38.0, step=0.5, key="wx_slider_temp", on_change=_persist_wx_sliders)
                    st.slider("Wind Speed (km/h)", min_value=0.0, max_value=50.0, step=1.0, key="wx_slider_wind", on_change=_persist_wx_sliders)
                with s2:
                    st.slider("Humidity (%)", min_value=20.0, max_value=100.0, step=2.0, key="wx_slider_hum", on_change=_persist_wx_sliders)
                    st.selectbox(
                        "Weather Condition",
                        options=[1, 2, 3, 4],
                        format_func=lambda k: WEATHER_CATEGORY_LABELS[k],
                        key="wx_slider_ws",
                        on_change=_persist_wx_sliders,
                    )
                if is_snaive:
                    st.markdown(
                        """
                        <div class="cs-notice cs-notice-warn">
                            <strong>Model Limitation Notice:</strong> Last-Week Same-Hour Baseline (Seasonal Naive) copies rentals
                            strictly from 7 days earlier and does not incorporate weather inputs. Switch Active Model
                            in the sidebar to simulate weather-driven demand shifts.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        with wx_comp:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="cs-card-title">Baseline vs. Scenario Impact</div>
                    <div style="font-size:15px; color:#E2E8F0; line-height:1.72;">
                        <div><strong>Original Historical Baseline:</strong> {base_total:,.0f} rentals</div>
                        <div><strong>Hypothetical Scenario Forecast:</strong> <span style="color:#5EEAD4; font-weight:700;">{scen_total:,.0f} rentals</span></div>
                        <div><strong>Absolute Change:</strong> {delta_total:+,.0f} rentals ({delta_pct:+.1f}%)</div>
                        <div><strong>Projected Peak Hour:</strong> {format_hour_dual(int(scen_peak_row["hr"]))} ({float(scen_peak_row["predicted_demand"]):,.0f}/hr)</div>
                    </div>
                    <div class="cs-notice" style="margin-top:0.85rem;">
                        <strong>Scenario Integrity:</strong> Historical baseline metrics and held-out test scores remain untouched.
                        Switch to the <strong>Forecast</strong>, <strong>Operational Insights</strong>, or <strong>Export</strong> tabs to view synchronized updates.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── 4. OPERATIONAL INSIGHTS ──
    with tab_ops:
        b_color = unc.get("badge_color", "green")
        rel_badge = "cs-badge-pass" if b_color == "green" else ("cs-badge-inconclusive" if b_color == "amber" else "cs-badge-fail")
        reasons_html = "".join(f"<li>{r}</li>" for r in unc.get("reasons", []))
        retro_html = (
            f'<div style="margin-top:0.5rem; padding:0.45rem 0.75rem; border-left:2px solid #F59E0B; '
            f'background:rgba(245,158,11,0.10); font-size:15px; color:#CBD5E1;">{retro_wx.get("interpretation_note", "")}</div>'
            if (retro_wx.get("is_bad_weather_day") or retro_wx.get("is_holiday"))
            else ""
        )

        ops_range_html = (
            f"<strong>Summed Scenario Hourly Bounds (Uncalibrated 24h Sum):</strong> "
            f"{scen_hourly_sum_lo:,.0f}–{scen_hourly_sum_hi:,.0f} "
            f"<span style='color:#94A3B8; font-size:13.5px;'>"
            f"(not a statistically calibrated daily confidence interval; calibrated baseline 80% daily range: {base_cal_lo:,.0f}–{base_cal_hi:,.0f})</span>"
            if scenario_active_for_model
            else f"<strong>Calibrated 80% Daily Range (Validation Daily Residuals):</strong> "
            f"{base_cal_lo:,.0f}–{base_cal_hi:,.0f} "
            f"<span style='color:#94A3B8; font-size:13.5px;'>(uncalibrated sum of 24 hourly bounds: {scen_hourly_sum_lo:,.0f}–{scen_hourly_sum_hi:,.0f})</span>"
        )
        st.markdown(
            f"""
            <div class="cs-card" style="margin-bottom:0.8rem;">
                <div class="cs-card-title" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span>Forecast Reliability &amp; Operational Readiness ({selected_date})</span>
                    <span class="cs-badge {rel_badge}">{rel_label}</span>
                </div>
                <div style="font-size:15px; color:#F8FAFC; margin-bottom:0.35rem;">
                    <strong>Suggested City-Wide Peak Capacity (+{buffer_pct}% buffer):</strong>
                    <span style="color:#BEF264; font-weight:700;">{buffer_info['suggested_planning_capacity']:,} bikes</span>
                    ({buffer_info['expected_peak_rounded']:,} peak + {buffer_info['additional_buffer']:,} reserve at {buffer_info['peak_hour_label']}) &bull;
                    {ops_range_html}
                </div>
                <ul style="font-size:14.5px; color:#CBD5E1; margin:0.25rem 0 0.45rem 1.2rem; line-height:1.54;">
                    {reasons_html}
                </ul>
                <div style="font-size:14.5px; color:#94A3B8;">
                    <strong style="color:#F8FAFC;">Guidance:</strong> {unc.get("interpretation_guidance", "")}
                </div>
                {retro_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_peak_and_low_windows(scenario_day_df, explanation=explanation)

        summary_text = f"{scenario_label} | Temp {temp_c:.1f}°C, Humidity {humidity_pct:.0f}%, Wind {wind_kmh:.0f} km/h | +{buffer_pct}% Peak Buffer"
        rec_bundle = render_operator_summary_and_recommendations(
            day_df=scenario_day_df,
            explanation=explanation,
            scenario_summary=summary_text,
            weather_override=wx_override,
            buffer_info=buffer_info,
            holiday_ctx=holiday_ctx,
        )

    # ── 5. VALIDATION ──
    with tab_val:
        val_interval_note = (
            f"Active Scenario <strong>Summed Hourly Bounds</strong> from <code>scenario_interval_df</code>: "
            f"<strong>{scen_hourly_sum_lo:,.0f}–{scen_hourly_sum_hi:,.0f}</strong> (uncalibrated 24h sum of shifted hourly intervals—not a statistically calibrated daily confidence interval; "
            f"calibrated historical baseline 80% daily prediction interval is {base_cal_lo:,.0f}–{base_cal_hi:,.0f} from pre-test validation residuals)."
            if scenario_active_for_model
            else f"Calibrated Baseline 80% Daily Prediction Interval ({base_cal_lo:,.0f}–{base_cal_hi:,.0f}) is calibrated strictly from "
            f"pre-test daily-total validation residuals (distinct from uncalibrated sum of 24 hourly bounds: {scen_hourly_sum_lo:,.0f}–{scen_hourly_sum_hi:,.0f})."
        )
        st.markdown(
            f"""
            <div class="cs-card" style="margin-bottom:0.85rem;">
                <div class="cs-card-title">Forecast Trust, Origin Cutoff &amp; Data Integrity</div>
                <div class="cs-table-wrap">
                    <table class="cs-clean-table">
                        <tbody>
                            <tr><td style="color:#94A3B8; width:235px;">Forecast Origin &amp; Leakage Cutoff</td><td>Every prediction for Day D uses strictly information available at or before <strong>11:00 PM on Day D-1</strong> (<code>mask_future_observations</code>); realized targets and realized Day-D weather are masked.</td></tr>
                            <tr><td style="color:#94A3B8;">Historical Data &amp; Missing Slots</td><td>UCI Capital Bikeshare (<code>17,379</code> observed hours, 2011–2012). <strong>The evaluation covers 28 days (672 expected hourly slots). The source dataset contains 670 observed hourly records, with two missing hourly timestamps</strong> preserved cleanly as blank without fabrication.</td></tr>
                            <tr><td style="color:#94A3B8;">Validation vs. Held-Out Test</td><td>Model selection (<code>HistGradientBoosting</code>, <code>Val RMSE 76.34</code>) was frozen strictly on pooled 2-fold pre-test validation (1,306 hrs) before evaluating the untouched 28-day December test set (<code>MAE 43.65, RMSE 74.28</code>).</td></tr>
                            <tr><td style="color:#94A3B8;">Reliability &amp; Uncertainty Status</td><td><strong>{rel_label}</strong> &mdash; {unc.get("condition_category", "")}. {val_interval_note}</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                '<div class="cs-section-kicker">Interactive Explanation Verification</div>'
                '<div class="cs-card-title">Live Counterfactual What-If Perturbation Check</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Select a legitimate forecast-time input (known at or before D-1 11:00 PM), perturb it, "
                "and re-run the active model live to verify that both predictions and explanations respond coherently."
            )
            cf_factor_options = [
                "yesterday_demand",
                "last_week_demand",
                "weather_temp",
                "workingday_toggle",
            ]
            cf_factor_labels = {
                "yesterday_demand": "Prior-Day Rental Activity (<= D-1 11:00 PM)",
                "last_week_demand": "Same Hour One Week Earlier (D-7 Anchor)",
                "weather_temp": "Air Temperature Input (°C)",
                "workingday_toggle": "Working-Day vs. Weekend/Holiday Schedule",
            }
            cf_c1, cf_c2 = st.columns([1.2, 1.0], gap="medium")
            with cf_c1:
                cf_factor = st.selectbox(
                    "Factor to Perturb",
                    options=cf_factor_options,
                    format_func=lambda k: cf_factor_labels[k],
                    key="val_cf_factor_select",
                )
            with cf_c2:
                if cf_factor in {"yesterday_demand", "last_week_demand"}:
                    cf_shift_pct = float(
                        st.slider(
                            "Demand Adjustment (%)",
                            min_value=-40,
                            max_value=40,
                            value=-30,
                            step=5,
                            key="val_cf_shift_pct",
                        )
                    )
                    cf_temp_shift = 0.0
                elif cf_factor == "weather_temp":
                    cf_temp_shift = float(
                        st.slider(
                            "Temperature Shift (°C)",
                            min_value=-10.0,
                            max_value=10.0,
                            value=-6.0,
                            step=1.0,
                            key="val_cf_temp_shift",
                        )
                    )
                    cf_shift_pct = 0.0
                else:
                    st.info("Schedule flag toggles Workday (1) ↔ Weekend / Holiday (0).")
                    cf_shift_pct = 0.0
                    cf_temp_shift = 0.0

            live_cf = run_interactive_counterfactual_demo(
                model=active_model,
                full_df=full_df,
                target_date=target_day,
                train_df=train_df,
                factor_key=cf_factor,
                shift_pct=cf_shift_pct,
                temp_shift_c=cf_temp_shift,
                weather_override=wx_override,
            )
            cf_badge_cls = (
                "cs-badge-pass"
                if live_cf["validation_status"] == "PASS"
                else ("cs-badge-inconclusive" if live_cf["validation_status"] == "INCONCLUSIVE" else "cs-badge-fail")
            )
            st.markdown(
                f'<div style="margin:0.35rem 0 0.55rem 0;">'
                f'<span class="cs-badge {cf_badge_cls}">Validation Status: {live_cf["validation_status"]}</span> '
                f'<span style="color:#CBD5E1; font-size:14.5px; margin-left:0.5rem;">'
                f'Agreement With Explanation: <strong>{"Yes" if live_cf["agrees_with_explanation"] else "No / Inconclusive"}</strong></span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            cf_summary_df = pd.DataFrame(
                [
                    {
                        "Metric": "Perturbed Input Value",
                        "Original Run": live_cf["original_factor_value"],
                        "Modified Run": live_cf["modified_factor_value"],
                        "Difference": live_cf["expected_direction"].title(),
                    },
                    {
                        "Metric": "24-Hour Total Forecast",
                        "Original Run": f"{live_cf['original_daily_total']:,.0f} rentals",
                        "Modified Run": f"{live_cf['new_daily_total']:,.0f} rentals",
                        "Difference": f"{live_cf['daily_delta']:+,.1f} rentals",
                    },
                    {
                        "Metric": "Peak Hour Forecast",
                        "Original Run": f"{live_cf['original_peak_val']:,.1f}/hr ({format_hour_dual(live_cf['original_peak_hr'])})",
                        "Modified Run": f"{live_cf['new_peak_val']:,.1f}/hr ({format_hour_dual(live_cf['new_peak_hr'])})",
                        "Difference": f"{live_cf['peak_delta']:+.1f} rentals/hr",
                    },
                ]
            )
            st.dataframe(cf_summary_df, width="stretch", hide_index=True)
            st.markdown(
                f'<div class="cs-notice" style="margin-top:0.4rem;">{live_cf["validation_message"]}</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Inspect Updated Day-Level Explanation After Perturbation", expanded=False):
                st.write(f"**Original Explanation:** {live_cf['original_narrative']}")
                st.write(f"**Updated Explanation:** {live_cf['updated_narrative']}")

        with st.expander("Input Features & Forecast-Time Weather Legitimacy Audit", expanded=False):
            st.dataframe(build_feature_leakage_audit_table(), width="stretch", hide_index=True)

        with st.expander("Technical Evidence · Feature Attribution, Counterfactual Checks & Model Details", expanded=False):
            render_technical_explanations_section(
                day_df=scenario_day_df,
                explanation=explanation,
                validation_report=validation_report,
                model_key=active_model.model_key,
                model_name=active_model.display_name,
            )

        with st.expander("Technical Evidence · Hourly Capacity Stress Simulation", expanded=False):
            sim_cap = int(buffer_info["suggested_planning_capacity"])
            sim_res = simulate_fleet_preparation(
                scenario_day_df,
                assumed_capacity=max(50, sim_cap),
                scenario_name=f"+{buffer_pct}% Planning Buffer ({sim_cap:,} hourly capacity)",
            )
            sc1, sc2, sc3 = st.columns(3, gap="medium")
            sc1.metric("Simulated Hourly Capacity", f"{sim_res['assumed_capacity']:,}")
            sc2.metric("Peak Hours High Pressure (>=95%)", f"{sim_res['hours_high_pressure']} / 24")
            sc3.metric("Hours Exceeding Capacity", f"{sim_res['hours_over_capacity']} / 24")
            st.caption(sim_res.get("dataset_limitation_notice", ""))

    # ── 6. EXPORT ──
    with tab_exp:
        top_facs = explanation.get("top_day_factors", [])
        top_driver_str = (
            f"{top_facs[0].get('label', 'Schedule')} ({float(top_facs[0].get('contribution', 0.0)):+,.0f} rentals)"
            if top_facs
            else ""
        )
        export_input_df = scenario_day_df.merge(
            scenario_interval_df[["hr", "lower_bound", "upper_bound"]].rename(
                columns={"lower_bound": "pi_lower", "upper_bound": "pi_upper"}
            ),
            on="hr",
            how="left",
        )
        csv_bytes, csv_filename, export_df = build_selected_day_export_csv(
            day_forecast_df=export_input_df,
            selected_date=selected_date,
            model_key=active_model.model_key,
            model_name=active_model.display_name,
            holiday_ctx=holiday_ctx,
            buffer_info=buffer_info,
            scenario_label=scenario_label,
            weather_override=wx_override,
            reliability_label=rel_label,
            uncertainty_reasons=unc.get("reasons", []),
            top_driver_summary=top_driver_str,
        )

        exp_left, exp_right = st.columns([1.45, 1.0], gap="medium")
        with exp_left:
            with st.container(border=True):
                st.markdown('<div class="cs-card-title">Download Selected Day CSV (24-Hour Schedule)</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div style="font-size:15px; color:#CBD5E1; line-height:1.58; margin-bottom:0.85rem;">
                        Exports strictly <strong>24 chronological hours</strong> (<code>{format_hour_dual(0)}</code> to <code>{format_hour_dual(23)}</code>)
                        for <strong>{selected_date}</strong> using <strong>{op_model_label}</strong>, scenario <em>{scenario_label}</em>,
                        and +{buffer_pct}% operational reserve. Complete warning notes sit in dedicated quoted UTF-8 BOM columns
                        with missing actual observations left blank.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="Download Selected Day CSV",
                    data=csv_bytes,
                    file_name=csv_filename,
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                    key="download_selected_day_csv_btn",
                )
                st.caption(f"Filename: `{csv_filename}` (24 hourly rows × {len(export_df.columns)} columns)")
        with exp_right:
            with st.container(border=True):
                st.markdown('<div class="cs-card-title">Operations Briefing PDF</div>', unsafe_allow_html=True)
                briefing = build_daily_operations_briefing(
                    day_df=scenario_day_df,
                    explanation=explanation,
                    recommendations=rec_bundle,
                    selected_model_label=active_model.display_name,
                    sim_result=sim_res,
                    retrospective_weather=retro_wx,
                )
                st.write(briefing.get("executive_summary", ""))
                pdf_bytes = generate_briefing_pdf_bytes(briefing)
                st.download_button(
                    label="Download Operations Briefing (PDF)",
                    data=pdf_bytes,
                    file_name=f"CycleSense_Briefing_{selected_date}_{active_model.model_key}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="download_briefing_pdf_btn",
                )

        with st.expander(f"Preview Exported 24-Hour CSV Table ({csv_filename})", expanded=True):
            st.dataframe(export_df, width="stretch", hide_index=True)
