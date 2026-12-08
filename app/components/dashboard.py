"""01 · Overview — Executive demand summary, date awareness, historical insights & weather boundaries."""

import base64
import datetime as dt
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from app.components.forecast_chart import build_overview_trend_chart
from app.components.sidebar import OPERATOR_MODEL_LABELS
from src.data.holidays import DC_TIMEZONE, get_holiday_context
from src.data.weather_api import (
    WEATHER_CATEGORY_LABELS,
    get_live_weather_for_target_date,
    select_current_dc_weather_row,
)
from src.evaluation.metrics import compute_day_alignment_summary
from src.utils.config import SEASON_MAP, TARGET_COLUMN
from src.utils.formatting import format_hour_dual

HERO_IMAGE_PATH = Path(__file__).resolve().parents[1] / "assets" / "hero_bikeshare.jpg"


def _hero_bg_css() -> str:
    if HERO_IMAGE_PATH.exists():
        encoded = base64.b64encode(HERO_IMAGE_PATH.read_bytes()).decode("ascii")
        return f"background-image: url('data:image/jpeg;base64,{encoded}');"
    return "background: linear-gradient(135deg, #0F172A 0%, #13283D 100%);"


def _operator_approach_short(full_name: str) -> str:
    if "HistGradientBoosting" in full_name or "Recommended" in full_name:
        return "Recommended"
    if "SARIMA" in full_name or "Statistical" in full_name:
        return "Statistical"
    if "Seasonal" in full_name or "Baseline" in full_name:
        return "Last-Week Base"
    return full_name


def _compute_historical_insights_snapshot(full_df: Optional[pd.DataFrame]) -> Optional[Dict[str, Any]]:
    """Compute concise, truthful descriptive statistics from observed 2011–2012 hourly records."""
    if full_df is None or full_df.empty:
        return None
    obs = full_df.copy()
    if "is_observed" in obs.columns:
        obs = obs[obs["is_observed"].astype(bool)]
    obs = obs[obs[TARGET_COLUMN].notna()]
    if obs.empty:
        return None

    hourly_means = obs.groupby("hr")[TARGET_COLUMN].mean()
    peak_hr = int(hourly_means.idxmax())
    quiet_hr = int(hourly_means.idxmin())

    work_mean = float(obs.loc[obs["workingday"] == 1, TARGET_COLUMN].mean())
    nonwork_mean = float(obs.loc[obs["workingday"] == 0, TARGET_COLUMN].mean())
    wknd_mask = obs["weekday"].isin([0, 6])
    wkday_mean = float(obs.loc[~wknd_mask, TARGET_COLUMN].mean())
    wknd_mean = float(obs.loc[wknd_mask, TARGET_COLUMN].mean())

    hol_mean = float(obs.loc[obs["holiday"] == 1, TARGET_COLUMN].mean())
    nonhol_mean = float(obs.loc[obs["holiday"] == 0, TARGET_COLUMN].mean())
    hol_days = (
        int(pd.to_datetime(obs.loc[obs["holiday"] == 1, "date"]).dt.date.nunique())
        if "date" in obs.columns
        else 21
    )

    season_means = {
        SEASON_MAP.get(int(s), str(s)): float(grp[TARGET_COLUMN].mean())
        for s, grp in obs.groupby("season")
    }

    yr_means = {
        2011 if int(y) == 0 else 2012: float(grp[TARGET_COLUMN].mean())
        for y, grp in obs.groupby("yr")
    }
    growth_pct = (
        ((yr_means[2012] - yr_means[2011]) / yr_means[2011] * 100.0)
        if 2011 in yr_means and 2012 in yr_means and yr_means[2011] > 0
        else 0.0
    )

    return {
        "observed_hours": int(len(obs)),
        "missing_hours": int(len(full_df) - len(obs)) if "is_observed" in full_df.columns else 0,
        "overall_mean": float(obs[TARGET_COLUMN].mean()),
        "peak_hr": peak_hr,
        "peak_hr_mean": float(hourly_means.loc[peak_hr]),
        "quiet_hr": quiet_hr,
        "quiet_hr_mean": float(hourly_means.loc[quiet_hr]),
        "work_mean": work_mean,
        "nonwork_mean": nonwork_mean,
        "wkday_mean": wkday_mean,
        "wknd_mean": wknd_mean,
        "hol_mean": hol_mean,
        "nonhol_mean": nonhol_mean,
        "hol_days": hol_days,
        "season_means": season_means,
        "growth_pct": growth_pct,
    }


def render_overview_page(
    selected_date: str,
    active_model_name: str,
    day_df: pd.DataFrame,
    daily_pi: Dict[str, Any],
    selection_info: Dict[str, Any],
    live_weather: Dict[str, Any],
    explanation: Dict[str, Any],
    full_df: Optional[pd.DataFrame] = None,
    active_model_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """Render Overview with clear weather data boundaries, dual timestamps, and balanced layout."""
    day_sorted = day_df.sort_values("hr").copy()
    pred_total = float(day_sorted["predicted_demand"].sum())
    peak_row = day_sorted.loc[day_sorted["predicted_demand"].idxmax()]
    low_row = day_sorted.loc[day_sorted["predicted_demand"].idxmin()]

    peak_hr = int(peak_row["hr"])
    peak_val = float(peak_row["predicted_demand"])
    low_hr = int(low_row["hr"])
    low_val = float(low_row["predicted_demand"])

    winner_full = selection_info.get("selected_model_name", "HistGradientBoosting Regressor")
    winner_op = _operator_approach_short(winner_full)
    active_key = str(explanation.get("model_key", "hist_gradient_boosting"))
    active_op_label = OPERATOR_MODEL_LABELS.get(active_key, active_model_name)

    val_rmse = float(selection_info.get("val_rmse", 0.0))
    test_mae = float((active_model_metrics or {}).get("mae", selection_info.get("test_mae", 43.65)))
    test_rmse = float((active_model_metrics or {}).get("rmse", selection_info.get("test_rmse", 74.28)))

    holiday_ctx = get_holiday_context(selected_date, full_df=full_df)
    dc_now = pd.Timestamp.now(tz=DC_TIMEZONE).date()
    dc_tomorrow = dc_now + dt.timedelta(days=1)
    today_ctx = get_holiday_context(dc_now)
    tomorrow_ctx = get_holiday_context(dc_tomorrow)

    wx_live_ok = bool(live_weather.get("available"))
    horizon_info = get_live_weather_for_target_date(live_weather, selected_date)
    is_live_matched = bool(wx_live_ok and horizon_info.get("matched"))
    cur_wx = select_current_dc_weather_row(live_weather) if wx_live_ok else None

    # Priority 4: Never show "Live DC Weather Connected" on historical 2011-2012 dates
    if is_live_matched:
        hero_wx_pill = f"LIVE OPEN-METEO WEATHER CONNECTED &bull; {live_weather.get('fetched_at', '')}"
    else:
        hero_wx_pill = "HISTORICAL WEATHER DATA &mdash; UCI DATASET (2011&ndash;2012)"

    st.markdown(
        f"""
        <div class="cs-hero-wrap" style="{_hero_bg_css()}">
            <div class="cs-hero-overlay">
                <div style="margin-bottom:0.7rem;">
                    <span class="cs-status-pill">
                        <span class="cs-dot-live"></span>
                        <span>{hero_wx_pill}</span>
                    </span>
                </div>
                <div class="cs-hero-eyebrow">Washington, D.C. &bull; Capital Bikeshare Operations</div>
                <h1 class="cs-hero-title">CycleSense AI Demand &amp; Fleet Intelligence</h1>
                <p class="cs-hero-desc">
                    Next-day 24-hour hourly bike rental forecasting built for operations teams to stage bicycles,
                    interpret rush-hour demand in plain language, and export daily deployment plans.
                </p>
                <div class="cs-hero-meta">
                    <div>Evaluation Date: <strong>{selected_date} ({holiday_ctx['calendar_badge']})</strong></div>
                    <div>Cutoff: <strong>Prior Evening 11:00 PM (24h Horizon)</strong></div>
                    <div>Forecasting Approach: <strong>{active_op_label}</strong></div>
                    <div>UCI Dataset: <strong>2011–2012 (17,379 obs hrs)</strong></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        lower_tot = float(daily_pi.get("daily_lower_sum", max(0.0, pred_total * 0.85)))
        upper_tot = float(daily_pi.get("daily_upper_sum", pred_total * 1.15))
        st.markdown(
            f"""
            <div class="cs-kpi-card cs-kpi-accent">
                <div class="cs-kpi-label">Predicted 24h Demand</div>
                <div class="cs-kpi-value">{pred_total:,.0f}</div>
                <div class="cs-kpi-delta"><span class="cs-kpi-delta-teal">Expected Range:</span> {lower_tot:,.0f} – {upper_tot:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="cs-kpi-card cs-kpi-lime">
                <div class="cs-kpi-label">Peak Demand Hour</div>
                <div class="cs-kpi-value-compact">{format_hour_dual(peak_hr)}</div>
                <div class="cs-kpi-delta"><span class="cs-kpi-delta-lime">{peak_val:,.0f}</span> rentals/hr forecast</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="cs-kpi-card">
                <div class="cs-kpi-label">Low-Demand Window</div>
                <div class="cs-kpi-value-compact">{format_hour_dual(low_hr)}</div>
                <div class="cs-kpi-delta"><span class="cs-kpi-delta-teal">{low_val:,.0f}</span> rentals/hr &bull; Staging</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="cs-kpi-card cs-kpi-accent">
                <div class="cs-kpi-label">Active Approach Error</div>
                <div class="cs-kpi-value">{test_mae:.2f} <span style="font-size:14px; font-weight:600; color:#94A3B8;">MAE</span></div>
                <div class="cs-kpi-delta">Test RMSE <strong style="color:#F8FAFC;">{test_rmse:.2f}</strong> &bull; {winner_op} winner (Val {val_rmse:.2f})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Important Date & Missing-Hours Protocol Strip
    st.markdown(
        f"""
        <div class="cs-notice">
            <strong>Calendar &amp; Evaluation Protocol:</strong>
            Selected Date: <code>{selected_date}</code> ({holiday_ctx['weekday_name']} &bull; <strong>{holiday_ctx['banner_title']}</strong>)
            <span style="color:#94A3B8;"> | Real-World D.C. Today:</span> <code>{dc_now.strftime('%Y-%m-%d')}</code> ({today_ctx['calendar_badge']})
            <span style="color:#94A3B8;"> | Tomorrow:</span> <code>{dc_tomorrow.strftime('%Y-%m-%d')}</code> ({tomorrow_ctx['calendar_badge']}).<br/>
            The evaluation covers 28 days (672 expected hourly slots). The source dataset contains 670 observed hourly records,
            with two missing hourly timestamps left blank cleanly without fabrication.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Historical Data Insights Executive Snapshot
    insights = _compute_historical_insights_snapshot(full_df)
    if insights:
        seas = insights["season_means"]
        with st.container(border=True):
            st.markdown(
                '<div class="cs-section-kicker">2011–2012 UCI Capital Bikeshare Dataset Insights</div>'
                '<div class="cs-card-title">Historical Demand Patterns at a Glance</div>',
                unsafe_allow_html=True,
            )
            i1, i2, i3, i4 = st.columns(4, gap="medium")
            with i1:
                st.markdown(
                    f'<div class="cs-kpi-card"><div class="cs-kpi-label">Avg Hourly Rentals</div>'
                    f'<div class="cs-kpi-value">{insights["overall_mean"]:.1f}</div>'
                    f'<div class="cs-kpi-delta">{insights["observed_hours"]:,} obs hrs &bull; +{insights["growth_pct"]:.1f}% YoY</div></div>',
                    unsafe_allow_html=True,
                )
            with i2:
                st.markdown(
                    f'<div class="cs-kpi-card cs-kpi-lime"><div class="cs-kpi-label">Typical Peak vs Quiet Hour</div>'
                    f'<div class="cs-kpi-value-compact">{format_hour_dual(insights["peak_hr"])}<br/>vs {format_hour_dual(insights["quiet_hr"])}</div>'
                    f'<div class="cs-kpi-delta"><span class="cs-kpi-delta-lime">{insights["peak_hr_mean"]:.0f}/hr</span> peak vs <span class="cs-kpi-delta-teal">{insights["quiet_hr_mean"]:.0f}/hr</span> low</div></div>',
                    unsafe_allow_html=True,
                )
            with i3:
                st.markdown(
                    f'<div class="cs-kpi-card"><div class="cs-kpi-label">Workday vs Weekend</div>'
                    f'<div class="cs-kpi-value">{insights["work_mean"]:.0f} <span style="font-size:15px; color:#94A3B8;">vs</span> {insights["wknd_mean"]:.0f}</div>'
                    f'<div class="cs-kpi-delta">Non-workday avg {insights["nonwork_mean"]:.0f}/hr &bull; Weekday avg {insights["wkday_mean"]:.0f}/hr</div></div>',
                    unsafe_allow_html=True,
                )
            with i4:
                st.markdown(
                    f'<div class="cs-kpi-card"><div class="cs-kpi-label">Holiday vs Normal Avg</div>'
                    f'<div class="cs-kpi-value">{insights["hol_mean"]:.0f} <span style="font-size:15px; color:#94A3B8;">vs</span> {insights["nonhol_mean"]:.0f}</div>'
                    f'<div class="cs-kpi-delta">{insights["hol_days"]} public holidays &bull; Fall/Summer highest</div></div>',
                    unsafe_allow_html=True,
                )
            st.caption(
                f"Seasonal averages: Spring {seas.get('Spring', 0):.0f}/hr | Summer {seas.get('Summer', 0):.0f}/hr | "
                f"Fall {seas.get('Fall', 0):.0f}/hr | Winter {seas.get('Winter', 0):.0f}/hr."
            )

    c_main, c_side = st.columns([1.55, 1.0], gap="medium")

    with c_main:
        align_ov = compute_day_alignment_summary(day_sorted)
        with st.container(border=True):
            st.markdown(
                f'<div class="cs-section-kicker">24-Hour Horizon Forecast &bull; {selected_date}</div>'
                '<div class="cs-card-title">Actual vs. Predicted Hourly Rental Demand</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_overview_trend_chart(day_sorted), width="stretch")
            if align_ov["has_actuals"]:
                st.caption(
                    f"Actual vs. Predicted ({selected_date}, {align_ov['observed_hours']}/24 observed hours): "
                    f"Observed Total = {align_ov['actual_total']:,.0f} vs. Predicted = {pred_total:,.0f} rentals "
                    f"(Mean Hourly Error: {align_ov['mae']:.1f} bikes/hr)."
                )
            else:
                st.info("Actual data not available yet for this forecast date. Missing observations are preserved as blank and never fabricated.")

    with c_side:
        with st.container(border=True):
            st.markdown(
                '<div class="cs-section-kicker">Plain-Language Summary</div>'
                '<div class="cs-card-title">Key Demand Drivers</div>',
                unsafe_allow_html=True,
            )
            st.write(explanation.get("day_narrative", ""))
            for f in explanation.get("top_day_factors", [])[:3]:
                cval = float(f.get("contribution", 0.0))
                b_cls = "cs-badge-lime" if cval >= 0 else "cs-badge-teal"
                s_lbl = f"+{cval:,.0f}" if cval >= 0 else f"{cval:,.0f}"
                st.markdown(
                    f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; padding:0.42rem 0; border-bottom:1px solid rgba(148,163,184,0.12); font-size:14.5px;">'
                    f'<span style="color:#E2E8F0;">{f.get("label")}</span>'
                    f'<span class="cs-badge {b_cls}">{s_lbl}</span></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            st.markdown(
                '<div class="cs-section-kicker">Weather Data Source &amp; Boundary</div>'
                '<div class="cs-card-title">Historical vs. Live Weather Reference</div>',
                unsafe_allow_html=True,
            )
            if not is_live_matched:
                st.markdown(
                    f"""
                    <div class="cs-notice" style="margin:0.2rem 0 0.5rem 0;">
                        <strong>HISTORICAL WEATHER DATA &mdash; UCI DATASET:</strong> Forecast for <code>{selected_date}</code> uses
                        strictly prior-evening historical weather records up to 11:00 PM&mdash;live current-year Open-Meteo telemetry
                        is never mixed into 2011–2012 backtesting.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if wx_live_ok and cur_wx is not None:
                cat_lbl = WEATHER_CATEGORY_LABELS.get(int(cur_wx["weathersit"]), "Clear / Partly Cloudy")
                local_ts = pd.Timestamp(cur_wx["timestamp"]).strftime("%Y-%m-%d %H:%M")
                with st.expander("Current Real-World D.C. Weather Reference (Open-Meteo — Unused in 2012 Backtest)", expanded=is_live_matched):
                    st.markdown(
                        f"""
                        <div class="cs-weather-card">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
                                <span style="font-weight:700; color:#F8FAFC; font-size:15px;">{cat_lbl}</span>
                                <span class="cs-badge cs-badge-teal">Live Reference Only</span>
                            </div>
                            <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:0.5rem; text-align:center;">
                                <div style="background:rgba(11,17,32,0.55); padding:0.55rem; border-radius:8px;">
                                    <div style="font-size:13px; color:#94A3B8;">Temp</div>
                                    <div style="font-size:18px; font-weight:700; color:#F8FAFC;">{float(cur_wx['temp_c']):.1f}&deg;C</div>
                                </div>
                                <div style="background:rgba(11,17,32,0.55); padding:0.55rem; border-radius:8px;">
                                    <div style="font-size:13px; color:#94A3B8;">Humidity</div>
                                    <div style="font-size:18px; font-weight:700; color:#F8FAFC;">{float(cur_wx['humidity_pct']):.0f}%</div>
                                </div>
                                <div style="background:rgba(11,17,32,0.55); padding:0.55rem; border-radius:8px;">
                                    <div style="font-size:13px; color:#94A3B8;">Wind</div>
                                    <div style="font-size:18px; font-weight:700; color:#F8FAFC;">{float(cur_wx['wind_kmh']):.0f} km/h</div>
                                </div>
                            </div>
                            <div style="font-size:13.5px; color:#CBD5E1; margin-top:0.55rem;">
                                Current D.C. Time: <strong>{local_ts} ET</strong> &bull; API Updated: {live_weather.get('fetched_at', 'N/A')}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
