"""Deep Navy + Fresh Teal + Soft Ivory + Lime Plotly chart builders for CycleSense AI."""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.evaluation.metrics import compute_day_alignment_summary
from src.utils.formatting import format_hour_dual

PLOT_BG = "rgba(11, 17, 32, 0.0)"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEAL = "#14B8A6"
EMERALD = "#10B981"
LIME = "#A3E635"
IVORY = "#F8FAFC"
SLATE = "#94A3B8"
AMBER = "#F59E0B"


def _apply_base_layout(fig: go.Figure, height: int = 415) -> go.Figure:
    """Apply unified Deep Navy & Soft Ivory Plotly styling with 13-15px chart labels and zero legend clipping."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PLOT_BG,
        plot_bgcolor="rgba(15, 23, 42, 0.58)",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", color="#E2E8F0", size=14),
        hovermode="x unified",
        height=height,
        margin=dict(l=32, r=20, t=76, b=72),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=14, color="#F8FAFC"),
            itemsizing="constant",
        ),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zeroline=False,
            linecolor="rgba(148,163,184,0.28)",
            automargin=True,
            tickangle=-18,
            title_font=dict(size=15, color="#F8FAFC"),
            tickfont=dict(size=13.5, color="#CBD5E1"),
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zeroline=False,
            linecolor="rgba(148,163,184,0.28)",
            automargin=True,
            title_font=dict(size=15, color="#F8FAFC"),
            tickfont=dict(size=13.5, color="#CBD5E1"),
        ),
    )
    return fig


def build_overview_trend_chart(day_df: pd.DataFrame) -> go.Figure:
    """Build clean 24-hour Actual vs. Predicted chart with dual 12h (24h) labels."""
    df = day_df.sort_values("hr").copy()
    hr_labels = [format_hour_dual(h) for h in df["hr"]]
    preds = df["predicted_demand"].to_numpy(dtype=float)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hr_labels,
            y=preds,
            mode="lines+markers",
            name="Predicted Demand",
            line=dict(color=TEAL, width=3.4),
            marker=dict(size=6.5, color=TEAL),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.14)",
            hovertemplate="%{x}<br>Predicted: %{y:,.0f} bikes/hr<extra></extra>",
        )
    )

    top_idx = np.argsort(preds)[-3:]
    fig.add_trace(
        go.Scatter(
            x=[hr_labels[i] for i in top_idx],
            y=[preds[i] for i in top_idx],
            mode="markers",
            name="Peak Hours",
            marker=dict(size=11, color=LIME, line=dict(color="#0B1120", width=2)),
            hovertemplate="Peak %{x}<br>Forecast: %{y:,.0f} bikes/hr<extra></extra>",
        )
    )

    if "actual_demand" in df.columns and df["actual_demand"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=hr_labels,
                y=df["actual_demand"],
                mode="lines+markers",
                name="Actual Observed Rentals",
                line=dict(color=IVORY, width=2.8, dash="dot"),
                marker=dict(size=6, color=IVORY, symbol="diamond"),
                connectgaps=False,
                hovertemplate="%{x}<br>Actual Observed: %{y:,.0f} bikes/hr<extra></extra>",
            )
        )

    _apply_base_layout(fig, height=380)
    fig.update_layout(xaxis_title="Hour of Day — 12h (24h)", yaxis_title="Rentals / Hour")
    fig.update_xaxes(dtick=4)
    return fig


def build_planner_comparison_chart(
    baseline_df: pd.DataFrame,
    scenario_df: Optional[pd.DataFrame] = None,
    interval_df: Optional[pd.DataFrame] = None,
    scenario_label: str = "Weather-Adjusted Forecast",
) -> go.Figure:
    """Plot Actual Observed Rentals vs Predicted Demand (+ Scenario & Empirical Validation Band)."""
    base = baseline_df.sort_values("hr").copy()
    hr_labels = [format_hour_dual(h) for h in base["hr"]]
    fig = go.Figure()

    if interval_df is not None and not interval_df.empty:
        iv = interval_df.sort_values("hr")
        fig.add_trace(
            go.Scatter(
                x=hr_labels,
                y=iv["upper_bound"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=hr_labels,
                y=iv["lower_bound"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(20, 184, 166, 0.13)",
                line=dict(width=0),
                name="Validation Error Range",
                hovertemplate="Empirical Range Lower: %{y:,.0f}<extra></extra>",
            )
        )

    has_delta = False
    if scenario_df is not None and not scenario_df.empty:
        scen = scenario_df.sort_values("hr").copy()
        if not np.allclose(scen["predicted_demand"].to_numpy(float), base["predicted_demand"].to_numpy(float), atol=0.1):
            has_delta = True

    fig.add_trace(
        go.Scatter(
            x=hr_labels,
            y=base["predicted_demand"],
            mode="lines+markers",
            name="Baseline Predicted Demand" if has_delta else "Predicted Demand",
            line=dict(color=SLATE if has_delta else TEAL, width=2.5 if has_delta else 3.4, dash="dash" if has_delta else "solid"),
            marker=dict(size=5.5, color=SLATE if has_delta else TEAL),
            hovertemplate="%{x}<br>Predicted: %{y:,.0f} bikes/hr<extra></extra>",
        )
    )

    if scenario_df is not None and not scenario_df.empty and has_delta:
        scen = scenario_df.sort_values("hr").copy()
        fig.add_trace(
            go.Scatter(
                x=hr_labels,
                y=scen["predicted_demand"],
                mode="lines+markers",
                name=scenario_label,
                line=dict(color=TEAL, width=3.5),
                marker=dict(size=7, color=TEAL),
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.12)",
                hovertemplate="%{x}<br>Scenario Forecast: %{y:,.0f} bikes/hr<extra></extra>",
            )
        )

    if "actual_demand" in base.columns and base["actual_demand"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=hr_labels,
                y=base["actual_demand"],
                mode="lines+markers",
                name="Actual Observed Rentals",
                line=dict(color=LIME, width=2.8, dash="dot"),
                marker=dict(size=7, color=LIME, symbol="diamond"),
                connectgaps=False,
                hovertemplate="%{x}<br>Actual Observed: %{y:,.0f} bikes/hr<extra></extra>",
            )
        )

    _apply_base_layout(fig, height=460)
    fig.update_layout(
        xaxis_title="Hour of Day — 12h (24h) | Prior-Evening Forecast Cutoff",
        yaxis_title="Hourly Bike Rentals",
    )
    fig.update_xaxes(dtick=4)
    return fig


def render_forecast_chart_block(
    baseline_df: pd.DataFrame,
    scenario_df: Optional[pd.DataFrame],
    interval_df: Optional[pd.DataFrame],
    scenario_label: str,
    selected_date: str = "",
) -> None:
    """Render Actual vs Predicted hourly chart alongside clear availability & verification summary."""
    align = compute_day_alignment_summary(baseline_df)
    target_df = scenario_df if (scenario_df is not None and not scenario_df.empty) else baseline_df
    date_tag = f" ({selected_date})" if selected_date else ""

    b_col1, b_col2 = st.columns([2.6, 1.4])
    with b_col1:
        st.markdown(
            f'<div class="cs-card-title" style="border-bottom:none; padding-bottom:0; margin-bottom:0.2rem;">'
            f'Actual vs. Predicted Hourly Rentals{date_tag}</div>',
            unsafe_allow_html=True,
        )
    with b_col2:
        if align["has_actuals"]:
            st.markdown(
                f'<div style="text-align:right;"><span class="cs-badge cs-badge-lime">'
                f'Observed ({align["observed_hours"]}/24 hrs) &bull; Peak: {align["alignment_status"]}</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align:right;"><span class="cs-badge cs-badge-inconclusive">'
                'Actual data not available yet</span></div>',
                unsafe_allow_html=True,
            )

    fig = build_planner_comparison_chart(
        baseline_df=baseline_df,
        scenario_df=scenario_df,
        interval_df=interval_df,
        scenario_label=scenario_label,
    )
    st.plotly_chart(fig, width="stretch")

    base_total = float(baseline_df["predicted_demand"].sum())
    scen_total = float(target_df["predicted_demand"].sum())
    if align["has_actuals"]:
        act_total = float(align["actual_total"])
        diff_val = scen_total - act_total
        missing_note = (
            f" ({24 - align['observed_hours']} missing raw observation left blank, not fabricated)"
            if align["observed_hours"] < 24
            else ""
        )
        st.markdown(
            f"""
            <div class="cs-notice" style="margin:0.35rem 0 0 0;">
                <strong>Actual vs. Predicted Comparison ({align['observed_hours']}/24 observed hours{missing_note}):</strong>
                Actual Observed Total = <strong>{act_total:,.0f}</strong> rentals &bull;
                Baseline Forecast = <strong>{base_total:,.0f}</strong> &bull;
                Active Displayed Forecast = <strong>{scen_total:,.0f}</strong> ({diff_val:+,.0f} vs. actual) &bull;
                Baseline Hourly MAE = <strong>{align['mae']:.1f} bikes/hr</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "Actual data not available yet for this selected date. Observed hourly counts are missing or pending "
            "and are strictly never fabricated or estimated."
        )
