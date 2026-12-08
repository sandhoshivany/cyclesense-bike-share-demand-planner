"""Peak demand explanations (top 3 busy hours table & cards) & low-demand staging windows."""

from html import escape
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.utils.formatting import format_hour_dual


def render_peak_and_low_windows(
    day_df: pd.DataFrame,
    explanation: Dict[str, Any] = None,
) -> None:
    """Display top 3 peak demand hours table + explanations and top 3 quiet/low-demand hours."""
    df = day_df.sort_values("hr").copy()
    peaks = df.nlargest(3, "predicted_demand")
    lows = df.nsmallest(3, "predicted_demand")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        rows_html = ""
        for rank, (_, r) in enumerate(peaks.iterrows(), start=1):
            hr = int(r["hr"])
            val = float(r["predicted_demand"])
            rows_html += (
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; '
                f'padding:0.55rem 0; border-bottom:1px solid rgba(148,163,184,0.14);">'
                f'<span style="color:#E2E8F0; font-weight:600; font-size:14.8px;">#{rank} Peak &bull; {format_hour_dual(hr)}</span>'
                f'<span class="cs-badge cs-badge-lime">{val:,.0f} bikes/hr</span>'
                f'</div>'
            )
        st.markdown(
            f"""
            <div class="cs-card" style="min-height: 215px;">
                <div class="cs-section-kicker">High Utilization Windows</div>
                <div class="cs-card-title">Top 3 Peak Demand Hours</div>
                {rows_html}
                <div style="font-size:13.8px; color:#CBD5E1; margin-top:0.6rem;">
                    Prioritize dock rebalancing 60 minutes prior to these windows.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        rows_html = ""
        for rank, (_, r) in enumerate(lows.iterrows(), start=1):
            hr = int(r["hr"])
            val = float(r["predicted_demand"])
            rows_html += (
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; '
                f'padding:0.55rem 0; border-bottom:1px solid rgba(148,163,184,0.14);">'
                f'<span style="color:#E2E8F0; font-weight:600; font-size:14.8px;">#{rank} Quiet &bull; {format_hour_dual(hr)}</span>'
                f'<span class="cs-badge cs-badge-teal">{val:,.0f} bikes/hr</span>'
                f'</div>'
            )
        st.markdown(
            f"""
            <div class="cs-card" style="min-height: 215px;">
                <div class="cs-section-kicker">Maintenance &amp; Staging Windows</div>
                <div class="cs-card-title">Low-Demand Periods</div>
                {rows_html}
                <div style="font-size:13.8px; color:#CBD5E1; margin-top:0.6rem;">
                    Optimal overnight or mid-day window for charging, van sweeps, and repairs.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Top 3 Peak Hours full-width readable table + model-faithful explanation cards (zero ellipsis truncation)
    peak_exps: List[Dict[str, Any]] = (explanation or {}).get("peak_hours", [])[:3]
    if peak_exps:
        tr_html = ""
        for p in peak_exps:
            hr_dual = format_hour_dual(int(p["hr"]))
            pred_val = f"{float(p['predicted_rentals']):,.0f} rentals/hr"
            comp_val = f"{float(p['comparable_hour_avg']):,.0f}/hr ({float(p['difference_vs_comparable']):+.0f})"
            interp = escape(str(p.get("plain_explanation", "")))
            tr_html += (
                f"<tr>"
                f"<td style='font-weight:700; color:#BEF264; white-space:nowrap;'>#{int(p['rank'])}</td>"
                f"<td style='font-weight:600; color:#F8FAFC; white-space:nowrap;'>{hr_dual}</td>"
                f"<td style='font-weight:600; color:#5EEAD4; white-space:nowrap;'>{pred_val}</td>"
                f"<td style='color:#CBD5E1; white-space:nowrap;'>{comp_val}</td>"
                f"<td style='color:#E2E8F0; line-height:1.5;'>{interp}</td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-section-kicker">Structured Rush-Hour Breakdown</div>
                <div class="cs-card-title">Top 3 Peak Hours &mdash; Planning Interpretation</div>
                <div class="cs-table-wrap">
                    <table class="cs-clean-table">
                        <thead>
                            <tr>
                                <th>Rank</th>
                                <th>Hour (12h / 24h)</th>
                                <th>Predicted Rentals</th>
                                <th>Historical Avg</th>
                                <th>Planning Interpretation</th>
                            </tr>
                        </thead>
                        <tbody>
                            {tr_html}
                        </tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pcols = st.columns(3, gap="medium")
        for col, peak in zip(pcols, peak_exps):
            hr = int(peak["hr"])
            hr_dual = format_hour_dual(hr)
            prep_dual = format_hour_dual(max(0, hr - 1))
            top_fac = peak.get("top_factors", [])[:1]
            main_reason = top_fac[0].get("label", "Historical demand schedule") if top_fac else "Historical demand schedule"
            quant_impact = (
                f"{float(top_fac[0].get('contribution', 0.0)):+.0f} rentals/hr vs. baseline"
                if top_fac
                else f"{peak['difference_vs_comparable']:+.0f} rentals/hr vs. avg"
            )
            diff_val = float(peak["difference_vs_comparable"])
            if 6 <= hr <= 10:
                op_action = (
                    f"Pre-position morning commuter supply by {prep_dual}; boost station replenishment ahead of the rush."
                )
            elif 16 <= hr <= 20:
                op_action = (
                    f"Prioritize afternoon-to-evening rebalancing crew deployment starting by {prep_dual}."
                )
            elif diff_val >= 25:
                op_action = (
                    f"Expand midday/leisure field crew monitoring by {prep_dual} (+{diff_val:.0f}/hr above historical average)."
                )
            else:
                op_action = f"Maintain standard standby dock checks 60 minutes prior ({prep_dual})."

            with col:
                fac_html = ""
                for fac in peak.get("top_factors", [])[:3]:
                    c_val = float(fac.get("contribution", 0.0))
                    b_cls = "cs-badge-lime" if c_val >= 0 else "cs-badge-teal"
                    fac_html += (
                        f'<div style="display:flex; justify-content:space-between; align-items:center; '
                        f'gap:0.45rem; padding:0.24rem 0; font-size:13.5px;">'
                        f'<span style="color:#E2E8F0;">{escape(str(fac.get("label", "")))}</span>'
                        f'<span class="cs-badge {b_cls}">{c_val:+.0f}</span></div>'
                    )
                st.markdown(
                    f"""
                    <div class="cs-card" style="min-height:335px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; flex-wrap:wrap; margin-bottom:0.45rem;">
                            <span class="cs-badge cs-badge-lime">Peak #{peak['rank']} &bull; {hr_dual}</span>
                            <strong style="font-size:18px; color:#F8FAFC;">{peak['predicted_rentals']:,.0f}/hr</strong>
                        </div>
                        <div style="font-size:13.8px; color:#CBD5E1; line-height:1.55; margin-bottom:0.48rem;">
                            <div><strong style="color:#F8FAFC;">Time:</strong> {hr_dual}</div>
                            <div><strong style="color:#F8FAFC;">Expected rentals:</strong> {peak['predicted_rentals']:,.0f} rentals/hr</div>
                            <div><strong style="color:#F8FAFC;">Typical demand comparison:</strong> {peak['comparable_hour_avg']:.0f}/hr ({peak['difference_vs_comparable']:+.0f})</div>
                            <div><strong style="color:#F8FAFC;">Main reason:</strong> {escape(str(main_reason))}</div>
                            <div><strong style="color:#F8FAFC;">Quantified impact:</strong> <span style="color:#5EEAD4;">{quant_impact}</span></div>
                            <div style="margin-top:0.25rem; padding-top:0.28rem; border-top:1px solid rgba(148,163,184,0.14);">
                                <strong style="color:#BEF264;">Operator action:</strong> {escape(op_action)}
                            </div>
                        </div>
                        {fac_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
