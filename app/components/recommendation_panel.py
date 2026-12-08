"""Operator insights summary, bicycle allocation guidance & expandable technical attribution details."""

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from src.planning.recommendations import generate_operational_recommendations
from src.utils.formatting import format_hour_dual


def render_operator_summary_and_recommendations(
    day_df: pd.DataFrame,
    explanation: Dict[str, Any],
    scenario_summary: str,
    weather_override: Optional[pd.DataFrame] = None,
    buffer_info: Optional[Dict[str, Any]] = None,
    holiday_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Render compact, balanced operator summary & bicycle allocation guidance without whitespace gaps."""
    rec_bundle = generate_operational_recommendations(
        day_df,
        explanation,
        weather_override=weather_override,
        buffer_info=buffer_info,
        holiday_ctx=holiday_ctx,
    )
    actions: List[Dict[str, str]] = rec_bundle.get("actions", [])[:4]
    top_factors = explanation.get("top_day_factors", [])[:3]

    c_left, c_right = st.columns([1.0, 1.05], gap="medium")
    with c_left:
        recon = explanation.get("driver_reconciliation") or {}
        featured = recon.get("featured_drivers", []) if recon else []
        prominent_list = [d for d in featured if d.get("prominent", True)] or top_factors
        secondary_list = [d for d in featured if not d.get("prominent", True)]

        def _fmt_driver_row(label: str, val: float, prominent: bool = True) -> str:
            b_cls = ("cs-badge-lime" if val >= 0 else "cs-badge-teal") if prominent else "cs-badge-neutral"
            s_lbl = f"+{val:,.1f}" if val >= 0 else f"{val:,.1f}"
            fw = "600" if prominent else "400"
            col = "#E2E8F0" if prominent else "#CBD5E1"
            return (
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; '
                f'padding:0.42rem 0; border-bottom:1px solid rgba(148,163,184,0.12); font-size:14.4px;">'
                f'<span style="color:{col}; font-weight:{fw};">{label}</span>'
                f'<span class="cs-badge {b_cls}">{s_lbl} rentals</span></div>'
            )

        factor_rows = "".join(_fmt_driver_row(str(f.get("label", "Demand Driver")), float(f.get("contribution", 0.0)), True) for f in prominent_list)

        recon_html = ""
        if recon:
            sec_rows = "".join(_fmt_driver_row(str(f.get("label", "")), float(f.get("contribution", 0.0)), False) for f in secondary_list)
            other_val = float(recon.get("other_factors", 0.0))
            other_lbl = str(recon.get("other_factors_label", "Other factors"))
            clip_val = float(recon.get("clipping_adjustment", 0.0))
            clip_row = _fmt_driver_row("Non-negative overnight clipping adjustment", clip_val, False) if abs(clip_val) >= 0.01 else ""
            base_v = float(recon.get("model_baseline", 0.0))
            pred_v = float(recon.get("predicted_total", 0.0))
            if recon.get("is_additive", True):
                sum_all_drivers = sum(float(d.get("contribution", 0.0)) for d in featured) + other_val
                eq_note = (
                    f"<strong>Total Reconciliation:</strong> {recon.get('model_baseline_label', 'Baseline')} "
                    f"(<strong>{base_v:,.1f}</strong>) + All Drivers (<strong>{sum_all_drivers:+,.1f}</strong>)"
                    + (f" + Clipping (<strong>{clip_val:+,.1f}</strong>)" if abs(clip_val) >= 0.01 else "")
                    + f" = <strong style='color:#BEF264;'>{pred_v:,.1f} rentals</strong>"
                )
            else:
                eq_note = (
                    f"<strong>Daily Reconciliation:</strong> {recon.get('model_baseline_label', 'Comparable Day')} "
                    f"(<strong>{base_v:,.1f}</strong>) + Net Time-Series Shift (<strong>{pred_v - base_v:+,.1f}</strong>) "
                    f"= <strong style='color:#BEF264;'>{pred_v:,.1f} rentals</strong> "
                    f"(individual factor shifts above are marginal sensitivities, not additive SHAP pieces)."
                )
            recon_html = (
                f"<div style='margin-top:0.55rem; padding-top:0.45rem; border-top:1px dashed rgba(148,163,184,0.22);'>"
                f"<div style='font-size:12.5px; text-transform:uppercase; letter-spacing:0.05em; color:#94A3B8; font-weight:700; margin-bottom:0.25rem;'>"
                f"Additional Drivers &amp; Total Reconciliation</div>"
                f"{sec_rows}{_fmt_driver_row(other_lbl, other_val, False)}{clip_row}"
                f"<div style='font-size:13.8px; color:#CBD5E1; margin-top:0.45rem;'>{eq_note}</div></div>"
            )

        with st.container(border=True):
            st.markdown(
                '<div class="cs-section-kicker">Plain-Language Explanation</div>'
                '<div class="cs-card-title">Why This Demand Pattern Is Expected</div>',
                unsafe_allow_html=True,
            )
            st.write(explanation.get("day_narrative", ""))
            if factor_rows:
                st.markdown(factor_rows + recon_html, unsafe_allow_html=True)
            st.caption(
                f"Method: {explanation.get('explanation_method', 'Plain-Language Factor Breakdown')} "
                f"(technical attribution and sanity checks appear in the Validation tab)."
            )

    with c_right:
        with st.container(border=True):
            st.markdown(
                '<div class="cs-section-kicker">Practical Bicycle Allocation &amp; Staffing</div>'
                '<div class="cs-card-title">Recommended Operating Actions</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Scenario Context: {scenario_summary}")
            rec_html = ""
            for rec in actions:
                prio = str(rec.get("priority", "Medium")).lower()
                cls = "cs-rec-high" if prio in {"high", "critical"} else ("cs-rec-caution" if prio == "caution" else "")
                rec_html += (
                    f'<div class="cs-rec-item {cls}">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap;">'
                    f'<div style="font-weight:700; color:#F8FAFC; font-size:15px;">{rec.get("title", "Action")}</div>'
                    f'<span class="cs-badge cs-badge-teal">{rec.get("window", "All Day")}</span>'
                    f'</div>'
                    f'<div style="font-size:14.2px; color:#CBD5E1; margin-top:0.26rem; line-height:1.52;">{rec.get("recommendation", "")}</div>'
                    f'</div>'
                )
            st.markdown(rec_html, unsafe_allow_html=True)
            st.caption(rec_bundle.get("data_scope_notice", ""))

    return rec_bundle


def render_technical_explanations_section(
    day_df: pd.DataFrame,
    explanation: Dict[str, Any],
    validation_report: Dict[str, Any],
    model_key: str,
    model_name: str,
) -> None:
    """Section F1 — Detailed technical attribution, counterfactual test & model implementation details."""
    status = validation_report.get("overall_status", "PASS")
    badge_cls = (
        "cs-badge-pass"
        if status == "PASS"
        else ("cs-badge-inconclusive" if status == "INCONCLUSIVE" else "cs-badge-fail")
    )
    st.markdown(
        f'<div style="margin-bottom:0.65rem;">'
        f'<span class="cs-badge {badge_cls}">Explanation Verification: {status}</span> '
        f'<span style="font-size:15px; color:#CBD5E1; margin-left:0.5rem;">'
        f'Implementation Identifier: <code>{model_name}</code> (<code>{model_key}</code>) &bull; '
        f'Faithfulness: <strong>{validation_report.get("explanation_faithfulness", "High")}</strong></span></div>',
        unsafe_allow_html=True,
    )

    cf = validation_report.get("counterfactual", {})
    if cf:
        st.markdown("**Explanation Trustworthiness Validation (One-Factor Counterfactual Test)**")
        peak_hr = int(cf.get("peak_hr", 0))
        peak_rows = day_df[day_df["hr"] == peak_hr]
        orig_peak = float(peak_rows["predicted_demand"].iloc[0]) if not peak_rows.empty else 0.0
        delta = float(cf.get("actual_prediction_delta", 0.0))
        mod_peak = max(0.0, orig_peak + delta)
        cf_table = pd.DataFrame(
            [
                {
                    "Scenario": f"Original active inputs (Peak {format_hour_dual(peak_hr)})",
                    "Peak Forecast": f"{orig_peak:,.1f} bikes/hr",
                    "Difference": "—",
                    "Check": cf.get("status", "PASS"),
                },
                {
                    "Scenario": f"Modified factor: {cf.get('perturbation', cf.get('factor_tested', 'N/A'))}",
                    "Peak Forecast": f"{mod_peak:,.1f} bikes/hr",
                    "Difference": f"{delta:+.1f} bikes/hr",
                    "Check": f"Direction matches ({cf.get('expected_direction', 'verified')})"
                    if cf.get("passed")
                    else cf.get("status", "INCONCLUSIVE"),
                },
            ]
        )
        st.dataframe(cf_table, width="stretch", hide_index=True)
        st.caption(
            f"{cf.get('notes', '')} Perturbation checks verify model attribution behavior rather than real-world rider causation."
        )

    st.markdown(f"**Technical Model Mechanism ({model_name}):** {explanation.get('how_model_predicts', '')}")
    st.markdown(f"**Reference Baselines & Attribution Methodology:** {explanation.get('reference_comparison_note', '')}")
    for chk in validation_report.get("checks", []):
        st.write(f"- **[{chk.get('status', 'PASS')}] {chk['check_name']}**: {chk['detail']}")


def render_planner_explanations_and_actions(
    day_df: pd.DataFrame,
    explanation: Dict[str, Any],
    validation_report: Dict[str, Any],
    scenario_summary: str,
    weather_override: Optional[pd.DataFrame] = None,
    buffer_info: Optional[Dict[str, Any]] = None,
    holiday_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper combining balanced Section E insights & Section F technical expander."""
    rec_bundle = render_operator_summary_and_recommendations(
        day_df=day_df,
        explanation=explanation,
        scenario_summary=scenario_summary,
        weather_override=weather_override,
        buffer_info=buffer_info,
        holiday_ctx=holiday_ctx,
    )
    with st.expander("Section F1 · Feature Attribution, Counterfactual & Implementation Details (Technical)", expanded=False):
        render_technical_explanations_section(
            day_df=day_df,
            explanation=explanation,
            validation_report=validation_report,
            model_key=str(explanation.get("model_key", "")),
            model_name=str(explanation.get("model_name", "")),
        )
    return rec_bundle
