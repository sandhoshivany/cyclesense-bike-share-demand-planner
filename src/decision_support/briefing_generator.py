"""Intelligent Daily Operations Briefing Generator & PDF Export (Zero External APIs)."""

import io
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


def _classify_demand_outlook(pct_diff: float) -> str:
    if pct_diff >= 12.0:
        return "Elevated Demand Day"
    if pct_diff <= -12.0:
        return "Reduced Demand Day"
    return "Typical Demand Day"


def build_daily_operations_briefing(
    day_df: pd.DataFrame,
    explanation: Dict[str, Any],
    recommendations: Dict[str, Any],
    selected_model_label: str,
    sim_result: Optional[Dict[str, Any]] = None,
    retrospective_weather: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate deterministic A-E manager briefing directly from real forecast, XAI, and simulator state."""
    forecast_date = str(explanation["forecast_date"])
    pred_total = float(day_df["predicted_demand"].sum())
    comp_total = float(explanation["comparable_day_total"])
    diff_total = float(explanation["difference_total"])
    pct_diff = float(explanation["pct_difference"])
    outlook_class = _classify_demand_outlook(pct_diff)

    uncertainty = explanation.get("uncertainty", {})
    rel_label = uncertainty.get("reliability_label", "Normal forecast conditions")
    cond_cat = uncertainty.get("condition_category", rel_label)
    guidance = uncertainty.get("interpretation_guidance", "")
    reasons = uncertainty.get("reasons", [])

    peaks = explanation.get("peak_hours", [])[:3]
    critical_periods = [
        {
            "rank": p["rank"],
            "hour_label": p["hour_label"],
            "predicted_rentals": float(p["predicted_rentals"]),
            "comparable_hour_avg": float(p["comparable_hour_avg"]),
            "difference_vs_comparable": float(p["difference_vs_comparable"]),
            "summary": p["plain_explanation"],
        }
        for p in peaks
    ]

    top_peak = critical_periods[0] if critical_periods else None
    dir_phrase = "above" if diff_total >= 0 else "below"
    peak_phrase = (
        f"Peak demand is projected around {top_peak['hour_label']} (~{top_peak['predicted_rentals']:.0f} rentals/hr). "
        if top_peak
        else ""
    )

    if sim_result:
        fleet_phrase = (
            f"Under your assumed capacity of {sim_result['assumed_capacity']:,} bikes/hr ({sim_result['scenario_name']}), "
            f"peak capacity pressure reaches {sim_result['peak_pressure_ratio_pct']:.1f}% with "
            f"{sim_result['hours_over_capacity']} hour(s) exceeding assumed capacity "
            f"(hypothetical shortfall estimate: {sim_result['daily_hypothetical_unmet_total']:.0f} rentals)."
        )
    else:
        fleet_phrase = "No custom fleet-capacity simulation scenario was selected."

    exec_summary = (
        f"For {forecast_date}, the {selected_model_label} projects {pred_total:,.0f} total city-wide bike rentals—"
        f"{abs(pct_diff):.1f}% {dir_phrase} a typical similar historical day ({comp_total:,.0f}), classified as a "
        f"{outlook_class}. {peak_phrase}{fleet_phrase} Forecast condition status is '{rel_label}' ({cond_cat}). "
        f"Because tomorrow's realized weather is unavailable at forecast cutoff, staff should confirm local weather "
        f"updates before finalizing shift deployment."
    )

    return {
        "forecast_date": forecast_date,
        "model_label": selected_model_label,
        "forecast_cutoff": str(explanation.get("forecast_origin", "")),
        "demand_outlook": {
            "expected_daily_rentals": pred_total,
            "comparable_day_total": comp_total,
            "difference_total": diff_total,
            "pct_difference": pct_diff,
            "classification": outlook_class,
        },
        "critical_periods": critical_periods,
        "operational_preparation": {
            "actions": recommendations.get("actions", []),
            "simulator_summary": sim_result,
        },
        "reliability_assessment": {
            "reliability_label": rel_label,
            "condition_category": cond_cat,
            "reasons": reasons,
            "guidance": guidance,
            "limitations_note": uncertainty.get("limitations_note", ""),
            "retrospective_weather": retrospective_weather,
        },
        "executive_summary": exec_summary,
        "limitations": [
            "Future Weather Unknown: Forecast models exclude realized next-day weather to avoid leakage; sudden rain, snow, or temperature drops can shift actual ridership.",
            "Aggregate City-Wide Data: The UCI Bike Sharing dataset tracks system-wide hourly rentals without station IDs, dock capacities, or GPS locations—recommendations cover city-wide timing and staffing rather than specific stations.",
            "Scenario Assumptions: Fleet utilization and shortfall figures reflect user-supplied capacity assumptions rather than real-time fleet telemetry.",
        ],
    }


def _wrap_text(text: str, width: int = 96) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(str(text), width=width))


def generate_briefing_pdf_bytes(
    briefing: Dict[str, Any],
    day_df: Optional[pd.DataFrame] = None,
) -> bytes:
    """Render the Daily Operations Briefing to a formatted A4 PDF using Matplotlib PdfPages."""
    buf = io.BytesIO()
    outlook = briefing["demand_outlook"]
    rel = briefing["reliability_assessment"]
    prep = briefing["operational_preparation"]
    sim = prep.get("simulator_summary")

    with PdfPages(buf) as pdf:
        # Page 1: Executive Summary, Outlook, Peak Hours, Reliability
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#FFFFFF")
        ax = fig.add_axes([0.06, 0.04, 0.88, 0.92])
        ax.axis("off")

        y = 0.98
        ax.text(0.0, y, "CYCLESENSE AI — DAILY OPERATIONS BRIEFING", fontsize=15, fontweight="bold", color="#A80F24", va="top")
        y -= 0.032
        ax.text(
            0.0,
            y,
            f"Forecast Date: {briefing['forecast_date']}   |   Active Model: {briefing['model_label']}   |   Cutoff: {briefing['forecast_cutoff']}",
            fontsize=8.8,
            color="#333333",
            va="top",
        )
        y -= 0.018
        ax.plot([0, 1], [y, y], color="#E32636", linewidth=1.6, transform=ax.transAxes)
        y -= 0.025

        def _add_section(title: str, body_lines: list, gap: float = 0.018) -> None:
            nonlocal y
            ax.text(0.0, y, title, fontsize=11, fontweight="bold", color="#111111", va="top")
            y -= 0.024
            for line in body_lines:
                wrapped = _wrap_text(line, width=94)
                n_lines = wrapped.count("\n") + 1
                ax.text(0.01, y, wrapped, fontsize=8.8, color="#222222", va="top", linespacing=1.35)
                y -= 0.019 * n_lines + 0.005
            y -= gap

        _add_section(
            "E. Executive Summary",
            [briefing["executive_summary"]],
        )

        _add_section(
            "A. Demand Outlook",
            [
                f"Expected Daily Rentals: {outlook['expected_daily_rentals']:,.0f} ({outlook['classification']})",
                f"Typical Similar Historical Day: {outlook['comparable_day_total']:,.0f} | Difference: {outlook['difference_total']:+,.0f} ({outlook['pct_difference']:+.1f}%)",
            ],
        )

        peak_lines = [
            f"Peak #{p['rank']} at {p['hour_label']}: {p['predicted_rentals']:.0f} expected rentals ({p['difference_vs_comparable']:+.0f} vs. typical {p['comparable_hour_avg']:.0f})."
            for p in briefing["critical_periods"]
        ]
        _add_section("B. Critical Peak Periods", peak_lines or ["No peak hours identified."])

        action_lines = [
            f"[{a.get('priority', 'Normal')} | {a.get('window', '')}] {a.get('title', '')}: {a.get('recommendation', '')}"
            for a in prep.get("actions", [])
        ]
        if sim:
            action_lines.append(
                f"[Fleet Scenario: {sim['scenario_name']}] Assumed Capacity = {sim['assumed_capacity']:,} bikes/hr | "
                f"Peak Pressure = {sim['peak_pressure_ratio_pct']:.1f}% | Hours Over Assumed Capacity = {sim['hours_over_capacity']} | "
                f"Hypothetical Shortfall Estimate = {sim['daily_hypothetical_unmet_total']:.0f} rentals."
            )
        _add_section("C. Operational Preparation & Fleet Scenario", action_lines)

        rel_lines = [
            f"Condition Status: {rel['reliability_label']} ({rel['condition_category']})",
            *[f"- {r}" for r in rel.get("reasons", [])[:4]],
            f"Guidance: {rel.get('guidance', '')}",
        ]
        retro = rel.get("retrospective_weather")
        if retro and (retro.get("is_bad_weather_day") or retro.get("is_holiday")):
            rel_lines.append(retro.get("interpretation_note", ""))
        _add_section("D. Reliability Assessment & Weather Caveats", rel_lines)

        _add_section("Important Dataset & Modeling Limitations", briefing["limitations"], gap=0.005)

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Optional Page 2: Visual 24-Hour Demand Curve when day_df provided
        if day_df is not None and not day_df.empty:
            fig2, ax2 = plt.subplots(figsize=(8.27, 4.4), facecolor="#FFFFFF")
            d_sorted = day_df.sort_values("hr")
            hrs = d_sorted["hr"].astype(int)
            ax2.plot(hrs, d_sorted["predicted_demand"], color="#E32636", marker="o", linewidth=2.2, label="Predicted Demand")
            if sim:
                ax2.axhline(sim["assumed_capacity"], color="#1F2937", linestyle="--", linewidth=1.6, label=f"Assumed Capacity ({sim['assumed_capacity']:,}/hr)")
            ax2.set_title(f"24-Hour Operational Demand Curve — {briefing['forecast_date']} ({briefing['model_label']})", fontsize=11, fontweight="bold")
            ax2.set_xlabel("Hour of Day (0–23)")
            ax2.set_ylabel("Hourly Rentals")
            ax2.set_xticks(range(0, 24))
            ax2.grid(alpha=0.25)
            ax2.legend()
            fig2.tight_layout()
            pdf.savefig(fig2, bbox_inches="tight")
            plt.close(fig2)

    buf.seek(0)
    return buf.getvalue()
