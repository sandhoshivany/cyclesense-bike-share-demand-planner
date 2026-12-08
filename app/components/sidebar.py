"""Minimalist 3-section sidebar navigation with one global shared evaluation date across all pages."""

from typing import Dict, List, Tuple

import streamlit as st

NAV_ITEMS: List[Tuple[str, str]] = [
    ("01 · Overview", "Overview"),
    ("02 · Forecast Planner", "Forecast Planner"),
    ("03 · Model Performance & Insights", "Model Performance & Insights"),
]

MODEL_CHOICES: List[str] = ["hist_gradient_boosting", "sarima", "seasonal_naive"]

MODEL_LABELS: Dict[str, str] = {
    "hist_gradient_boosting": "HistGradientBoosting Regressor",
    "sarima": "SARIMA",
    "seasonal_naive": "Seasonal Naive",
}

OPERATOR_MODEL_LABELS: Dict[str, str] = {
    "hist_gradient_boosting": "Recommended Forecasting Approach",
    "sarima": "Seasonal Statistical Forecasting",
    "seasonal_naive": "Last-Week Same-Hour Baseline",
}

GLOBAL_DATE_KEY = "global_forecast_date"
GLOBAL_MODEL_KEY = "global_selected_model"
_PERSISTED_DATE_KEY = "_persisted_forecast_date"
_PERSISTED_MODEL_KEY = "_persisted_selected_model"


def _select_section(label: str) -> None:
    """Update active page in callback so widget keys remain mounted during single-pass rerun."""
    st.session_state["active_section"] = label


def _on_date_change() -> None:
    if GLOBAL_DATE_KEY in st.session_state:
        st.session_state[_PERSISTED_DATE_KEY] = st.session_state[GLOBAL_DATE_KEY]


def _on_model_change() -> None:
    if GLOBAL_MODEL_KEY in st.session_state:
        st.session_state[_PERSISTED_MODEL_KEY] = st.session_state[GLOBAL_MODEL_KEY]


def render_sidebar(
    available_dates: List[str],
    default_model: str = "hist_gradient_boosting",
) -> Dict[str, object]:
    """Render sidebar with strictly 3 sections, shared active model, and one 28-day evaluation date."""
    valid_labels = [label for label, _ in NAV_ITEMS]
    current = st.session_state.get("active_section")
    if current not in valid_labels:
        legacy_map = {
            "01. Overview": "01 · Overview",
            "02. Forecast Planner": "02 · Forecast Planner",
            "03. Model Performance & Insights": "03 · Model Performance & Insights",
            "03 · Model Performance": "03 · Model Performance & Insights",
        }
        st.session_state["active_section"] = legacy_map.get(str(current), valid_labels[0])

    # Restore/initialize canonical non-widget state first so any rerun preserves selections
    model_default = default_model if default_model in MODEL_CHOICES else "hist_gradient_boosting"
    if (
        _PERSISTED_MODEL_KEY not in st.session_state
        or st.session_state[_PERSISTED_MODEL_KEY] not in MODEL_CHOICES
    ):
        st.session_state[_PERSISTED_MODEL_KEY] = model_default
    if (
        GLOBAL_MODEL_KEY not in st.session_state
        or st.session_state[GLOBAL_MODEL_KEY] not in MODEL_CHOICES
    ):
        st.session_state[GLOBAL_MODEL_KEY] = st.session_state[_PERSISTED_MODEL_KEY]
    else:
        st.session_state[_PERSISTED_MODEL_KEY] = st.session_state[GLOBAL_MODEL_KEY]

    default_date_val = (
        available_dates[min(7, len(available_dates) - 1)] if available_dates else ""
    )
    if (
        _PERSISTED_DATE_KEY not in st.session_state
        or st.session_state[_PERSISTED_DATE_KEY] not in available_dates
    ):
        st.session_state[_PERSISTED_DATE_KEY] = default_date_val
    if (
        GLOBAL_DATE_KEY not in st.session_state
        or st.session_state[GLOBAL_DATE_KEY] not in available_dates
    ):
        st.session_state[GLOBAL_DATE_KEY] = st.session_state[_PERSISTED_DATE_KEY]
    else:
        st.session_state[_PERSISTED_DATE_KEY] = st.session_state[GLOBAL_DATE_KEY]

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.25rem 0 0.85rem 0; border-bottom: 1px solid rgba(148,163,184,0.16); margin-bottom: 0.7rem;">
                <div class="cs-brand-title" style="font-size: 24px; font-weight: 800; color: #F8FAFC; letter-spacing: -0.025em; line-height: 1.15;">
                    CycleSense <span style="color:#14B8A6;">AI</span>
                </div>
                <div style="font-size: 14px; color: #CBD5E1; margin-top: 0.28rem;">
                    Bike-Share Demand &amp; Weather Planner
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="cs-nav-group">Navigation</div>', unsafe_allow_html=True)
        for label, _ in NAV_ITEMS:
            is_active = st.session_state["active_section"] == label
            st.button(
                label,
                key=f"nav_{label}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_select_section,
                args=(label,),
            )

        st.markdown('<div class="cs-nav-group">Global Forecast Controls</div>', unsafe_allow_html=True)
        selected_model = st.selectbox(
            "Active Model",
            options=MODEL_CHOICES,
            format_func=lambda k: MODEL_LABELS.get(k, k),
            key=GLOBAL_MODEL_KEY,
            on_change=_on_model_change,
            help="Shared across all three pages to compare predictions and plain-language drivers.",
        )

        selected_date = st.selectbox(
            "Evaluation Date (28-Day Window)",
            options=available_dates,
            key=GLOBAL_DATE_KEY,
            on_change=_on_date_change,
            help=(
                "The evaluation covers 28 days (672 expected hourly slots, Dec 4–31, 2012). "
                "The source dataset contains 670 observed hourly records, with two missing hourly timestamps."
            ),
        )
        st.session_state[_PERSISTED_DATE_KEY] = str(selected_date)
        st.session_state[_PERSISTED_MODEL_KEY] = str(selected_model)

        op_label = OPERATOR_MODEL_LABELS.get(str(selected_model), str(selected_model))
        st.markdown(
            f"""
            <div style="margin-top: 1.15rem; padding: 0.85rem 0.95rem; border-radius: 10px;
                 background: rgba(19, 30, 51, 0.78); border: 1px solid rgba(148,163,184,0.16);
                 font-size: 14px; color: #CBD5E1; line-height: 1.55;">
                <div style="font-weight: 700; color: #14B8A6; margin-bottom: 0.3rem; text-transform: uppercase; letter-spacing: 0.06em; font-size: 13px;">
                    Shared Session State
                </div>
                Selected Date: <strong>{selected_date}</strong><br/>
                Approach: <strong>{op_label}</strong><br/>
                Test Window: <strong>28 days (670 / 672 obs hrs)</strong><br/>
                Cutoff: <strong>Prior Evening 11:00 PM</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "section": st.session_state["active_section"],
        "selected_model": str(selected_model),
        "selected_date": str(selected_date),
    }
