"""Year-aware Washington, D.C. public holiday calendar and calendar context helpers.

Reproduces all 21 official UCI Capital Bikeshare holiday flags (2011-2012, including
D.C. Emancipation Day on April 16 observed) while resolving holidays accurately for
any future or historical forecast date without leaking future data.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Optional

import pandas as pd

from src.utils.config import RANDOM_STATE  # noqa: F401

DC_TIMEZONE = "America/New_York"


def _observed_fixed_holiday(year: int, month: int, day: int) -> dt.date:
    """Apply standard U.S. / D.C. weekend-observation rule (Sat -> Fri, Sun -> Mon)."""
    actual = dt.date(year, month, day)
    if actual.weekday() == 5:  # Saturday -> Friday
        return actual - dt.timedelta(days=1)
    if actual.weekday() == 6:  # Sunday -> Monday
        return actual + dt.timedelta(days=1)
    return actual


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> dt.date:
    """Return the nth occurrence (1-indexed) of weekday (0=Mon..6=Sun) in a month."""
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    day = 1 + offset + (nth - 1) * 7
    return dt.date(year, month, day)


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in a month."""
    if month == 12:
        next_first = dt.date(year + 1, 1, 1)
    else:
        next_first = dt.date(year, month + 1, 1)
    last_day = next_first - dt.timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - dt.timedelta(days=offset)


def get_dc_holidays_for_year(year: int) -> Dict[dt.date, str]:
    """Return observed Washington, D.C. public holidays for a calendar year."""
    holidays: Dict[dt.date, str] = {}

    def _register(holiday_date: dt.date, name: str) -> None:
        if holiday_date.year == year:
            holidays[holiday_date] = name

    # New Year's Day (if Jan 1 of year+1 falls on Sat, observed on Dec 31 of year)
    _register(_observed_fixed_holiday(year, 1, 1), "New Year's Day")
    _register(_observed_fixed_holiday(year + 1, 1, 1), "New Year's Day")

    # Federal & District holidays
    _register(_nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day")
    _register(_nth_weekday(year, 2, 0, 3), "Washington's Birthday")
    _register(_observed_fixed_holiday(year, 4, 16), "D.C. Emancipation Day")
    _register(_last_weekday(year, 5, 0), "Memorial Day")
    if year >= 2021:
        _register(_observed_fixed_holiday(year, 6, 19), "Juneteenth National Independence Day")
    _register(_observed_fixed_holiday(year, 7, 4), "Independence Day")
    _register(_nth_weekday(year, 9, 0, 1), "Labor Day")
    _register(_nth_weekday(year, 10, 0, 2), "Columbus Day")
    _register(_observed_fixed_holiday(year, 11, 11), "Veterans Day")
    _register(_nth_weekday(year, 11, 3, 4), "Thanksgiving Day")
    _register(_observed_fixed_holiday(year, 12, 25), "Christmas Day")

    return holidays


def get_holiday_name(target_date: Any) -> Optional[str]:
    """Return official D.C. holiday name for target_date, or None."""
    d = pd.Timestamp(target_date).date()
    return get_dc_holidays_for_year(d.year).get(d)


def _format_day_short(d: dt.date) -> str:
    return f"{d.day} {d.strftime('%B %Y')}"


def get_holiday_context(
    target_date: Any,
    full_df: Optional[pd.DataFrame] = None,
    reference_today: Any = None,
) -> Dict[str, Any]:
    """Build exact, non-ambiguous calendar and holiday context for a target date.

    When target_date is inside full_df, dataset holiday/workingday flags take precedence
    and are enriched with official D.C. holiday names. Never emits "Tomorrow is a holiday"
    when target_date itself is the holiday.
    """
    ts = pd.Timestamp(target_date).normalize()
    d = ts.date()
    weekday_name = d.strftime("%A")
    is_weekend = bool(d.weekday() >= 5)

    # Check calendar rule for target, previous, and next day
    holiday_name = get_holiday_name(d)
    next_holiday_name = get_holiday_name(d + dt.timedelta(days=1))
    prev_holiday_name = get_holiday_name(d - dt.timedelta(days=1))

    # Align with historical dataset holiday/workingday flag if available
    dataset_holiday: Optional[bool] = None
    dataset_workingday: Optional[bool] = None
    if full_df is not None and not full_df.empty and "date" in full_df.columns:
        day_rows = full_df[pd.to_datetime(full_df["date"]).dt.date == d]
        if not day_rows.empty:
            if "holiday" in day_rows.columns:
                dataset_holiday = bool(int(day_rows["holiday"].max()) == 1)
            if "workingday" in day_rows.columns:
                dataset_workingday = bool(int(day_rows["workingday"].max()) == 1)

    is_holiday = bool(dataset_holiday) if dataset_holiday is not None else bool(holiday_name is not None)
    if is_holiday and holiday_name is None:
        holiday_name = "Public Holiday"

    is_workingday = (
        bool(dataset_workingday)
        if dataset_workingday is not None
        else bool((not is_holiday) and (not is_weekend))
    )

    if reference_today is not None:
        today_date = pd.Timestamp(reference_today).date()
    else:
        today_date = pd.Timestamp.now(tz=DC_TIMEZONE).date()
    tomorrow_date = today_date + dt.timedelta(days=1)

    if d == today_date:
        relation = "Matches today (Washington, D.C.)"
    elif d == tomorrow_date:
        relation = "Matches tomorrow (Washington, D.C.)"
    elif full_df is not None and dataset_holiday is not None:
        relation = "Historical evaluation date (2011–2012 dataset)"
    else:
        relation = "Selected future / custom planning date"

    icon = "🎄" if holiday_name and "Christmas" in holiday_name else "📅"
    short_label = _format_day_short(d)

    if is_holiday:
        badge = "HOLIDAY"
        banner_type = "holiday"
        banner_title = f"{icon} {short_label} — {holiday_name}"
        banner_message = (
            f"{d.strftime('%Y-%m-%d')} ({weekday_name}) is {holiday_name} (official public holiday). "
            "Commuter rush-hour travel largely stops and demand follows irregular leisure patterns."
        )
        adjacent_notes = []
        if prev_holiday_name:
            adjacent_notes.append(f"Previous day: {prev_holiday_name}")
        if next_holiday_name:
            adjacent_notes.append(f"Tomorrow ({(d + dt.timedelta(days=1)).strftime('%b %d')}): {next_holiday_name}")
        adjacent_note = " | ".join(adjacent_notes)
    elif next_holiday_name:
        badge = "HOLIDAY EVE"
        banner_type = "holiday_eve"
        day_kind = "Weekend" if is_weekend else "Working Day"
        banner_title = f"📅 {short_label} — {day_kind} (Tomorrow is {next_holiday_name})"
        banner_message = (
            f"{d.strftime('%Y-%m-%d')} ({weekday_name}) is a normal {day_kind.lower()}, "
            f"and tomorrow ({(d + dt.timedelta(days=1)).strftime('%Y-%m-%d')}) is {next_holiday_name}. "
            "Holiday-eve travel schedules may shift evening demand earlier than usual."
        )
        adjacent_note = f"Tomorrow is {next_holiday_name}"
    elif prev_holiday_name:
        badge = "POST-HOLIDAY" if not is_weekend else "WEEKEND"
        banner_type = "post_holiday"
        day_kind = "Weekend" if is_weekend else "Working Day"
        banner_title = f"📅 {short_label} — {day_kind} (Previous day was {prev_holiday_name})"
        banner_message = (
            f"{d.strftime('%Y-%m-%d')} ({weekday_name}) is a {day_kind.lower()} following {prev_holiday_name} "
            f"(previous day was {prev_holiday_name}). "
            "Residual holiday-break travel can keep midday demand slightly higher than ordinary weekdays."
        )
        adjacent_note = f"Previous day was {prev_holiday_name}"
    elif is_weekend:
        badge = "WEEKEND"
        banner_type = "weekend"
        banner_title = f"🌤️ {short_label} — Weekend (Non-Working Day)"
        banner_message = (
            f"{d.strftime('%Y-%m-%d')} ({weekday_name}) is a weekend non-working day (not a public holiday). "
            "Expect broad midday leisure demand rather than morning/evening commuter spikes."
        )
        adjacent_note = ""
    else:
        badge = "WORKING DAY"
        banner_type = "workingday"
        banner_title = f"💼 {short_label} — Ordinary Working Day"
        banner_message = (
            f"{d.strftime('%Y-%m-%d')} ({weekday_name}) is a standard working day with morning (08:00) "
            "and evening (17:00–18:00) commuter demand peaks."
        )
        adjacent_note = ""

    return {
        "date_str": d.strftime("%Y-%m-%d"),
        "date_display": short_label,
        "weekday_name": weekday_name,
        "is_holiday": is_holiday,
        "is_weekend": is_weekend,
        "is_workingday": is_workingday,
        "holiday_name": holiday_name,
        "next_day_holiday_name": next_holiday_name,
        "prev_day_holiday_name": prev_holiday_name,
        "calendar_badge": badge,
        "banner_type": banner_type,
        "banner_title": banner_title,
        "banner_message": banner_message,
        "adjacent_note": adjacent_note,
        "date_relation_note": relation,
    }
