"""Shared display formatting utilities for CycleSense AI."""

from __future__ import annotations


def format_hour_dual(hr: int) -> str:
    """Format an integer hour (0..23) as combined 12-hour and 24-hour time.

    Examples:
        0  -> '12:00 AM (00:00)'
        5  -> '5:00 AM (05:00)'
        12 -> '12:00 PM (12:00)'
        17 -> '5:00 PM (17:00)'
    """
    h = int(hr) % 24
    period = "AM" if h < 12 else "PM"
    h12 = 12 if (h % 12 == 0) else (h % 12)
    return f"{h12}:00 {period} ({h:02d}:00)"
