"""Strict date and deadline helpers for Jenie.

Design rule: Jenie must never silently guess or invent ambiguous dates.
Unambiguous ISO-8601 inputs are normalized; ambiguous strings (such as
"01/05/2027" or "next Friday") are flagged instead of guessed.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format (seconds precision)."""
    return utc_now().replace(microsecond=0).isoformat()


def local_today() -> date:
    """Return today's local date."""
    return date.today()


def parse_iso_date(raw: str | date | datetime | None) -> date | None:
    """Parse an unambiguous ISO-8601 date or datetime into a `date`.

    Returns `None` for empty, ambiguous, or invalid inputs.
    """
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw

    text = raw.strip()
    if not text:
        return None

    if _ISO_DATE_RE.match(text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None

    # Allow ISO-8601 datetime strings (including trailing 'Z').
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        return datetime.fromisoformat(candidate).date()
    except ValueError:
        return None


def validate_due_date(raw: str | date | datetime | None) -> tuple[str | None, bool]:
    """Validate a due date value.

    Returns `(canonical_iso_date_or_none, is_ambiguous)`:
    - Missing/blank input -> `(None, False)`
    - Valid ISO date/datetime -> `("YYYY-MM-DD", False)`
    - Non-empty ambiguous or invalid input -> `(None, True)`
    """
    if raw is None:
        return None, False
    if isinstance(raw, str) and not raw.strip():
        return None, False

    parsed = parse_iso_date(raw)
    if parsed is None:
        return None, True
    return parsed.isoformat(), False


def is_overdue(raw: str | date | datetime | None, *, today: date | None = None) -> bool:
    """True when `raw` is a valid date strictly before `today`."""
    parsed = parse_iso_date(raw)
    if parsed is None:
        return False
    ref = today or local_today()
    return parsed < ref


def is_due_today(raw: str | date | datetime | None, *, today: date | None = None) -> bool:
    """True when `raw` equals `today`."""
    parsed = parse_iso_date(raw)
    if parsed is None:
        return False
    ref = today or local_today()
    return parsed == ref


def is_due_within_days(
    raw: str | date | datetime | None,
    days: int,
    *,
    today: date | None = None,
) -> bool:
    """True when `raw` falls in `[today, today + days]`."""
    parsed = parse_iso_date(raw)
    if parsed is None or days < 0:
        return False
    ref = today or local_today()
    return ref <= parsed <= (ref + timedelta(days=days))


def format_due_date(raw: str | date | datetime | None, *, today: date | None = None) -> str:
    """Format a due date with a readable relative label."""
    parsed = parse_iso_date(raw)
    if parsed is None:
        return "No deadline"
    ref = today or local_today()
    delta = (parsed - ref).days
    iso = parsed.isoformat()
    if delta < 0:
        return f"{iso} ({abs(delta)}d overdue)"
    if delta == 0:
        return f"{iso} (today)"
    if delta == 1:
        return f"{iso} (tomorrow)"
    return f"{iso} (in {delta}d)"
