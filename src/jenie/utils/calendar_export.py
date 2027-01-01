"""RFC 5545 iCalendar (.ics) exporter for Jenie tasks and deadlines."""

from __future__ import annotations

from datetime import timedelta

from jenie.memory.models import Task, TaskStatus
from jenie.utils.dates import parse_iso_date, utc_now


def _escape_ics_text(value: str) -> str:
    return (
        (value or "")
        .replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def _fold_ics_line(line: str) -> str:
    """Fold lines at 75 octets per RFC 5545."""
    if len(line) <= 75:
        return line
    chunks = [line[:75]]
    rest = line[75:]
    while rest:
        chunks.append(" " + rest[:74])
        rest = rest[74:]
    return "\r\n".join(chunks)


def export_tasks_to_ics(
    tasks: list[Task],
    *,
    include_completed: bool = False,
) -> tuple[str, int]:
    """Build a standards-compliant `.ics` string for tasks that have due dates.

    Returns `(ics_content, exported_event_count)`.
    """
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Jenie Personal AI//Context-to-Action//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "X-WR-CALNAME:Jenie Tasks",
    ]

    exported = 0
    for task in tasks:
        if not include_completed and task.status == TaskStatus.COMPLETED:
            continue
        due = parse_iso_date(task.due_date)
        if due is None:
            continue

        dtstart = due.strftime("%Y%m%d")
        dtend = (due + timedelta(days=1)).strftime("%Y%m%d")
        desc_parts = [
            f"Priority: {task.priority.value.title()}",
            f"Category: {task.category.value}",
            f"Source: {task.source.value}",
        ]
        if task.due_date_source:
            desc_parts.append(f"Deadline origin: {task.due_date_source.value}")
        if task.description:
            desc_parts.append("")
            desc_parts.append(task.description)
        description = "\n".join(desc_parts)

        priority_num = {"high": "1", "medium": "5", "low": "9"}[task.priority.value]

        event_lines = [
            "BEGIN:VEVENT",
            f"UID:jenie-task-{task.id}@jenie.local",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{dtstart}",
            f"DTEND;VALUE=DATE:{dtend}",
            f"SUMMARY:{_escape_ics_text(task.title)}",
            f"DESCRIPTION:{_escape_ics_text(description)}",
            f"CATEGORIES:{_escape_ics_text(task.category.value.upper())}",
            f"PRIORITY:{priority_num}",
            f"STATUS:{'COMPLETED' if task.status == TaskStatus.COMPLETED else 'CONFIRMED'}",
            "END:VEVENT",
        ]
        lines.extend(_fold_ics_line(line) for line in event_lines)
        exported += 1

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n", exported
