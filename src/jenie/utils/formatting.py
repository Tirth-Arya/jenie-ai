"""Rich terminal formatting helpers for tasks, memories, approvals, and logs."""

from __future__ import annotations

import json
from datetime import date

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from jenie.agent.schemas import DailyBrief, ImageExtractionResult, ResearchReport
from jenie.memory.models import (
    ActionLog,
    ApprovalStatus,
    DueDateSource,
    ExecutionStatus,
    Memory,
    Task,
    TaskPriority,
    TaskStatus,
)
from jenie.services.approval_service import ProposedAction
from jenie.services.task_service import TaskSummary
from jenie.utils.dates import format_due_date, is_overdue

_PRIORITY_STYLE = {
    TaskPriority.HIGH: "bold red",
    TaskPriority.MEDIUM: "yellow",
    TaskPriority.LOW: "green",
}

_STATUS_STYLE = {
    TaskStatus.PENDING: "cyan",
    TaskStatus.IN_PROGRESS: "bold yellow",
    TaskStatus.COMPLETED: "dim green",
}

_DUE_SOURCE_TAG = {
    DueDateSource.EXTRACTED: "[ext]",
    DueDateSource.SUGGESTED: "[sug]",
    DueDateSource.USER: "[usr]",
}


def build_tasks_table(
    tasks: list[Task],
    *,
    today: date | None = None,
    title: str = "Tasks",
) -> Table:
    """Render a Rich table displaying tasks and deadline provenance."""
    table = Table(title=title, show_lines=False)
    table.add_column("ID", style="dim", justify="right")
    table.add_column("Title", style="bold")
    table.add_column("Priority")
    table.add_column("Due Date")
    table.add_column("Category", style="magenta")
    table.add_column("Status")
    table.add_column("Source", style="dim")

    for task in tasks:
        due_text = Text(format_due_date(task.due_date, today=today))
        if task.due_date and task.due_date_source:
            due_text.append(f" {_DUE_SOURCE_TAG[task.due_date_source]}", style="dim")
        if task.status != TaskStatus.COMPLETED and is_overdue(task.due_date, today=today):
            due_text.stylize("bold red")

        source_label = task.source.value
        if task.confidence is not None:
            source_label = f"{source_label} ({int(round(task.confidence * 100))}%)"

        table.add_row(
            str(task.id),
            task.title,
            Text(task.priority.value.upper(), style=_PRIORITY_STYLE[task.priority]),
            due_text,
            task.category.value,
            Text(task.status.value, style=_STATUS_STYLE[task.status]),
            source_label,
        )

    return table


def build_task_summary_panel(summary: TaskSummary) -> Panel:
    """Compact summary bar for saved task counts."""
    line = (
        f"[bold]{summary.total}[/bold] total · "
        f"[cyan]{summary.pending}[/cyan] pending · "
        f"[yellow]{summary.in_progress}[/yellow] in progress · "
        f"[green]{summary.completed}[/green] completed · "
        f"[bold red]{summary.overdue}[/bold red] overdue · "
        f"[bold cyan]{summary.due_today}[/bold cyan] due today · "
        f"{summary.upcoming_7d} next 7d"
    )
    return Panel(line, title="Task Summary", border_style="cyan")


def build_memories_table(
    memories: list[Memory],
    *,
    title: str = "Saved Memories",
) -> Table:
    table = Table(title=title, show_lines=False)
    table.add_column("ID", style="dim", justify="right")
    table.add_column("Category", style="magenta")
    table.add_column("Importance", justify="center")
    table.add_column("Content")
    table.add_column("Saved At", style="dim")

    for mem in memories:
        stars = "★" * mem.importance + "☆" * (5 - mem.importance)
        table.add_row(
            str(mem.id),
            mem.category.value,
            f"[yellow]{stars}[/yellow]",
            mem.content,
            mem.created_at[:10],
        )
    return table


def build_action_preview_panel(proposal: ProposedAction) -> Panel:
    """Show exactly what will execute before asking the user to approve."""
    pretty_details = json.dumps(proposal.details, indent=2, ensure_ascii=False)
    body = (
        f"[bold]{proposal.summary}[/bold]\n"
        f"[dim]Action:[/dim] [cyan]{proposal.action_type}[/cyan]\n\n"
        f"{pretty_details}"
    )
    return Panel(
        body,
        title="[bold yellow]Approval Required[/bold yellow]",
        border_style="yellow",
    )


def build_action_logs_table(logs: list[ActionLog]) -> Table:
    table = Table(title="Recent Action & Approval Logs", show_lines=False)
    table.add_column("ID", style="dim", justify="right")
    table.add_column("Action", style="cyan")
    table.add_column("Approval")
    table.add_column("Execution")
    table.add_column("Summary")
    table.add_column("Time", style="dim")

    approval_styles = {
        ApprovalStatus.APPROVED: "green",
        ApprovalStatus.REJECTED: "yellow",
        ApprovalStatus.PENDING: "cyan",
        ApprovalStatus.AUTO: "blue",
    }
    exec_styles = {
        ExecutionStatus.SUCCESSFUL: "green",
        ExecutionStatus.FAILED: "bold red",
        ExecutionStatus.NOT_EXECUTED: "dim",
    }

    for log in logs:
        table.add_row(
            str(log.id),
            log.action_type,
            Text(log.approval_status.value, style=approval_styles[log.approval_status]),
            Text(log.execution_status.value, style=exec_styles[log.execution_status]),
            log.result_summary,
            log.created_at.replace("T", " ")[:19],
        )
    return table


def build_extraction_preview_table(result: ImageExtractionResult) -> Table:
    """Display extracted screenshot items before user approval."""
    table = Table(
        title=f"Extracted Tasks ({result.source_type})",
        show_lines=False,
    )
    table.add_column("#", style="dim", justify="right")
    table.add_column("Title", style="bold")
    table.add_column("Deadline")
    table.add_column("Priority")
    table.add_column("Category", style="magenta")
    table.add_column("Conf.", justify="right")
    table.add_column("Flag")

    for idx, item in enumerate(result.items, start=1):
        if item.deadline:
            dl = f"{item.deadline} [{item.due_date_source.value if item.due_date_source else 'extracted'}]"
        elif item.raw_deadline_text:
            dl = f"[yellow]Unresolved: {item.raw_deadline_text}[/yellow]"
        else:
            dl = "[dim]None[/dim]"

        flag = "[yellow]Review[/yellow]" if item.uncertain else "[green]Clear[/green]"
        table.add_row(
            str(idx),
            item.title,
            dl,
            Text(item.priority.value.upper(), style=_PRIORITY_STYLE[item.priority]),
            item.category.value,
            f"{int(round(item.confidence * 100))}%",
            flag,
        )
    return table


def build_research_panel(report: ResearchReport) -> Panel:
    """Render a grounded research report preserving exact Tavily source URLs."""
    lines = [f"[bold]Executive Summary[/bold]\n{report.executive_summary}"]

    if report.key_findings:
        lines.append("\n[bold]Key Findings[/bold]")
        for finding in report.key_findings:
            lines.append(f"• {finding}")

    if report.relevant_dates:
        lines.append("\n[bold]Relevant Dates[/bold]")
        for dt in report.relevant_dates:
            lines.append(f"• {dt}")

    if report.suggested_next_steps:
        lines.append("\n[bold]Suggested Next Steps[/bold] [dim](AI suggestion)[/dim]")
        for step in report.suggested_next_steps:
            lines.append(f"• {step}")

    lines.append("\n[bold]Sources (Tavily Search)[/bold]")
    if not report.sources:
        lines.append("• (none returned)")
    else:
        for idx, src in enumerate(report.sources, start=1):
            date_tag = f" [dim]({src.published_date})[/dim]" if src.published_date else ""
            lines.append(f"{idx}. [cyan]{src.title}[/cyan]{date_tag}\n   [dim]{src.url}[/dim]")

    if report.synthesized_by_model and report.model:
        subtitle = f"Tavily Search + {report.model} · Nebius Token Factory"
    else:
        subtitle = "Tavily Search (live sources; synthesis off)"

    return Panel(
        "\n".join(lines),
        title=f"[bold green]Research: {report.query}[/bold green]",
        subtitle=f"[dim]{subtitle}[/dim]",
        border_style="green",
    )


def build_daily_brief_panel(brief: DailyBrief) -> Panel:
    """Render the Daily Intelligence Briefing panel strictly from saved state."""
    lines = [f"[bold cyan]DAILY BRIEFING — {brief.date}[/bold cyan]"]

    def _add_section(heading: str, items: list[Task], style: str) -> None:
        if not items:
            return
        lines.append(f"\n[{style}]{heading}[/{style}]")
        for idx, task in enumerate(items, start=1):
            due_part = f" | Due: {task.due_date}" if task.due_date else ""
            lines.append(
                f"{idx}. [bold]{task.title}[/bold] "
                f"[dim](Priority: {task.priority.value.title()}{due_part})[/dim]"
            )

    _add_section("OVERDUE", brief.overdue, "bold red")
    _add_section("DUE TODAY", brief.due_today, "bold cyan")
    _add_section("UPCOMING (NEXT 7 DAYS)", brief.upcoming, "bold yellow")
    _add_section("ACTIVE — NO DEADLINE", brief.no_deadline[:5], "dim")
    _add_section("RECENTLY COMPLETED", brief.completed[:5], "green")

    if brief.relevant_memories:
        lines.append("\n[bold magenta]RELEVANT CONTEXT[/bold magenta]")
        for mem in brief.relevant_memories:
            lines.append(f"• {mem}")

    lines.append(f"\n[bold]JENIE'S SUGGESTION[/bold]\n{brief.suggestion}")

    subtitle = (
        f"Grounded in SQLite · Enhanced by {brief.model}"
        if brief.ai_enhanced and brief.model
        else "Grounded in SQLite"
    )
    return Panel(
        "\n".join(lines),
        title="[bold green]Good Day — Your Daily Briefing[/bold green]",
        subtitle=f"[dim]{subtitle}[/dim]",
        border_style="cyan",
    )
