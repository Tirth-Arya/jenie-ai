"""Typer + Rich command-line interface for Jenie."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from jenie import __phase__, __version__
from jenie.agent.context_builder import ContextBuilder
from jenie.agent.orchestrator import AgentOrchestrator
from jenie.config import Settings, load_settings
from jenie.llm.multimodal import ImagePrepError, generate_sample_screenshot
from jenie.llm.nebius_client import NebiusClient, NebiusClientError
from jenie.memory.database import Database
from jenie.memory.models import (
    DueDateSource,
    ExecutionStatus,
    MemoryCategory,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
)
from jenie.memory.repository import MemoryRepository
from jenie.services.approval_service import ApprovalService, ConfirmCallback, ProposedAction
from jenie.services.memory_service import MemoryService
from jenie.services.research_service import ResearchService
from jenie.services.task_service import TaskService
from jenie.tools.daily_brief import DailyBriefTool
from jenie.tools.image_analysis import ImageAnalysisError, ImageAnalysisTool
from jenie.tools.task_tools import build_default_registry
from jenie.tools.web_search import TavilySearchTool, WebSearchError
from jenie.utils.formatting import (
    build_action_logs_table,
    build_action_preview_panel,
    build_daily_brief_panel,
    build_extraction_preview_table,
    build_memories_table,
    build_research_panel,
    build_task_summary_panel,
    build_tasks_table,
)
from jenie.utils.logging import configure_logging

app = typer.Typer(
    name="jenie",
    help="Jenie — Context-to-Action Personal AI Agent (Nebius Token Factory + NVIDIA Nemotron 3.5 Super VL + Tavily).",
    no_args_is_help=False,
)
task_app = typer.Typer(help="Create, update, complete, and delete tasks (with approval).")
memory_app = typer.Typer(help="Save, list, search, and delete persistent memories.")
app.add_typer(task_app, name="task")
app.add_typer(memory_app, name="memory")

console = Console()


def _bootstrap() -> Settings:
    settings = load_settings()
    settings.ensure_directories()
    configure_logging(settings.log_level, settings.secrets_to_redact())
    return settings


def _build_services(
    settings: Settings,
) -> tuple[MemoryRepository, MemoryService, TaskService, ApprovalService]:
    db = Database(settings.database_path)
    db.initialize()
    repo = MemoryRepository(db)
    memory_service = MemoryService(repo)
    task_service = TaskService(repo)
    approval_service = ApprovalService(repo, task_service)
    return repo, memory_service, task_service, approval_service


def _optional_nebius_client(settings: Settings) -> NebiusClient | None:
    if not settings.is_nebius_configured():
        return None
    try:
        return NebiusClient(settings)
    except NebiusClientError:
        return None


def _make_confirm_callback(auto_yes: bool = False) -> ConfirmCallback:
    def _confirm(proposal: ProposedAction) -> bool:
        console.print(build_action_preview_panel(proposal))
        if auto_yes:
            console.print("[dim]Auto-approved via --yes flag.[/dim]")
            return True
        return typer.confirm("Approve and execute this action?", default=False)

    return _confirm


def _render_banner(model: str) -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]Jenie[/bold cyan] [dim]v{__version__}[/dim] — Context-to-Action Personal AI Agent\n"
            f"[dim]{__phase__}[/dim]\n"
            f"[dim]Model:[/dim] [green]{model}[/green] [dim]via Nebius Token Factory[/dim]",
            border_style="cyan",
        )
    )


def _render_response(content: str, badge: str) -> None:
    console.print(
        Panel(
            Markdown(content or "_(empty response)_"),
            title="[bold green]Jenie[/bold green]",
            subtitle=f"[dim]{badge}[/dim]",
            border_style="green",
        )
    )


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Start Jenie's interactive agent session when run without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return

    settings = _bootstrap()
    _, memory_service, task_service, approval_service = _build_services(settings)
    _render_banner(settings.nebius_model)

    issues = settings.validate_for_nebius()
    if issues:
        console.print("[yellow]Setup needed before interactive AI chat:[/yellow]")
        for issue in issues:
            console.print(f"  • {issue}")
        console.print(
            "\nAdd your keys to [bold].env[/bold] and run [bold]python -m jenie check --live[/bold].\n"
            "[dim]Local commands already work: today | tasks | task add | memory | logs | generate-sample[/dim]"
        )
        raise typer.Exit(code=1)

    try:
        nebius_client = NebiusClient(settings)
    except NebiusClientError as exc:
        console.print(f"[bold red]Config error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    search_tool = TavilySearchTool(settings) if settings.is_tavily_configured() else None
    research_service = ResearchService(search_tool, nebius_client) if search_tool else None
    image_tool = ImageAnalysisTool(nebius_client)
    brief_tool = DailyBriefTool(task_service, memory_service, nebius_client)
    registry = build_default_registry(
        task_service=task_service,
        memory_service=memory_service,
        approval_service=approval_service,
        daily_brief_tool=brief_tool,
        confirm_fn=_make_confirm_callback(False),
        research_service=research_service,
        image_analysis_tool=image_tool,
    )
    orchestrator = AgentOrchestrator(
        nebius_client=nebius_client,
        context_builder=ContextBuilder(task_service, memory_service),
        memory_service=memory_service,
        tool_registry=registry,
    )

    console.print(
        "[dim]Commands: /today, /tasks, /tools, /clear, /exit[/dim]\n"
    )
    history: list[dict[str, str]] = []

    while True:
        try:
            user_input = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        if cmd == "/clear":
            history.clear()
            console.print("[dim]Conversation buffer cleared (saved SQLite tasks/memories kept).[/dim]")
            continue
        if cmd == "/tools":
            console.print(f"[cyan]Registered tools:[/cyan] {', '.join(registry.names())}")
            continue
        if cmd == "/tasks":
            items = task_service.list_tasks(include_completed=False)
            console.print(build_tasks_table(items, title="Active Tasks") if items else "[dim]No active tasks.[/dim]")
            continue
        if cmd == "/today":
            brief = brief_tool.generate(use_ai=True)
            console.print(build_daily_brief_panel(brief))
            continue

        try:
            with console.status("[cyan]Jenie is reasoning via Nemotron on Nebius...[/cyan]"):
                result = orchestrator.run_turn(user_input, history=history)
        except NebiusClientError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            continue

        parts = [f"{result.model or settings.nebius_model}", f"{result.latency_ms / 1000:.2f}s"]
        if result.total_tokens:
            parts.append(f"{result.total_tokens} tok")
        if result.tools_used:
            parts.append(f"tools: {', '.join(result.tools_used)}")
        _render_response(result.content, " · ".join(parts))

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result.content})


# ------------------------------------------------------------------
# Core commands
# ------------------------------------------------------------------
@app.command()
def ask(
    prompt: str = typer.Argument(..., help="Prompt to send to Nemotron via Nebius Token Factory."),
    temperature: float = typer.Option(0.2, "--temperature", "-t", min=0.0, max=2.0),
    max_tokens: int = typer.Option(1024, "--max-tokens", "-m", min=1, max=8192),
) -> None:
    """Send a single prompt to Nemotron 3.5 Super VL on Nebius Token Factory."""
    settings = _bootstrap()
    try:
        client = NebiusClient(settings)
        with console.status("[cyan]Calling Nebius Token Factory...[/cyan]"):
            reply = client.ask(prompt, temperature=temperature, max_tokens=max_tokens)
    except NebiusClientError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    _render_response(reply.content, reply.provenance_badge())


@app.command()
def check(
    live: bool = typer.Option(
        False,
        "--live",
        help="Send a lightweight live test request to Nebius Token Factory.",
    ),
) -> None:
    """Validate local environment, configuration, and optional live Nebius connectivity."""
    settings = _bootstrap()
    _build_services(settings)

    table = Table(title=f"Jenie Environment Check (v{__version__})", show_lines=False)
    table.add_column("Setting", style="cyan")
    table.add_column("Value")
    table.add_column("Status", style="bold")

    py_ok = sys.version_info >= (3, 11)
    table.add_row(
        "Python",
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "[green]OK[/green]" if py_ok else "[red]NEED 3.11+[/red]",
    )
    table.add_row(
        "NEBIUS_BASE_URL",
        settings.nebius_base_url,
        "[green]OK[/green]" if settings.nebius_base_url.startswith("https://") else "[yellow]CHECK[/yellow]",
    )
    table.add_row("NEBIUS_MODEL", settings.nebius_model, "[green]OK[/green]")
    table.add_row(
        "NEBIUS_API_KEY",
        settings.masked_nebius_key,
        "[green]SET[/green]" if settings.is_nebius_configured() else "[yellow]WAITING[/yellow]",
    )
    table.add_row(
        "TAVILY_API_KEY",
        settings.masked_tavily_key,
        "[green]SET[/green]" if settings.is_tavily_configured() else "[yellow]WAITING[/yellow]",
    )
    table.add_row("DATABASE_PATH", str(settings.database_path), "[green]DB OK[/green]")
    table.add_row("UPLOAD_PATH", str(settings.upload_path), "[green]DIR OK[/green]")

    console.print(table)

    issues = settings.validate_for_nebius()
    if issues and live:
        console.print("\n[bold red]Cannot run --live check:[/bold red]")
        for issue in issues:
            console.print(f"  • {issue}")
        raise typer.Exit(code=1)

    if live:
        try:
            client = NebiusClient(settings)
            with console.status("[cyan]Pinging Nebius Token Factory...[/cyan]"):
                reply = client.ping()
        except NebiusClientError as exc:
            console.print(f"\n[bold red]Live check FAILED:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

        console.print(
            f"\n[bold green]Live check PASSED:[/bold green] "
            f"reply={reply.content!r} ({reply.provenance_badge()})"
        )


@app.command()
def version() -> None:
    """Print Jenie version and current build phase."""
    console.print(f"Jenie v{__version__} — {__phase__}")


@app.command()
def serve(
    port: int = typer.Option(8420, "--port", "-p", min=1024, max=65535),
) -> None:
    """Start Jenie's local-only FastAPI server (http://127.0.0.1:<port>)."""
    from jenie.api.server import run_server

    console.print(
        f"[bold magenta]Starting Jenie API[/bold magenta] at [cyan]http://127.0.0.1:{port}[/cyan] "
        "[dim](Ctrl+C to stop)[/dim]"
    )
    run_server(host="127.0.0.1", port=port)


@app.command("app")
def launch_app(
    port: int = typer.Option(8420, "--port", "-p", min=1024, max=65535),
    no_open: bool = typer.Option(
        False,
        "--no-open",
        help="Start the local app server without auto-opening a window.",
    ),
) -> None:
    """Launch Jenie's dark-purple Desktop GUI app locally on 127.0.0.1."""
    from jenie.ui.launcher import find_available_port, launch_desktop_app

    chosen = find_available_port(port)
    console.print(
        Panel.fit(
            f"[bold magenta]Jenie Desktop App[/bold magenta] [dim]v{__version__}[/dim]\n"
            f"[dim]Local URL:[/dim] [cyan]http://127.0.0.1:{chosen}[/cyan]\n"
            "[dim]Bound strictly to 127.0.0.1 · Press Ctrl+C to stop[/dim]",
            border_style="magenta",
        )
    )
    launch_desktop_app(port=chosen, open_window=not no_open)


# ------------------------------------------------------------------
# Flagship workflows: Screenshot-to-Action, Tavily Search, Daily Brief
# ------------------------------------------------------------------
@app.command("analyze-image")
def analyze_image(
    image_path: str = typer.Argument(..., help="Path to a screenshot (.png, .jpg, .jpeg, .webp)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve all extracted tasks without prompting."),
    propose: bool = typer.Option(
        True,
        "--propose/--extract-only",
        help="Propose saving extracted tasks through the approval workflow.",
    ),
) -> None:
    """Analyze a screenshot with Nemotron 3.5 Super VL and propose structured tasks."""
    settings = _bootstrap()
    _, _, _, approval = _build_services(settings)

    try:
        client = NebiusClient(settings)
        tool = ImageAnalysisTool(client)
        with console.status("[cyan]Analyzing image with Nemotron 3.5 Super VL on Nebius...[/cyan]"):
            result = tool.analyze(image_path)
    except (NebiusClientError, ImagePrepError, ImageAnalysisError) as exc:
        console.print(f"[bold red]Image analysis failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    badge_parts = [result.model or settings.nebius_model, "Nebius Token Factory"]
    if result.latency_ms is not None:
        badge_parts.append(f"{result.latency_ms / 1000:.2f}s")

    console.print(
        Panel(
            result.summary or "(no summary returned)",
            title=f"[bold green]Visual Analysis — {result.source_type}[/bold green]",
            subtitle=f"[dim]{' · '.join(badge_parts)}[/dim]",
            border_style="green",
        )
    )

    if result.missing_or_uncertain:
        console.print("[yellow]Uncertain / missing details:[/yellow]")
        for note in result.missing_or_uncertain:
            console.print(f"  • {note}")

    if not result.items:
        console.print("[dim]No actionable tasks found in this image.[/dim]")
        return

    console.print(build_extraction_preview_table(result))

    if not propose:
        return

    confirm_cb = _make_confirm_callback(yes)
    for item in result.items:
        payload = item.to_task_create(source_hash=result.source_hash)
        outcome = approval.propose_create_task(payload, confirm_fn=confirm_cb)
        style = "green" if outcome.execution_status == ExecutionStatus.SUCCESSFUL else "yellow"
        console.print(f"[{style}]{outcome.message}[/{style}] [dim](log #{outcome.log_id})[/dim]")


@app.command()
def search(
    query: str = typer.Argument(..., help="Topic to research via Tavily Search."),
    max_results: int = typer.Option(5, "--max-results", "-n", min=1, max=10),
    depth: str = typer.Option("basic", "--depth", help="Tavily search depth: basic or advanced."),
    synthesize: bool = typer.Option(
        True,
        "--synthesize/--raw",
        help="Synthesize search results with Nemotron when NEBIUS_API_KEY is configured.",
    ),
) -> None:
    """Run live web research using Tavily Search and display cited results."""
    settings = _bootstrap()
    search_tool = TavilySearchTool(settings)
    nebius_client = _optional_nebius_client(settings) if synthesize else None
    service = ResearchService(search_tool, nebius_client=nebius_client)

    try:
        with console.status("[cyan]Searching the live web with Tavily...[/cyan]"):
            report = service.research(
                query,
                max_results=max_results,
                search_depth=depth,
                synthesize=synthesize,
            )
    except WebSearchError as exc:
        console.print(f"[bold red]Search failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(build_research_panel(report))


@app.command()
def today(
    upcoming_days: int = typer.Option(7, "--days", "-d", min=1, max=30),
    ai: bool = typer.Option(
        True,
        "--ai/--offline",
        help="Enhance suggestion phrasing with Nemotron when NEBIUS_API_KEY is configured.",
    ),
) -> None:
    """Generate your Daily Intelligence Briefing from saved SQLite tasks and memories."""
    settings = _bootstrap()
    _, memory_service, task_service, _ = _build_services(settings)
    nebius_client = _optional_nebius_client(settings) if ai else None
    brief_tool = DailyBriefTool(task_service, memory_service, nebius_client=nebius_client)

    with console.status("[cyan]Building your daily briefing...[/cyan]"):
        brief = brief_tool.generate(upcoming_days=upcoming_days, use_ai=ai)
    console.print(build_daily_brief_panel(brief))


@app.command("generate-sample")
def generate_sample(
    output: str = typer.Option(
        "data/uploads/sample_assignments.png",
        "--output",
        "-o",
        help="Where to save the synthetic sample screenshot.",
    ),
    variant: str = typer.Option(
        "assignments",
        "--variant",
        help="Sample type: assignments or unrelated.",
    ),
) -> None:
    """Generate a synthetic test screenshot locally (no personal images needed)."""
    path = generate_sample_screenshot(Path(output), variant=variant)
    console.print(f"[green]Generated sample screenshot:[/green] {path}")


@app.command("export-ics")
def export_ics(
    output: str = typer.Option(
        "data/jenie-tasks.ics",
        "--output",
        "-o",
        help="Destination path for the iCalendar (.ics) file.",
    ),
    include_completed: bool = typer.Option(False, "--include-completed"),
) -> None:
    """Export tasks with deadlines as an RFC 5545 `.ics` calendar file."""
    from jenie.utils.calendar_export import export_tasks_to_ics

    settings = _bootstrap()
    _, _, task_service, _ = _build_services(settings)
    items = task_service.list_tasks(include_completed=include_completed)
    ics_text, count = export_tasks_to_ics(items, include_completed=include_completed)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ics_text, encoding="utf-8")
    console.print(f"[green]Exported {count} dated task(s) to:[/green] {out}")


# ------------------------------------------------------------------
# Task commands (local SQLite + Approval gate)
# ------------------------------------------------------------------
@app.command()
def tasks(
    status: TaskStatus | None = typer.Option(None, "--status", "-s", help="Filter by status."),
    category: TaskCategory | None = typer.Option(None, "--category", "-c", help="Filter by category."),
    priority: TaskPriority | None = typer.Option(None, "--priority", "-p", help="Filter by priority."),
    include_completed: bool = typer.Option(
        True,
        "--all/--active",
        help="Show all tasks or only active (non-completed) tasks.",
    ),
    summary: bool = typer.Option(True, "--summary/--no-summary", help="Show summary bar."),
) -> None:
    """Display saved tasks in a Rich table."""
    settings = _bootstrap()
    _, _, task_service, _ = _build_services(settings)
    items = task_service.list_tasks(
        status=status,
        category=category,
        priority=priority,
        include_completed=include_completed,
    )

    if summary:
        console.print(build_task_summary_panel(task_service.summarize()))
    if not items:
        console.print("[dim]No matching tasks saved yet. Add one with: python -m jenie task add \"...\"[/dim]")
        return
    console.print(build_tasks_table(items))


@task_app.command("add")
def task_add(
    title: str = typer.Argument(..., help="Short task title."),
    description: str = typer.Option("", "--desc", "-d", help="Additional details."),
    priority: TaskPriority = typer.Option(TaskPriority.MEDIUM, "--priority", "-p"),
    due: str | None = typer.Option(None, "--due", help="ISO deadline YYYY-MM-DD."),
    category: TaskCategory = typer.Option(TaskCategory.OTHER, "--category", "-c"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation."),
) -> None:
    """Propose and save a new task after approval."""
    settings = _bootstrap()
    _, _, _, approval = _build_services(settings)

    try:
        payload = TaskCreate(
            title=title,
            description=description,
            priority=priority,
            due_date=due,
            due_date_source=DueDateSource.USER if due else None,
            category=category,
            source=TaskSource.USER_INPUT,
        )
    except ValidationError as exc:
        console.print(f"[bold red]Invalid task input:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    result = approval.propose_create_task(payload, confirm_fn=_make_confirm_callback(yes))
    style = "green" if result.execution_status == ExecutionStatus.SUCCESSFUL else "yellow"
    console.print(f"[{style}]{result.message}[/{style}] [dim](log #{result.log_id})[/dim]")


@task_app.command("complete")
def task_complete(
    task_id: int = typer.Argument(..., help="ID of the task to mark completed."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation."),
) -> None:
    """Mark a task as completed after approval."""
    settings = _bootstrap()
    _, _, _, approval = _build_services(settings)
    result = approval.propose_complete_task(task_id, confirm_fn=_make_confirm_callback(yes))
    style = "green" if result.execution_status == ExecutionStatus.SUCCESSFUL else "red"
    if result.execution_status == ExecutionStatus.NOT_EXECUTED:
        style = "yellow"
    console.print(f"[{style}]{result.message}[/{style}] [dim](log #{result.log_id})[/dim]")


@task_app.command("update")
def task_update(
    task_id: int = typer.Argument(..., help="ID of the task to update."),
    title: str | None = typer.Option(None, "--title"),
    description: str | None = typer.Option(None, "--desc", "-d"),
    priority: TaskPriority | None = typer.Option(None, "--priority", "-p"),
    due: str | None = typer.Option(None, "--due", help="ISO deadline YYYY-MM-DD."),
    clear_due: bool = typer.Option(False, "--clear-due", help="Remove existing deadline."),
    category: TaskCategory | None = typer.Option(None, "--category", "-c"),
    status: TaskStatus | None = typer.Option(None, "--status", "-s"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation."),
) -> None:
    """Update fields on an existing task after approval."""
    settings = _bootstrap()
    _, _, _, approval = _build_services(settings)

    try:
        updates = TaskUpdate(
            title=title,
            description=description,
            priority=priority,
            due_date=due,
            due_date_source=DueDateSource.USER if due else None,
            clear_due_date=clear_due,
            category=category,
            status=status,
        )
    except ValidationError as exc:
        console.print(f"[bold red]Invalid update input:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    result = approval.propose_update_task(
        task_id, updates, confirm_fn=_make_confirm_callback(yes)
    )
    style = "green" if result.execution_status == ExecutionStatus.SUCCESSFUL else "red"
    if result.execution_status == ExecutionStatus.NOT_EXECUTED:
        style = "yellow"
    console.print(f"[{style}]{result.message}[/{style}] [dim](log #{result.log_id})[/dim]")


@task_app.command("delete")
def task_delete(
    task_id: int = typer.Argument(..., help="ID of the task to delete."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation."),
) -> None:
    """Delete a task permanently after approval."""
    settings = _bootstrap()
    _, _, _, approval = _build_services(settings)
    result = approval.propose_delete_task(task_id, confirm_fn=_make_confirm_callback(yes))
    style = "green" if result.execution_status == ExecutionStatus.SUCCESSFUL else "red"
    if result.execution_status == ExecutionStatus.NOT_EXECUTED:
        style = "yellow"
    console.print(f"[{style}]{result.message}[/{style}] [dim](log #{result.log_id})[/dim]")


# ------------------------------------------------------------------
# Memory commands
# ------------------------------------------------------------------
@memory_app.command("list")
def memory_list(
    category: MemoryCategory | None = typer.Option(None, "--category", "-c"),
) -> None:
    """List saved selective memories."""
    settings = _bootstrap()
    _, memory_service, _, _ = _build_services(settings)
    items = memory_service.list_memories(category=category)
    if not items:
        console.print("[dim]No saved memories yet.[/dim]")
        return
    console.print(build_memories_table(items))


@memory_app.command("add")
def memory_add(
    content: str = typer.Argument(..., help="Useful context or preference to remember."),
    category: MemoryCategory = typer.Option(MemoryCategory.GENERAL, "--category", "-c"),
    importance: int = typer.Option(3, "--importance", "-i", min=1, max=5),
) -> None:
    """Save a selective persistent memory (auto-skips duplicates)."""
    settings = _bootstrap()
    _, memory_service, _, _ = _build_services(settings)
    mem, created = memory_service.remember(content, category=category, importance=importance)
    if created:
        console.print(f"[green]Saved memory #{mem.id}[/green] ({mem.category.value}, importance {mem.importance})")
    else:
        console.print(f"[yellow]Memory already exists (#{mem.id}) — skipped duplicate.[/yellow]")


@memory_app.command("search")
def memory_search(
    query: str = typer.Argument(..., help="Topic to recall relevant memories for."),
    limit: int = typer.Option(5, "--limit", "-l", min=1, max=20),
) -> None:
    """Search saved memories ranked by relevance, importance, and recency."""
    settings = _bootstrap()
    _, memory_service, _, _ = _build_services(settings)
    items = memory_service.recall(query, limit=limit, require_match=True)
    if not items:
        console.print(f"[dim]No saved memories matched {query!r}.[/dim]")
        return
    console.print(build_memories_table(items, title=f"Memories matching: {query}"))


@memory_app.command("delete")
def memory_delete(
    memory_id: int = typer.Argument(..., help="ID of the memory to remove."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation."),
) -> None:
    """Delete a saved memory after confirmation."""
    settings = _bootstrap()
    _, memory_service, _, _ = _build_services(settings)
    if not yes and not typer.confirm(f"Delete memory #{memory_id}?", default=False):
        console.print("[yellow]Cancelled.[/yellow]")
        return
    if memory_service.forget(memory_id):
        console.print(f"[green]Deleted memory #{memory_id}.[/green]")
    else:
        console.print(f"[red]Memory #{memory_id} not found.[/red]")


# ------------------------------------------------------------------
# Audit logs command
# ------------------------------------------------------------------
@app.command()
def logs(
    limit: int = typer.Option(20, "--limit", "-l", min=1, max=200),
) -> None:
    """Display recent approval and execution audit logs."""
    settings = _bootstrap()
    _, _, _, approval = _build_services(settings)
    items = approval.recent_logs(limit=limit)
    if not items:
        console.print("[dim]No action logs recorded yet.[/dim]")
        return
    console.print(build_action_logs_table(items))
