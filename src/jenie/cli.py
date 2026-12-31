"""Typer + Rich command-line interface for Jenie (Phase 1)."""

from __future__ import annotations

import sys

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from jenie import __phase__, __version__
from jenie.config import load_settings
from jenie.llm.nebius_client import NebiusClient, NebiusClientError
from jenie.utils.logging import configure_logging

app = typer.Typer(
    name="jenie",
    help="Jenie — Context-to-Action Personal AI Agent (Nebius Token Factory + NVIDIA Nemotron 3.5 Super VL).",
    no_args_is_help=False,
)
console = Console()


def _bootstrap():
    settings = load_settings()
    settings.ensure_directories()
    configure_logging(settings.log_level, settings.secrets_to_redact())
    return settings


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
    """Start Jenie's interactive Phase 1 chat session when run without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return

    settings = _bootstrap()
    _render_banner(settings.nebius_model)

    issues = settings.validate_for_nebius()
    if issues:
        console.print("[yellow]Setup needed before chatting:[/yellow]")
        for issue in issues:
            console.print(f"  • {issue}")
        console.print(
            "\nCopy [bold].env.example[/bold] to [bold].env[/bold], add your Nebius key, "
            "then run [bold]python -m jenie check --live[/bold]."
        )
        raise typer.Exit(code=1)

    try:
        client = NebiusClient(settings)
    except NebiusClientError as exc:
        console.print(f"[bold red]Config error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print("[dim]Type your message and press Enter. Commands: /clear, /exit[/dim]\n")
    history: list[dict[str, str]] = []

    while True:
        try:
            user_input = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        if user_input.lower() == "/clear":
            history.clear()
            console.print("[dim]Conversation cleared.[/dim]")
            continue

        try:
            with console.status("[cyan]Thinking via Nemotron on Nebius...[/cyan]"):
                reply = client.ask(user_input, history=history)
        except NebiusClientError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            continue

        _render_response(reply.content, reply.provenance_badge())
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply.content})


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
        "[green]SET[/green]" if settings.is_nebius_configured() else "[yellow]MISSING[/yellow]",
    )
    table.add_row(
        "TAVILY_API_KEY",
        settings.masked_tavily_key,
        "[green]SET[/green]" if settings.is_tavily_configured() else "[dim]PHASE 6[/dim]",
    )
    table.add_row("DATABASE_PATH", str(settings.database_path), "[green]DIR OK[/green]")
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
    elif issues:
        console.print(
            "\n[yellow]Next step:[/yellow] Copy [bold].env.example[/bold] to [bold].env[/bold], "
            "add your keys, and run [bold]python -m jenie check --live[/bold]."
        )


@app.command()
def version() -> None:
    """Print Jenie version and current build phase."""
    console.print(f"Jenie v{__version__} — {__phase__}")
