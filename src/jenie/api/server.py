"""Localhost-only Uvicorn runner for Jenie's API / Desktop GUI."""

from __future__ import annotations

import uvicorn

from jenie.api.app import create_app


def run_server(*, host: str = "127.0.0.1", port: int = 8420) -> None:
    """Serve Jenie locally on 127.0.0.1 only (never exposed to public interfaces)."""
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("For safety, Jenie only binds to 127.0.0.1 or localhost.")
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="info")
