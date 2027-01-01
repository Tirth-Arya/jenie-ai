"""Standalone desktop window launcher for Jenie GUI."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from jenie.api.app import create_app


def find_available_port(preferred: int = 8420, host: str = "127.0.0.1") -> int:
    """Return `preferred` if free, otherwise ask the OS for an open local port."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred


def _find_chromium_browser() -> str | None:
    """Locate Edge or Chrome on Windows/macOS/Linux for native --app window mode."""
    candidates: list[str] = [
        shutil.which("msedge") or "",
        shutil.which("chrome") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    if os.name == "nt":
        prog_files = [
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_paths = [
            Path("Microsoft/Edge/Application/msedge.exe"),
            Path("Google/Chrome/Application/chrome.exe"),
        ]
        for root in prog_files:
            if not root:
                continue
            for rel in rel_paths:
                full = Path(root) / rel
                if full.exists():
                    candidates.append(str(full))

    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def open_desktop_window(url: str) -> str:
    """Open Jenie in a frameless standalone app window (falls back to default browser)."""
    browser = _find_chromium_browser()
    if browser:
        try:
            subprocess.Popen(
                [browser, f"--app={url}", "--window-size=1280,820"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"app-window ({Path(browser).name})"
        except OSError:
            pass
    webbrowser.open(url)
    return "default-browser"


def _wait_until_ready(health_url: str, timeout_seconds: float = 10.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with opener.open(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def launch_desktop_app(*, port: int = 8420, open_window: bool = True) -> None:
    """Start Jenie's local FastAPI server on 127.0.0.1 and open the Desktop GUI."""
    host = "127.0.0.1"
    chosen_port = find_available_port(port, host=host)
    url = f"http://{host}:{chosen_port}"
    health_url = f"{url}/api/health"

    app = create_app()
    config = uvicorn.Config(app, host=host, port=chosen_port, log_level="warning")
    server = uvicorn.Server(config)

    if open_window:
        def _open_when_ready() -> None:
            if _wait_until_ready(health_url):
                open_desktop_window(url)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    server.run()
