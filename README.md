# Jenie

**Context-to-Action Personal AI Agent** — turn screenshots, PDFs, notes, and live web research into approved tasks, step-by-step action plans, and calendar events backed by persistent SQLite memory.

Built for the **Nebius AI Builder Hackathon** using **NVIDIA Nemotron 3.5 Super VL** directly via **Nebius Token Factory** and live web search via **Tavily**.

---

## Core Workflow

```text
Screenshots / PDFs (drag, browse, or Ctrl+V paste)
   → NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory
   → Strict Pydantic validation + SHA-256 dedup + Deadline Collision alerts
   → Inline Edit & Fail-Closed Approval Gate → SQLite Memory & Tasks
   → 1-Click Tavily + Nemotron Action Plans, Calendar Export (.ics), & Daily Briefing
```

## Key Features

- **Desktop App + Rich CLI:** Launch `python -m jenie app` for a dark plum-rose standalone desktop window (`Home` direct chat, `Capture`, `Tasks`, `Queue`, `Research`, `Ctrl+K` command palette, live `trace` drawer) or use the full Typer + Rich terminal CLI.
- **Multi-Screenshot & PDF Capture:** Drop up to 5 images/PDFs at once or paste screenshots directly from clipboard (`Ctrl+V`). Ambiguous or `TBD` dates are flagged instead of guessed.
- **Inline Edit & Fail-Closed Approval:** Edit any extracted title, date, priority, or category inline before approving. Every approval/rejection is recorded in SQLite `action_logs`.
- **Chained Tavily + Nemotron Action Plans:** One click on any saved task searches the live web with Tavily and synthesizes 3–5 concrete sub-steps, time estimates, and linked references persisted in SQLite (`task_plans`).
- **Deadline Collision Alerts & `.ics` Calendar Export:** Automatically flags same-day collisions and tight 48-hour clusters, and exports dated tasks to standard RFC 5545 `.ics` files for Google Calendar, Outlook, or Apple Calendar.
- **Live Runtime Trace Drawer:** Inspect real runtime steps, model IDs, latencies, token counts, and Tavily source counts during demos without cluttering the interface.

---

## Quick Start

### 1. Clone & create a virtual environment (Python 3.11+)

```powershell
git clone https://github.com/Tirth-Arya/jenie-ai.git
cd jenie-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

*(Pinned tested versions are also in `requirements.txt`.)*

### 3. Configure `.env` (local only — never commit)

```powershell
Copy-Item .env.example .env
```

Set `NEBIUS_API_KEY` (Nebius Token Factory) and `TAVILY_API_KEY` (Tavily Search) inside `.env`.

### 4. Verify connectivity

```powershell
python -m jenie check --live
```

### 5. Launch Jenie Desktop App

```powershell
python -m jenie app
```

*(Keep PowerShell open while using the desktop window; press `Ctrl+C` to stop.)*

---

## CLI Commands

```powershell
python -m jenie app                                         # Launch Desktop GUI on 127.0.0.1
python -m jenie                                             # Interactive terminal agent
python -m jenie analyze-image data/uploads/sample.png       # Screenshot → tasks + approval
python -m jenie generate-sample                             # Generate synthetic demo PNG
python -m jenie today                                       # Grounded daily briefing
python -m jenie tasks                                       # List saved tasks
python -m jenie export-ics                                  # Export dated tasks to .ics
python -m jenie search "Python file handling and OOP"       # Live Tavily + Nemotron report
python -m jenie logs                                        # Approval & execution audit log
```

---

## Security & Reliability

- Direct Nebius Token Factory calls (`https://api.tokenfactory.nebius.com/v1/`) — no third-party LLM routers.
- Localhost-only server binding (`127.0.0.1`), strict local CORS, and standard security headers (`nosniff`, `DENY`, `no-referrer`).
- Fixed allowlist tool registry — no shell execution or arbitrary SQL exposed to the model.
- Parameterised SQLite queries with column allowlists; secret masking in UI and redaction in logs; `.env` ignored by Git.

## Testing & Docs

```powershell
pytest -v
```

- Architecture: [docs/architecture.md](docs/architecture.md)
- Hackathon Demo Script: [docs/demo_script.md](docs/demo_script.md)

## License

MIT — see [LICENSE](LICENSE).
