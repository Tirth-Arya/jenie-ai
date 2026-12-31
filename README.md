# Jenie

**Your Context-to-Action Personal AI Agent** — turn scattered screenshots, notes, documents, and web research into structured, actionable plans.

Built for the **Nebius AI Builder Hackathon** using **NVIDIA Nemotron 3.5 Super VL** via **Nebius Token Factory** and live web research via **Tavily Search**.

> **Status:** Phase 1 complete (Foundation & Nebius Token Factory Connection). Features are being built and verified phase by phase.

---

## Centrepiece Workflow

```text
Screenshot → Nemotron 3.5 Super VL (Nebius) → Structured Extraction + Dedup
           → User Approval Gate → SQLite Memory & Tasks
           → Tavily Live Research & Daily Intelligence Briefing
```

## Phase Roadmap

- [x] **Phase 1 — Foundation & Nebius Connection:** Project setup, typed `.env` config, secret-safe logging, direct Nebius Token Factory client with retries & provenance metadata, Rich/Typer CLI, unit tests.
- [ ] **Phase 2 — Agent Core:** Orchestrator, system prompts, Pydantic schemas, fixed tool registry, controlled tool-calling loop.
- [ ] **Phase 3 — Visual Intelligence:** Multimodal screenshot-to-task extraction with Pillow validation/resizing and `due_date_source` / confidence tracking.
- [ ] **Phase 4 — Persistent Memory:** SQLite database, conversations, selective memories, context retrieval.
- [ ] **Phase 5 — Task Management & Approval:** CRUD, duplicate prevention (`source_hash`), human-in-the-loop approval workflow.
- [ ] **Phase 6 — Tavily Research:** Live web research with preserved source titles & URLs.
- [ ] **Phase 7 — Daily Intelligence Briefing:** Prioritised daily plan grounded in saved tasks and deadlines.
- [ ] **Phase 8 — Polish & Hackathon Submission:** Sample fixtures, clean-install check, architecture/demo docs, video.

---

## Setup

### 1. Create a virtual environment (Python 3.11+)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies (editable mode)

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

*(Dependencies are also listed in `requirements.txt`.)*

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your keys:

```powershell
Copy-Item .env.example .env
```

Never commit `.env` to GitHub.

### 4. Verify your setup

```powershell
python -m jenie check
python -m jenie check --live
```

### 5. Run Jenie (Phase 1)

```powershell
python -m jenie ask "Help me organise my tasks for today."
python -m jenie
```

### 6. Run tests

```powershell
pytest
```

---

## License

MIT — see [LICENSE](LICENSE).
