# Jenie

**Your Context-to-Action Personal AI Agent** — turn scattered screenshots, notes, documents, and live web research into structured, user-approved plans backed by persistent SQLite memory.

Built for the **Nebius AI Builder Hackathon** using **NVIDIA Nemotron 3.5 Super VL** directly via **Nebius Token Factory** and live web search via **Tavily**.

---

## Centrepiece Workflow

```text
Screenshot → Nemotron 3.5 Super VL (Nebius) → Structured Extraction + Dedup
           → Fail-Closed Approval Gate → SQLite Memory & Tasks
           → Tavily Live Research & Daily Intelligence Briefing
```

## Status

All core modules, services, CLI workflows, offline tests (**39/39 passing**), and live runtime checks against **Nebius Token Factory (`nvidia/Nemotron-3.5-Super-VL`)** and **Tavily Search** are complete and verified.

- [x] **Phase 1 — Foundation & Nebius Connection:** Typed `.env` config, secret masking/redaction, direct Nebius Token Factory OpenAI-SDK client with retries & provenance metadata. Live ping verified (`JENIE_OK`).
- [x] **Phase 2 — Agent Core:** Grounded prompts, `ContextBuilder`, fixed allowlist `ToolRegistry` (no shell/raw SQL), controlled `AgentOrchestrator` loop. Live tool calling verified (`get_tasks`).
- [x] **Phase 3 — Visual Intelligence:** Pillow validation/resizing, SHA-256 `source_hash`, synthetic sample screenshot generator, `ImageAnalysisTool` with Pydantic validation & uncertainty flagging. Live extraction verified on both assignment and unrelated images.
- [x] **Phase 4 — Persistent Memory:** SQLite DB (`conversations`, `tasks`, `memories`, `action_logs`), parameterised SQL only, selective memory dedup & keyword/importance/recency retrieval.
- [x] **Phase 5 — Task Management & Approval Gate:** `TaskService` (duplicate detection + daily buckets), fail-closed `ApprovalService`, Rich tables & preview panels.
- [x] **Phase 6 — Tavily Research:** `TavilySearchTool` + `ResearchService` preserving exact source titles & URLs with live Nemotron synthesis verified.
- [x] **Phase 7 — Daily Intelligence Briefing:** `DailyBriefTool` grounded in real SQLite tasks and memories with live AI phrasing verified.
- [x] **Phase 8 — Submission Polish (Code Complete):** Tested dependency versions pinned in `requirements.txt`, architecture & 2m 40s demo script included, clean GitHub history pushed. *(Manual final steps: record <3 min YouTube demo following `docs/demo_script.md` and submit on Devpost.)*

---

## Setup

### 1. Create a virtual environment (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 3. Configure `.env` (local only — never commit!)

```powershell
Copy-Item .env.example .env
```

Fill in:
- `NEBIUS_API_KEY` — from Nebius Token Factory
- `TAVILY_API_KEY` — from Tavily (for `search`)

### 4. Verify your environment

```powershell
python -m jenie check
python -m jenie check --live
```

---

## Commands

```powershell
# Interactive AI agent chat (uses Nemotron + SQLite context + approved tools)
python -m jenie

# Single prompt
python -m jenie ask "Help me organise my tasks for today."

# Generate a clean synthetic test screenshot (no personal data needed)
python -m jenie generate-sample --output data/uploads/sample_assignments.png

# Flagship workflow: screenshot → structured tasks → approval → SQLite
python -m jenie analyze-image data/uploads/sample_assignments.png

# Live web research with preserved source URLs
python -m jenie search "latest developments in AI agents"

# Daily Intelligence Briefing (works offline too with --offline)
python -m jenie today

# Task & memory management (all task mutations go through ApprovalService)
python -m jenie tasks
python -m jenie task add "Complete DBMS Assignment" --priority high --due 2027-01-05 --category study
python -m jenie task complete 1
python -m jenie memory add "I study Python best in the morning" --category preference --importance 4
python -m jenie memory search "Python"
python -m jenie logs
```

---

## Testing & Docs

```powershell
pytest -v
```

- Architecture details: [docs/architecture.md](docs/architecture.md)
- Hackathon demo script: [docs/demo_script.md](docs/demo_script.md)

---

## License

MIT — see [LICENSE](LICENSE).
