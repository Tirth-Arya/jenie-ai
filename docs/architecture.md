# Jenie — Architecture Overview

Jenie separates **AI reasoning** (NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory) from **deterministic execution** (Python, Pydantic validation, parameterised SQLite, Tavily SDK, RFC 5545 `.ics` export, and fail-closed human approval).

## System Flow

```mermaid
flowchart TD
    U[User: Desktop App or Rich CLI] --> API[Localhost FastAPI Bridge 127.0.0.1]
    API --> O[Agent Orchestrator & Services]
    O --> C[Context Builder & Collision Detector]
    O --> N[Nebius Token Factory Client]
    C --> DB[(SQLite: tasks, task_plans, memories, conversations, action_logs)]
    N --> M[NVIDIA Nemotron 3.5 Super VL]
    O --> V[Multimodal Vision & PDF Pipeline]
    O --> T[Tavily Live Search]
    T --> P[Chained Action Plan Service]
    M --> P
    P --> DB
    V --> A[Fail-Closed Approval Service]
    O --> A
    A -->|Inline Edit + Approve| DB
    DB --> ICS[Calendar .ics Export & Daily Brief]
    O --> TR[Live Runtime Trace Buffer]
```

## Security Controls

1. **Direct Nebius inference:** `src/jenie/llm/nebius_client.py` calls `https://api.tokenfactory.nebius.com/v1/` directly with the OpenAI Python SDK.
2. **Localhost-only web boundary:** Uvicorn binds strictly to `127.0.0.1`, sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`, sanitizes uploaded filenames/paths, and strips any client-supplied `system` roles from chat history.
3. **Allowlist tool registry:** `src/jenie/tools/registry.py` only executes registered Pydantic-validated Python handlers — never shell commands or raw SQL.
4. **Fail-closed approvals:** AI-proposed task mutations queue into `action_logs` (`pending`) and execute only after explicit user approval (with optional inline edits).
5. **Honest deadlines & dedup:** `src/jenie/utils/dates.py` and `ExtractedTask` flag ambiguous/`TBD` dates instead of guessing; `source_hash` (SHA-256) prevents duplicate task creation across repeated uploads.
6. **Secret hygiene:** `.env` is ignored by Git; `config.py` masks keys and `utils/logging.py` redacts secret tokens from log records.

## Module Map

| Path | Role |
|---|---|
| `src/jenie/config.py` | Typed `.env` settings, placeholder detection, key masking |
| `src/jenie/llm/nebius_client.py` | Direct Nebius Token Factory client, retries, tool calls, provenance metadata |
| `src/jenie/llm/multimodal.py` | Pillow validation/resizing, `pypdfium2` PDF-to-PNG rendering, SHA-256 hashing |
| `src/jenie/agent/` | Prompts, Pydantic extraction/report schemas, `ContextBuilder`, `AgentOrchestrator` |
| `src/jenie/memory/` | SQLite schema (`tasks`, `task_plans`, `memories`, `conversations`, `action_logs`), parameterised CRUD, memory ranking |
| `src/jenie/services/` | `TaskService` (with deadline collision detection), `MemoryService`, `ApprovalService`, `ResearchService`, `ActionPlanService`, `TraceService` |
| `src/jenie/tools/` | `ToolRegistry`, `ImageAnalysisTool`, `TavilySearchTool`, `DailyBriefTool`, default tool bindings |
| `src/jenie/api/` | Local FastAPI app, dependency container, localhost server runner |
| `src/jenie/ui/` | Dark plum-rose Desktop UI (`index.html`, `styles.css`, `app.js`) and standalone `--app` window launcher |
| `src/jenie/utils/` | `dates.py`, `calendar_export.py` (`.ics`), `formatting.py` (Rich CLI), `logging.py` |
