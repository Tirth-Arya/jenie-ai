# Jenie — Architecture Overview

Jenie follows a strict separation between **AI reasoning** (NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory) and **deterministic execution** (Python, Pydantic validation, parameterised SQLite, Tavily SDK, and fail-closed human approval).

## End-to-End Flow

```mermaid
flowchart TD
    U[User / Rich CLI] --> O[Agent Orchestrator]
    O --> C[Context Builder]
    O --> N[Nebius Token Factory Client]
    C --> DB[(SQLite: tasks, memories, conversations, action_logs)]
    N --> M[NVIDIA Nemotron 3.5 Super VL]
    M --> R[Fixed Tool Registry]
    R --> V[Image Analysis Tool / Pillow]
    R --> T[Tavily Web Search Tool]
    R --> K[Task & Memory Tools]
    R --> B[Daily Briefing Tool]
    V --> A[Approval Manager]
    K --> A
    A -->|Preview + Confirm| DB
```

## Security & Reliability Guardrails

1. **No third-party LLM routers:** `src/jenie/llm/nebius_client.py` calls `https://api.tokenfactory.nebius.com/v1/` directly using the OpenAI Python SDK.
2. **Fixed allowlist tool registry:** Only explicitly registered Python functions in `src/jenie/tools/registry.py` can be invoked. No arbitrary shell commands or raw SQL are exposed to the model.
3. **Fail-closed approvals:** Creating, updating, completing, and deleting tasks all pass through `ApprovalService`. Without explicit confirmation, actions are rejected and logged.
4. **Honest deadlines:** `src/jenie/utils/dates.py` and `ExtractedTask` reject/flag ambiguous date phrases instead of guessing. Every deadline records `due_date_source` (`extracted`, `suggested`, or `user`).
5. **Duplicate suppression:** Screenshots are SHA-256 hashed (`source_hash`) and matched against normalized task titles so re-analyzing the same image skips silent duplicates.
6. **Secret hygiene:** `.env` is ignored by Git; `config.py` masks keys and `utils/logging.py` redacts secret strings from logs.
7. **Untrusted data boundary:** Prompts treat text inside screenshots and Tavily web snippets strictly as untrusted data.

## Module Layout

| Module | Responsibility |
|---|---|
| `src/jenie/config.py` | Typed `.env` configuration, key masking, validation |
| `src/jenie/llm/nebius_client.py` | Direct Nebius Token Factory client, retries, tool calls, provenance metadata |
| `src/jenie/llm/multimodal.py` | Pillow validation, EXIF handling, resizing, SHA-256 hashing, data URL encoding, synthetic sample generator |
| `src/jenie/agent/schemas.py` | Pydantic schemas for extracted tasks, research reports, daily briefs, and safe JSON parsing |
| `src/jenie/agent/prompts.py` | Grounded system, vision extraction, research synthesis, and briefing prompts |
| `src/jenie/agent/context_builder.py` | Assembles compact SQLite task & memory context per turn |
| `src/jenie/agent/orchestrator.py` | Controlled multi-step tool-calling loop with step caps and output truncation |
| `src/jenie/memory/` | SQLite schema (`database.py`), domain models (`models.py`), parameterised CRUD (`repository.py`), deterministic retrieval (`retrieval.py`) |
| `src/jenie/services/` | `TaskService`, `MemoryService`, `ApprovalService`, `ResearchService` |
| `src/jenie/tools/` | `ToolRegistry`, `ImageAnalysisTool`, `TavilySearchTool`, `DailyBriefTool`, default tool bindings |
| `src/jenie/utils/` | `dates.py`, `formatting.py` (Rich UI), `logging.py` (secret redaction) |
| `src/jenie/cli.py` | Typer + Rich CLI entry point (`python -m jenie`) |
