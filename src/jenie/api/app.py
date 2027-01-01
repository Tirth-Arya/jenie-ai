"""FastAPI application exposing Jenie's services over localhost."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jenie import __version__
from jenie.agent.context_builder import ContextBuilder
from jenie.agent.orchestrator import AgentOrchestrator
from jenie.agent.schemas import ResearchReport
from jenie.api.dependencies import AppState, build_app_state
from jenie.config import Settings
from jenie.llm.multimodal import MAX_FILE_BYTES, SUPPORTED_EXTENSIONS, ImagePrepError
from jenie.llm.nebius_client import NebiusClientError
from jenie.memory.models import (
    ActionLog,
    DueDateSource,
    Memory,
    MemoryCategory,
    Task,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
)
from jenie.services.approval_service import ActionResult, ProposedAction
from jenie.tools.image_analysis import ImageAnalysisError
from jenie.tools.task_tools import build_default_registry
from jenie.tools.web_search import WebSearchError

_SAFE_STEM_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_UI_STATIC_DIR = Path(__file__).resolve().parent.parent / "ui" / "static"


class TaskRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    priority: TaskPriority = TaskPriority.MEDIUM
    due_date: str | None = None
    due_date_source: DueDateSource | None = None
    category: TaskCategory = TaskCategory.OTHER
    auto_approve: bool = False


class MemoryRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    category: MemoryCategory = MemoryCategory.GENERAL
    importance: int = Field(default=3, ge=1, le=5)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    max_results: int = Field(default=5, ge=1, le=10)
    depth: str = Field(default="basic")
    synthesize: bool = True


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[dict[str, Any]] = Field(default_factory=list)


def _sanitize_upload_filename(raw_name: str | None) -> tuple[str, str]:
    original = Path(raw_name or "screenshot.png")
    ext = original.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format {ext!r}. Allowed: {allowed}",
        )
    stem = _SAFE_STEM_RE.sub("_", original.stem).strip("_")[:40] or "upload"
    unique = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
    return unique, ext


def _serialize_action_result(result: ActionResult) -> dict[str, Any]:
    payload = result.model_dump(mode="json", exclude={"data"})
    if result.data is None:
        payload["data"] = None
    elif hasattr(result.data, "model_dump"):
        payload["data"] = result.data.model_dump(mode="json")
    else:
        payload["data"] = result.data
    return payload


def create_app(
    settings: Settings | None = None,
    *,
    state: AppState | None = None,
) -> FastAPI:
    """Create and configure the local-only FastAPI app for Jenie."""
    app_state = state or build_app_state(settings)

    app = FastAPI(
        title="Jenie Personal AI API",
        version=__version__,
        description="Local-only API bridge for Jenie Desktop App.",
    )
    app.state.jenie = app_state

    # Restrict CORS strictly to localhost origins.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    if _UI_STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_UI_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def root():
        index = _UI_STATIC_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return HTMLResponse(
            "<html><body style='background:#0b0914;color:#e9e4ff;font-family:sans-serif;padding:2rem;'>"
            "<h1>Jenie API is running</h1>"
            "<p>Phase B backend ready on localhost. Desktop UI lands in Phase C.</p>"
            "<p><a style='color:#a78bfa' href='/docs'>Open API docs</a></p>"
            "</body></html>"
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cfg = app_state.settings
        summary = app_state.task_service.summarize()
        pending = app_state.approval_service.list_pending()
        return {
            "status": "ok",
            "version": __version__,
            "model": cfg.nebius_model,
            "nebius_configured": cfg.is_nebius_configured() or app_state.nebius_client is not None,
            "nebius_key_preview": cfg.masked_nebius_key,
            "tavily_configured": cfg.is_tavily_configured() or app_state.search_tool is not None,
            "tavily_key_preview": cfg.masked_tavily_key,
            "pending_approvals": len(pending),
            "tasks_summary": summary.model_dump(mode="json"),
        }

    # ------------------------------------------------------------------
    # Daily Briefing
    # ------------------------------------------------------------------
    @app.get("/api/today")
    def get_today(
        days: int = Query(default=7, ge=1, le=30),
        ai: bool = Query(default=True),
    ) -> dict[str, Any]:
        brief = app_state.brief_tool.generate(upcoming_days=days, use_ai=ai)
        return brief.model_dump(mode="json")

    # ------------------------------------------------------------------
    # Tasks (mutating ops queue into Approvals unless auto_approve=true)
    # ------------------------------------------------------------------
    @app.get("/api/tasks", response_model=list[Task])
    def list_tasks(
        status: TaskStatus | None = None,
        category: TaskCategory | None = None,
        priority: TaskPriority | None = None,
        include_completed: bool = True,
    ) -> list[Task]:
        return app_state.task_service.list_tasks(
            status=status,
            category=category,
            priority=priority,
            include_completed=include_completed,
        )

    @app.get("/api/tasks/summary")
    def task_summary() -> dict[str, Any]:
        return app_state.task_service.summarize().model_dump(mode="json")

    @app.post("/api/tasks")
    def create_task(body: TaskRequest) -> dict[str, Any]:
        due_src = body.due_date_source
        if body.due_date and due_src is None:
            due_src = DueDateSource.USER
        try:
            payload = TaskCreate(
                title=body.title,
                description=body.description,
                priority=body.priority,
                due_date=body.due_date,
                due_date_source=due_src,
                category=body.category,
                source=TaskSource.USER_INPUT,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if body.auto_approve:
            outcome = app_state.approval_service.propose_create_task(
                payload,
                confirm_fn=lambda _: True,
            )
            return _serialize_action_result(outcome)

        proposal = ProposedAction(
            action_type="create_task",
            summary=f"Create task: {payload.title}",
            details=payload.model_dump(mode="json", exclude_none=True),
        )
        log = app_state.approval_service.queue_proposal(proposal)
        return {"queued": True, "approval": log.model_dump(mode="json")}

    @app.patch("/api/tasks/{task_id}")
    def update_task(task_id: int, body: TaskUpdate) -> dict[str, Any]:
        existing = app_state.task_service.get_task(task_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Task #{task_id} not found.")
        changes = body.model_dump(mode="json", exclude_none=True)
        if not body.clear_due_date:
            changes.pop("clear_due_date", None)
        log = app_state.approval_service.queue_proposal(
            ProposedAction(
                action_type="update_task",
                summary=f"Update task #{task_id}: {existing.title}",
                details={"task_id": task_id, "current_title": existing.title, "changes": changes},
            )
        )
        return {"queued": True, "approval": log.model_dump(mode="json")}

    @app.post("/api/tasks/{task_id}/complete")
    def complete_task(task_id: int) -> dict[str, Any]:
        existing = app_state.task_service.get_task(task_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Task #{task_id} not found.")
        log = app_state.approval_service.queue_proposal(
            ProposedAction(
                action_type="complete_task",
                summary=f"Mark task #{task_id} completed: {existing.title}",
                details=app_state.task_service.task_to_preview_dict(existing),
            )
        )
        return {"queued": True, "approval": log.model_dump(mode="json")}

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: int) -> dict[str, Any]:
        existing = app_state.task_service.get_task(task_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Task #{task_id} not found.")
        log = app_state.approval_service.queue_proposal(
            ProposedAction(
                action_type="delete_task",
                summary=f"Delete task #{task_id}: {existing.title}",
                details=app_state.task_service.task_to_preview_dict(existing),
            )
        )
        return {"queued": True, "approval": log.model_dump(mode="json")}

    # ------------------------------------------------------------------
    # Approval Inbox (fail-closed persistent queue)
    # ------------------------------------------------------------------
    @app.get("/api/approvals", response_model=list[ActionLog])
    def list_approvals() -> list[ActionLog]:
        return app_state.approval_service.list_pending()

    @app.post("/api/approvals/{log_id}/approve")
    def approve_item(log_id: int) -> dict[str, Any]:
        try:
            outcome = app_state.approval_service.approve_pending(log_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _serialize_action_result(outcome)

    @app.post("/api/approvals/{log_id}/reject")
    def reject_item(log_id: int) -> dict[str, Any]:
        try:
            outcome = app_state.approval_service.reject_pending(log_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _serialize_action_result(outcome)

    # ------------------------------------------------------------------
    # Memories & Logs & Conversations
    # ------------------------------------------------------------------
    @app.get("/api/memories", response_model=list[Memory])
    def list_memories(
        category: MemoryCategory | None = None,
        q: str | None = None,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[Memory]:
        if q and q.strip():
            return app_state.memory_service.recall(
                q.strip(),
                limit=limit,
                category=category,
                require_match=True,
            )
        return app_state.memory_service.list_memories(category=category)[:limit]

    @app.post("/api/memories")
    def add_memory(body: MemoryRequest) -> dict[str, Any]:
        mem, created = app_state.memory_service.remember(
            body.content,
            category=body.category,
            importance=body.importance,
        )
        return {"created": created, "memory": mem.model_dump(mode="json")}

    @app.delete("/api/memories/{memory_id}")
    def delete_memory(memory_id: int) -> dict[str, Any]:
        deleted = app_state.memory_service.forget(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found.")
        return {"deleted": True, "id": memory_id}

    @app.get("/api/logs", response_model=list[ActionLog])
    def list_logs(limit: int = Query(default=50, ge=1, le=200)) -> list[ActionLog]:
        return app_state.approval_service.recent_logs(limit=limit)

    @app.get("/api/conversations")
    def get_conversations(limit: int = Query(default=30, ge=1, le=200)) -> list[dict[str, Any]]:
        return [msg.model_dump(mode="json") for msg in app_state.memory_service.recent_messages(limit=limit)]

    @app.delete("/api/conversations")
    def clear_conversations() -> dict[str, Any]:
        removed = app_state.memory_service.clear_conversation()
        return {"cleared": removed}

    # ------------------------------------------------------------------
    # Multimodal Screenshot Analysis (queues extracted tasks for approval)
    # ------------------------------------------------------------------
    @app.post("/api/analyze-image")
    async def analyze_image(
        file: UploadFile = File(...),
        queue_approvals: bool = Query(default=True),
    ) -> dict[str, Any]:
        if app_state.image_tool is None:
            raise HTTPException(
                status_code=503,
                detail="NEBIUS_API_KEY is not configured for multimodal analysis.",
            )

        safe_name, _ = _sanitize_upload_filename(file.filename)
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image exceeds 15 MB limit.")

        dest = app_state.settings.upload_path / safe_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

        try:
            result = app_state.image_tool.analyze(dest)
        except (ImagePrepError, ImageAnalysisError, NebiusClientError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        queued: list[dict[str, Any]] = []
        skipped_duplicates: list[str] = []

        if queue_approvals and result.items:
            for item in result.items:
                payload = item.to_task_create(source_hash=result.source_hash)
                dup = app_state.repo.find_duplicate_task(
                    payload.title,
                    source_hash=payload.source_hash,
                    due_date=payload.due_date,
                )
                if dup is not None:
                    skipped_duplicates.append(item.title)
                    continue
                log = app_state.approval_service.queue_proposal(
                    ProposedAction(
                        action_type="create_task",
                        summary=f"Create task from screenshot: {payload.title}",
                        details=payload.model_dump(mode="json", exclude_none=True),
                    )
                )
                queued.append(log.model_dump(mode="json"))

        return {
            "extraction": result.model_dump(mode="json"),
            "queued_approvals": queued,
            "skipped_duplicates": skipped_duplicates,
        }

    # ------------------------------------------------------------------
    # Live Tavily Web Research
    # ------------------------------------------------------------------
    @app.post("/api/search", response_model=ResearchReport)
    def search_web(body: SearchRequest) -> ResearchReport:
        if app_state.research_service is None:
            raise HTTPException(
                status_code=503,
                detail="TAVILY_API_KEY is not configured for live web search.",
            )
        try:
            return app_state.research_service.research(
                body.query,
                max_results=body.max_results,
                search_depth=body.depth,
                synthesize=body.synthesize,
            )
        except WebSearchError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Agent Chat (mutating tool calls safely queue into Pending Approvals)
    # ------------------------------------------------------------------
    @app.post("/api/chat")
    def chat(body: ChatRequest) -> dict[str, Any]:
        if app_state.nebius_client is None:
            raise HTTPException(
                status_code=503,
                detail="NEBIUS_API_KEY is not configured for agent chat.",
            )

        queued_during_turn: list[ActionLog] = []

        def _queue_handler(action_type: str, summary: str, details: dict[str, Any]) -> dict[str, Any]:
            log = app_state.approval_service.queue_proposal(
                ProposedAction(action_type=action_type, summary=summary, details=details)
            )
            queued_during_turn.append(log)
            return {
                "queued": True,
                "approval_id": log.id,
                "approval_status": "pending",
                "message": (
                    f"Queued '{summary}' for user approval in the Approval Inbox "
                    f"(approval #{log.id}). Do not claim it has been saved yet."
                ),
            }

        from jenie.tools.registry import RegisteredTool
        from jenie.tools.task_tools import CreateTaskArgs, TaskIdArgs, UpdateTaskArgs

        registry = build_default_registry(
            task_service=app_state.task_service,
            memory_service=app_state.memory_service,
            approval_service=app_state.approval_service,
            daily_brief_tool=app_state.brief_tool,
            confirm_fn=lambda _: False,
            research_service=app_state.research_service,
            image_analysis_tool=app_state.image_tool,
        )

        # Replace mutating handlers with non-blocking persistent queue handlers.
        def _q_create(args: CreateTaskArgs) -> dict[str, Any]:
            due_src = args.due_date_source
            if args.due_date and due_src is None:
                due_src = DueDateSource.SUGGESTED
            payload = TaskCreate(
                title=args.title,
                description=args.description,
                priority=args.priority,
                due_date=args.due_date,
                due_date_source=due_src,
                category=args.category,
                source=TaskSource.USER_INPUT,
            )
            return _queue_handler(
                "create_task",
                f"Create task: {payload.title}",
                payload.model_dump(mode="json", exclude_none=True),
            )

        def _q_update(args: UpdateTaskArgs) -> dict[str, Any]:
            existing = app_state.task_service.get_task(args.task_id)
            if existing is None:
                return {"error": f"Task #{args.task_id} not found."}
            updates = TaskUpdate(
                title=args.title,
                description=args.description,
                priority=args.priority,
                due_date=args.due_date,
                due_date_source=DueDateSource.USER if args.due_date else None,
                clear_due_date=args.clear_due_date,
                category=args.category,
                status=args.status,
            )
            changes = updates.model_dump(mode="json", exclude_none=True)
            if not updates.clear_due_date:
                changes.pop("clear_due_date", None)
            return _queue_handler(
                "update_task",
                f"Update task #{args.task_id}: {existing.title}",
                {"task_id": args.task_id, "current_title": existing.title, "changes": changes},
            )

        def _q_complete(args: TaskIdArgs) -> dict[str, Any]:
            existing = app_state.task_service.get_task(args.task_id)
            if existing is None:
                return {"error": f"Task #{args.task_id} not found."}
            return _queue_handler(
                "complete_task",
                f"Mark task #{args.task_id} completed: {existing.title}",
                app_state.task_service.task_to_preview_dict(existing),
            )

        def _q_delete(args: TaskIdArgs) -> dict[str, Any]:
            existing = app_state.task_service.get_task(args.task_id)
            if existing is None:
                return {"error": f"Task #{args.task_id} not found."}
            return _queue_handler(
                "delete_task",
                f"Delete task #{args.task_id}: {existing.title}",
                app_state.task_service.task_to_preview_dict(existing),
            )

        registry._tools["create_task"] = RegisteredTool(
            name="create_task",
            description="Queue a new task proposal in the Approval Inbox for user approval.",
            args_model=CreateTaskArgs,
            handler=_q_create,
            requires_approval=True,
        )
        registry._tools["update_task"] = RegisteredTool(
            name="update_task",
            description="Queue a task update proposal in the Approval Inbox for user approval.",
            args_model=UpdateTaskArgs,
            handler=_q_update,
            requires_approval=True,
        )
        registry._tools["complete_task"] = RegisteredTool(
            name="complete_task",
            description="Queue marking a task completed in the Approval Inbox for user approval.",
            args_model=TaskIdArgs,
            handler=_q_complete,
            requires_approval=True,
        )
        registry._tools["delete_task"] = RegisteredTool(
            name="delete_task",
            description="Queue deleting a task in the Approval Inbox for user approval.",
            args_model=TaskIdArgs,
            handler=_q_delete,
            requires_approval=True,
        )
        orchestrator = AgentOrchestrator(
            nebius_client=app_state.nebius_client,
            context_builder=ContextBuilder(app_state.task_service, app_state.memory_service),
            memory_service=app_state.memory_service,
            tool_registry=registry,
        )

        try:
            turn = orchestrator.run_turn(body.message, history=body.history)
        except NebiusClientError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "content": turn.content,
            "tools_used": turn.tools_used,
            "model": turn.model,
            "latency_ms": turn.latency_ms,
            "total_tokens": turn.total_tokens,
            "steps": turn.steps,
            "queued_approvals": [item.model_dump(mode="json") for item in queued_during_turn],
        }

    return app
