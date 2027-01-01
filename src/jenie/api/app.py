"""FastAPI application exposing Jenie's services over localhost."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jenie import __version__
from jenie.agent.context_builder import ContextBuilder
from jenie.agent.orchestrator import AgentOrchestrator
from jenie.agent.schemas import ResearchReport
from jenie.api.dependencies import AppState, build_app_state
from jenie.config import Settings
from jenie.llm.multimodal import (
    MAX_FILE_BYTES,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    ImagePrepError,
    generate_sample_screenshot,
    render_pdf_to_images,
)
from jenie.llm.nebius_client import NebiusClientError
from jenie.memory.models import (
    ActionLog,
    ApproveOverrides,
    DueDateSource,
    Memory,
    MemoryCategory,
    Task,
    TaskActionPlan,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
)
from jenie.services.approval_service import ActionResult, ProposedAction
from jenie.services.trace_service import TraceStep
from jenie.tools.image_analysis import ImageAnalysisError
from jenie.tools.task_tools import build_default_registry
from jenie.tools.web_search import WebSearchError
from jenie.utils.calendar_export import export_tasks_to_ics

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


def _sanitize_upload_filename(
    raw_name: str | None,
    *,
    allow_pdf: bool = False,
) -> tuple[str, str]:
    original = Path(raw_name or "screenshot.png")
    ext = original.suffix.lower()
    allowed_set = SUPPORTED_DOCUMENT_EXTENSIONS if allow_pdf else SUPPORTED_EXTENSIONS
    if ext not in allowed_set:
        allowed = ", ".join(sorted(allowed_set))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format {ext!r}. Allowed: {allowed}",
        )
    stem = _SAFE_STEM_RE.sub("_", original.stem).strip("_")[:40] or "upload"
    unique = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
    return unique, ext


def _safe_upload_path(upload_dir: Path, filename: str) -> Path:
    root = upload_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = (root / filename).resolve()
    if root not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid upload destination path.")
    return target


def _sanitize_history(raw_history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep only user/assistant text turns from client-supplied history."""
    cleaned: list[dict[str, str]] = []
    for entry in raw_history[-20:]:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        content = entry.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()[:4000]})
    return cleaned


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

    @app.middleware("http")
    async def _security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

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
    # Daily Briefing + Deadline Collisions
    # ------------------------------------------------------------------
    @app.get("/api/today")
    def get_today(
        days: int = Query(default=7, ge=1, le=30),
        ai: bool = Query(default=True),
    ) -> dict[str, Any]:
        brief = app_state.brief_tool.generate(upcoming_days=days, use_ai=ai)
        warnings = app_state.task_service.detect_deadline_collisions()
        return brief.model_dump(mode="json") | {
            "workload_warnings": [w.model_dump(mode="json") for w in warnings],
        }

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

    @app.get("/api/tasks/plans/progress")
    def task_plans_progress() -> dict[str, dict[str, int]]:
        return {str(k): v for k, v in app_state.plan_service.progress_map().items()}

    @app.get("/api/tasks/export.ics")
    def export_calendar(include_completed: bool = Query(default=False)) -> Response:
        items = app_state.task_service.list_tasks(include_completed=include_completed)
        ics_content, count = export_tasks_to_ics(items, include_completed=include_completed)
        app_state.trace_service.record(
            workflow="calendar_export",
            summary=f"Exported {count} dated task(s) to jenie-tasks.ics",
            provider_tags=["RFC 5545 .ics", "SQLite"],
            steps=[TraceStep(stage="Calendar Export", detail=f"Generated {count} VEVENT(s)")],
        )
        return Response(
            content=ics_content,
            media_type="text/calendar; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="jenie-tasks.ics"'},
        )

    @app.get("/api/tasks/{task_id}/export.ics")
    def export_single_task_calendar(task_id: int) -> Response:
        task = app_state.task_service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task #{task_id} not found.")
        ics_content, count = export_tasks_to_ics([task], include_completed=True)
        if count == 0:
            raise HTTPException(status_code=400, detail="This task has no due date to export.")
        return Response(
            content=ics_content,
            media_type="text/calendar; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="jenie-task-{task_id}.ics"'},
        )

    @app.get("/api/tasks/{task_id}/plan", response_model=TaskActionPlan)
    def get_task_plan(task_id: int) -> TaskActionPlan:
        plan = app_state.plan_service.get_plan(task_id)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"No action plan saved for task #{task_id}.")
        return plan

    @app.post("/api/tasks/{task_id}/plan", response_model=TaskActionPlan)
    def build_task_plan(
        task_id: int,
        include_research: bool = Query(default=True),
    ) -> TaskActionPlan:
        task = app_state.task_service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task #{task_id} not found.")

        plan, metrics = app_state.plan_service.build_plan(
            task,
            include_research=include_research,
        )
        steps: list[TraceStep] = []
        tags: list[str] = []
        if metrics.get("tavily_ms") is not None:
            tags.append("Tavily Search")
            steps.append(
                TraceStep(
                    stage="Tavily Live Search",
                    detail=f"Fetched {metrics['tavily_count']} reference source(s)",
                    duration_ms=float(metrics["tavily_ms"]),
                )
            )
        if metrics.get("model"):
            tags.append(str(metrics["model"]))
            steps.append(
                TraceStep(
                    stage="Nebius · Nemotron Planning",
                    detail=f"Generated {len(plan.steps)} steps (~{plan.estimated_minutes} min)",
                    duration_ms=float(metrics["llm_ms"] or 0.0),
                )
            )
        tags.append("SQLite")
        steps.append(TraceStep(stage="SQLite Persist", detail=f"Saved plan for task #{task_id}"))
        app_state.trace_service.record(
            workflow="action_plan",
            summary=f"Built {len(plan.steps)}-step plan for '{task.title}'",
            provider_tags=tags,
            total_ms=float(metrics.get("total_ms") or 0.0),
            tokens=int(metrics["llm_tokens"]) if metrics.get("llm_tokens") is not None else None,
            steps=steps,
        )
        return plan

    @app.patch("/api/tasks/{task_id}/plan/steps/{step_index}", response_model=TaskActionPlan)
    def toggle_task_plan_step(task_id: int, step_index: int) -> TaskActionPlan:
        try:
            return app_state.plan_service.toggle_step(task_id, step_index)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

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
    def approve_item(
        log_id: int,
        overrides: ApproveOverrides | None = Body(default=None),
    ) -> dict[str, Any]:
        try:
            outcome = app_state.approval_service.approve_pending(log_id, overrides=overrides)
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

    @app.get("/api/traces")
    def list_traces(limit: int = Query(default=20, ge=1, le=40)) -> list[dict[str, Any]]:
        return [t.model_dump(mode="json") for t in app_state.trace_service.recent(limit=limit)]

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
    def _analyze_and_queue_paths(
        image_paths: list[Path],
        *,
        queue_approvals: bool,
        workflow_label: str,
    ) -> dict[str, Any]:
        assert app_state.image_tool is not None
        t0 = time.perf_counter()
        all_items: list[dict[str, Any]] = []
        all_warnings: list[str] = []
        all_texts: list[str] = []
        summaries: list[str] = []
        source_hashes: list[str] = []
        source_types: list[str] = []
        queued: list[dict[str, Any]] = []
        skipped_duplicates: list[str] = []
        seen_in_batch: set[tuple[str, str | None]] = set()
        trace_steps: list[TraceStep] = []
        last_model: str | None = None
        total_llm_ms = 0.0

        for path in image_paths:
            res = app_state.image_tool.analyze(path)
            last_model = res.model or last_model
            if res.latency_ms:
                total_llm_ms += res.latency_ms
            source_types.append(res.source_type)
            if res.source_hash:
                source_hashes.append(res.source_hash)
            if res.summary:
                summaries.append(res.summary)
            if res.extracted_text:
                all_texts.append(f"--- {path.name} ---\n{res.extracted_text}")
            all_warnings.extend(res.missing_or_uncertain)

            trace_steps.append(
                TraceStep(
                    stage=f"Nemotron VL ({path.name})",
                    detail=f"{res.source_type} · {len(res.items)} item(s) · sha256:{(res.source_hash or '')[:10]}",
                    duration_ms=round(res.latency_ms or 0.0, 1),
                )
            )

            for item in res.items:
                item_dict = item.model_dump(mode="json")
                item_dict["source_file"] = path.name
                all_items.append(item_dict)

                if not queue_approvals:
                    continue
                payload = item.to_task_create(source_hash=res.source_hash)
                batch_key = (payload.title.strip().lower(), payload.due_date)
                dup = app_state.repo.find_duplicate_task(
                    payload.title,
                    source_hash=payload.source_hash,
                    due_date=payload.due_date,
                )
                if dup is not None or batch_key in seen_in_batch:
                    skipped_duplicates.append(item.title)
                    continue
                seen_in_batch.add(batch_key)
                log = app_state.approval_service.queue_proposal(
                    ProposedAction(
                        action_type="create_task",
                        summary=f"Create task from screenshot: {payload.title}",
                        details=payload.model_dump(mode="json", exclude_none=True),
                    )
                )
                queued.append(log.model_dump(mode="json"))

        extra_for_collisions = [
            (it["title"], it.get("deadline"), it.get("priority", "medium"))
            for it in all_items
        ]
        workload_warnings = app_state.task_service.detect_deadline_collisions(
            extra_items=extra_for_collisions
        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace_steps.append(
            TraceStep(
                stage="Pydantic & Dedup + Collisions",
                detail=(
                    f"Queued {len(queued)} · Skipped {len(skipped_duplicates)} dup(s) · "
                    f"{len(workload_warnings)} collision alert(s)"
                ),
            )
        )
        app_state.trace_service.record(
            workflow=workflow_label,
            summary=(
                f"Analyzed {len(image_paths)} image(s) → {len(all_items)} extracted, "
                f"{len(queued)} queued"
            ),
            provider_tags=[last_model or app_state.settings.nebius_model, "Nebius Token Factory", "SQLite"],
            total_ms=total_ms,
            steps=trace_steps,
        )

        combined_extraction = {
            "source_type": source_types[0] if len(set(source_types)) == 1 else "multi_source",
            "has_actionable_tasks": len(all_items) > 0,
            "extracted_text": "\n\n".join(all_texts),
            "key_facts": [],
            "items": all_items,
            "missing_or_uncertain": all_warnings,
            "summary": " ".join(summaries).strip() or "Analysis finished.",
            "source_hash": source_hashes[0] if len(source_hashes) == 1 else ", ".join(h[:12] for h in source_hashes),
            "source_path": ", ".join(str(p) for p in image_paths),
            "files_analyzed": len(image_paths),
            "model": last_model,
            "latency_ms": round(total_llm_ms or total_ms, 1),
        }
        return {
            "extraction": combined_extraction,
            "queued_approvals": queued,
            "skipped_duplicates": skipped_duplicates,
            "workload_warnings": [w.model_dump(mode="json") for w in workload_warnings],
        }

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

        safe_name, ext = _sanitize_upload_filename(file.filename, allow_pdf=True)
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 15 MB limit.")

        dest = _safe_upload_path(app_state.settings.upload_path, safe_name)
        dest.write_bytes(content)

        try:
            targets = (
                render_pdf_to_images(dest, app_state.settings.upload_path / "pdf_pages")
                if ext == ".pdf"
                else [dest]
            )
            return _analyze_and_queue_paths(
                targets,
                queue_approvals=queue_approvals,
                workflow_label="vision_pdf" if ext == ".pdf" else "vision_extract",
            )
        except (ImagePrepError, ImageAnalysisError, NebiusClientError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze-batch")
    async def analyze_batch(
        files: list[UploadFile] = File(...),
        queue_approvals: bool = Query(default=True),
    ) -> dict[str, Any]:
        """Analyze up to 5 uploaded screenshots or PDFs together with collision detection."""
        if app_state.image_tool is None:
            raise HTTPException(
                status_code=503,
                detail="NEBIUS_API_KEY is not configured for multimodal analysis.",
            )
        if not files:
            raise HTTPException(status_code=400, detail="Upload at least one image or PDF.")
        if len(files) > 5:
            raise HTTPException(status_code=400, detail="Maximum 5 files per batch.")

        targets: list[Path] = []
        for upload in files:
            safe_name, ext = _sanitize_upload_filename(upload.filename, allow_pdf=True)
            content = await upload.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded file {upload.filename!r} is empty.")
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(status_code=413, detail=f"{upload.filename!r} exceeds 15 MB limit.")
            dest = _safe_upload_path(app_state.settings.upload_path, safe_name)
            dest.write_bytes(content)
            if ext == ".pdf":
                try:
                    targets.extend(render_pdf_to_images(dest, app_state.settings.upload_path / "pdf_pages"))
                except ImagePrepError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            else:
                targets.append(dest)

        try:
            return _analyze_and_queue_paths(
                targets,
                queue_approvals=queue_approvals,
                workflow_label="vision_batch",
            )
        except (ImagePrepError, ImageAnalysisError, NebiusClientError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze-sample")
    def analyze_sample_image(
        queue_approvals: bool = Query(default=True),
    ) -> dict[str, Any]:
        """Generate the clean synthetic demo screenshot and run it live through Nemotron VL."""
        if app_state.image_tool is None:
            raise HTTPException(
                status_code=503,
                detail="NEBIUS_API_KEY is not configured for multimodal analysis.",
            )

        sample_path = app_state.settings.upload_path / "sample_assignments.png"
        if not sample_path.exists():
            generate_sample_screenshot(sample_path, variant="assignments")

        try:
            return _analyze_and_queue_paths(
                [sample_path],
                queue_approvals=queue_approvals,
                workflow_label="vision_sample",
            )
        except (ImagePrepError, ImageAnalysisError, NebiusClientError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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
        t0 = time.perf_counter()
        try:
            report = app_state.research_service.research(
                body.query,
                max_results=body.max_results,
                search_depth=body.depth,
                synthesize=body.synthesize,
            )
        except WebSearchError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        total_ms = (time.perf_counter() - t0) * 1000.0
        tags = ["Tavily Search"]
        steps = [TraceStep(stage="Tavily Live Search", detail=f"Returned {len(report.sources)} source(s)")]
        if report.synthesized_by_model and report.model:
            tags.append(report.model)
            steps.append(
                TraceStep(
                    stage="Nebius · Nemotron Synthesis",
                    detail=f"{len(report.key_findings)} key findings",
                    duration_ms=report.latency_ms,
                )
            )
        app_state.trace_service.record(
            workflow="web_research",
            summary=f"Researched '{body.query}' ({len(report.sources)} sources)",
            provider_tags=tags,
            total_ms=total_ms,
            steps=steps,
        )
        return report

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

        registry.register(
            RegisteredTool(
                name="create_task",
                description="Queue a new task proposal in the Approval Inbox for user approval.",
                args_model=CreateTaskArgs,
                handler=_q_create,
                requires_approval=True,
            ),
            replace=True,
        )
        registry.register(
            RegisteredTool(
                name="update_task",
                description="Queue a task update proposal in the Approval Inbox for user approval.",
                args_model=UpdateTaskArgs,
                handler=_q_update,
                requires_approval=True,
            ),
            replace=True,
        )
        registry.register(
            RegisteredTool(
                name="complete_task",
                description="Queue marking a task completed in the Approval Inbox for user approval.",
                args_model=TaskIdArgs,
                handler=_q_complete,
                requires_approval=True,
            ),
            replace=True,
        )
        registry.register(
            RegisteredTool(
                name="delete_task",
                description="Queue deleting a task in the Approval Inbox for user approval.",
                args_model=TaskIdArgs,
                handler=_q_delete,
                requires_approval=True,
            ),
            replace=True,
        )
        orchestrator = AgentOrchestrator(
            nebius_client=app_state.nebius_client,
            context_builder=ContextBuilder(app_state.task_service, app_state.memory_service),
            memory_service=app_state.memory_service,
            tool_registry=registry,
        )

        try:
            turn = orchestrator.run_turn(
                body.message,
                history=_sanitize_history(body.history),
            )
        except NebiusClientError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        chat_steps = [
            TraceStep(stage="SQLite Context", detail="Loaded active tasks & selective memories"),
            TraceStep(
                stage=f"Nebius · {turn.model or app_state.settings.nebius_model}",
                detail=(
                    f"{turn.steps} step(s)"
                    + (f" · tools: {', '.join(turn.tools_used)}" if turn.tools_used else "")
                ),
                duration_ms=round(turn.latency_ms, 1),
            ),
        ]
        if queued_during_turn:
            chat_steps.append(
                TraceStep(
                    stage="Approval Queue",
                    detail=f"Queued {len(queued_during_turn)} proposal(s)",
                )
            )
        app_state.trace_service.record(
            workflow="agent_chat",
            summary=f"Chat turn ({turn.steps} step, {len(turn.tools_used)} tool call)",
            provider_tags=[turn.model or app_state.settings.nebius_model, "Nebius Token Factory", "SQLite"],
            total_ms=turn.latency_ms,
            tokens=turn.total_tokens or None,
            steps=chat_steps,
        )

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
