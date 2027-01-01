"""Dependency container for Jenie's local FastAPI app."""

from __future__ import annotations

from dataclasses import dataclass

from jenie.config import Settings, load_settings
from jenie.llm.nebius_client import NebiusClient, NebiusClientError
from jenie.memory.database import Database
from jenie.memory.repository import MemoryRepository
from jenie.services.approval_service import ApprovalService
from jenie.services.memory_service import MemoryService
from jenie.services.plan_service import ActionPlanService
from jenie.services.research_service import ResearchService
from jenie.services.task_service import TaskService
from jenie.services.trace_service import TraceService
from jenie.tools.daily_brief import DailyBriefTool
from jenie.tools.image_analysis import ImageAnalysisTool
from jenie.tools.web_search import TavilySearchTool
from jenie.utils.logging import configure_logging


@dataclass
class AppState:
    """Shared application services injected into FastAPI routes."""

    settings: Settings
    repo: MemoryRepository
    memory_service: MemoryService
    task_service: TaskService
    approval_service: ApprovalService
    nebius_client: NebiusClient | None
    search_tool: TavilySearchTool | None
    research_service: ResearchService | None
    image_tool: ImageAnalysisTool | None
    brief_tool: DailyBriefTool
    plan_service: ActionPlanService
    trace_service: TraceService


def build_app_state(
    settings: Settings | None = None,
    *,
    nebius_client: NebiusClient | None = None,
    search_tool: TavilySearchTool | None = None,
) -> AppState:
    """Create initialized SQLite, services, and optional live API clients."""
    cfg = settings or load_settings()
    cfg.ensure_directories()
    configure_logging(cfg.log_level, cfg.secrets_to_redact())

    db = Database(cfg.database_path)
    db.initialize()
    repo = MemoryRepository(db)
    memory_service = MemoryService(repo)
    task_service = TaskService(repo)
    approval_service = ApprovalService(repo, task_service)

    resolved_nebius = nebius_client
    if resolved_nebius is None and cfg.is_nebius_configured():
        try:
            resolved_nebius = NebiusClient(cfg)
        except NebiusClientError:
            resolved_nebius = None

    resolved_search = search_tool
    if resolved_search is None and cfg.is_tavily_configured():
        resolved_search = TavilySearchTool(cfg)

    research_service = (
        ResearchService(resolved_search, resolved_nebius)
        if resolved_search is not None
        else None
    )
    image_tool = ImageAnalysisTool(resolved_nebius) if resolved_nebius is not None else None
    brief_tool = DailyBriefTool(task_service, memory_service, resolved_nebius)
    plan_service = ActionPlanService(repo, resolved_nebius, resolved_search)
    trace_service = TraceService()

    return AppState(
        settings=cfg,
        repo=repo,
        memory_service=memory_service,
        task_service=task_service,
        approval_service=approval_service,
        nebius_client=resolved_nebius,
        search_tool=resolved_search,
        research_service=research_service,
        image_tool=image_tool,
        brief_tool=brief_tool,
        plan_service=plan_service,
        trace_service=trace_service,
    )
