"""Registered application tools bridging the agent orchestrator to services."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from jenie.memory.models import (
    DueDateSource,
    MemoryCategory,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
)
from jenie.services.approval_service import ApprovalService, ConfirmCallback
from jenie.services.memory_service import MemoryService
from jenie.services.research_service import ResearchService
from jenie.services.task_service import TaskService
from jenie.tools.daily_brief import DailyBriefTool
from jenie.tools.image_analysis import ImageAnalysisTool
from jenie.tools.registry import RegisteredTool, ToolRegistry


class GetTasksArgs(BaseModel):
    include_completed: bool = Field(default=False, description="Whether to include completed tasks.")
    category: TaskCategory | None = Field(default=None, description="Optional task category filter.")
    priority: TaskPriority | None = Field(default=None, description="Optional priority filter.")


class CreateTaskArgs(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    priority: TaskPriority = TaskPriority.MEDIUM
    due_date: str | None = Field(default=None, description="Unambiguous ISO date YYYY-MM-DD or null.")
    due_date_source: DueDateSource | None = Field(
        default=None,
        description="Use 'extracted' if stated by user/source, 'suggested' if proposed by AI.",
    )
    category: TaskCategory = TaskCategory.OTHER


class UpdateTaskArgs(BaseModel):
    task_id: int = Field(..., ge=1)
    title: str | None = None
    description: str | None = None
    priority: TaskPriority | None = None
    due_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD.")
    clear_due_date: bool = False
    category: TaskCategory | None = None
    status: TaskStatus | None = None


class TaskIdArgs(BaseModel):
    task_id: int = Field(..., ge=1)


class SearchWebArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    max_results: int = Field(default=5, ge=1, le=10)


class AnalyzeImageArgs(BaseModel):
    image_path: str = Field(..., min_length=1, description="Local path to a screenshot image.")


class DailyBriefArgs(BaseModel):
    upcoming_days: int = Field(default=7, ge=1, le=30)


class SaveMemoryArgs(BaseModel):
    content: str = Field(..., min_length=3, max_length=1000)
    category: MemoryCategory = MemoryCategory.GENERAL
    importance: int = Field(default=3, ge=1, le=5)


def build_default_registry(
    *,
    task_service: TaskService,
    memory_service: MemoryService,
    approval_service: ApprovalService,
    daily_brief_tool: DailyBriefTool,
    confirm_fn: ConfirmCallback | None = None,
    research_service: ResearchService | None = None,
    image_analysis_tool: ImageAnalysisTool | None = None,
) -> ToolRegistry:
    """Register Jenie's fixed set of controlled application tools."""
    registry = ToolRegistry()

    def _get_tasks(args: GetTasksArgs) -> dict[str, Any]:
        items = task_service.list_tasks(
            category=args.category,
            priority=args.priority,
            include_completed=args.include_completed,
        )
        return {
            "count": len(items),
            "tasks": [task.model_dump(mode="json") for task in items],
        }

    def _create_task(args: CreateTaskArgs) -> dict[str, Any]:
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
        res = approval_service.propose_create_task(payload, confirm_fn=confirm_fn)
        return res.model_dump(mode="json", exclude={"data"}) | {
            "task": res.data.model_dump(mode="json") if res.data is not None else None
        }

    def _update_task(args: UpdateTaskArgs) -> dict[str, Any]:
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
        res = approval_service.propose_update_task(args.task_id, updates, confirm_fn=confirm_fn)
        return res.model_dump(mode="json", exclude={"data"})

    def _complete_task(args: TaskIdArgs) -> dict[str, Any]:
        res = approval_service.propose_complete_task(args.task_id, confirm_fn=confirm_fn)
        return res.model_dump(mode="json", exclude={"data"})

    def _delete_task(args: TaskIdArgs) -> dict[str, Any]:
        res = approval_service.propose_delete_task(args.task_id, confirm_fn=confirm_fn)
        return res.model_dump(mode="json", exclude={"data"})

    def _daily_brief(args: DailyBriefArgs) -> dict[str, Any]:
        brief = daily_brief_tool.generate(upcoming_days=args.upcoming_days, use_ai=False)
        return brief.model_dump(mode="json")

    def _save_memory(args: SaveMemoryArgs) -> dict[str, Any]:
        mem, created = memory_service.remember(
            args.content,
            category=args.category,
            importance=args.importance,
        )
        return {"created": created, "memory": mem.model_dump(mode="json")}

    registry.register(
        RegisteredTool(
            name="get_tasks",
            description="List saved tasks from SQLite with optional status, category, or priority filters.",
            args_model=GetTasksArgs,
            handler=_get_tasks,
        )
    )
    registry.register(
        RegisteredTool(
            name="create_task",
            description="Propose creating a new task. Always requires user approval before saving.",
            args_model=CreateTaskArgs,
            handler=_create_task,
            requires_approval=True,
        )
    )
    registry.register(
        RegisteredTool(
            name="update_task",
            description="Propose updating an existing task by ID. Requires user approval.",
            args_model=UpdateTaskArgs,
            handler=_update_task,
            requires_approval=True,
        )
    )
    registry.register(
        RegisteredTool(
            name="complete_task",
            description="Propose marking a task as completed by ID. Requires user approval.",
            args_model=TaskIdArgs,
            handler=_complete_task,
            requires_approval=True,
        )
    )
    registry.register(
        RegisteredTool(
            name="delete_task",
            description="Propose permanently deleting a task by ID. Requires user approval.",
            args_model=TaskIdArgs,
            handler=_delete_task,
            requires_approval=True,
        )
    )
    registry.register(
        RegisteredTool(
            name="generate_daily_brief",
            description="Retrieve today's grounded task buckets and upcoming deadlines.",
            args_model=DailyBriefArgs,
            handler=_daily_brief,
        )
    )
    registry.register(
        RegisteredTool(
            name="save_memory",
            description="Save a durable, useful user preference, project fact, or decision.",
            args_model=SaveMemoryArgs,
            handler=_save_memory,
        )
    )

    if research_service is not None:
        def _search_web(args: SearchWebArgs) -> dict[str, Any]:
            report = research_service.research(
                args.query,
                max_results=args.max_results,
                synthesize=False,
            )
            return report.model_dump(mode="json")

        registry.register(
            RegisteredTool(
                name="search_web",
                description="Search the live web using Tavily Search and return attributed titles, URLs, and snippets.",
                args_model=SearchWebArgs,
                handler=_search_web,
            )
        )

    if image_analysis_tool is not None:
        def _analyze_image(args: AnalyzeImageArgs) -> dict[str, Any]:
            result = image_analysis_tool.analyze(args.image_path)
            return result.model_dump(mode="json")

        registry.register(
            RegisteredTool(
                name="analyze_image",
                description="Analyze a local screenshot image using Nemotron 3.5 Super VL to extract tasks and dates.",
                args_model=AnalyzeImageArgs,
                handler=_analyze_image,
            )
        )

    return registry
