"""Domain models and enums for Jenie's persistent storage."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from jenie.utils.dates import validate_due_date

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    """Normalize titles/content for deterministic duplicate detection."""
    cleaned = _NON_ALNUM_RE.sub(" ", value.strip().lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class TaskPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class TaskCategory(str, Enum):
    STUDY = "study"
    PERSONAL = "personal"
    PROJECT = "project"
    WORK = "work"
    OTHER = "other"


class TaskSource(str, Enum):
    USER_INPUT = "user_input"
    SCREENSHOT = "screenshot"
    RESEARCH = "research"


class DueDateSource(str, Enum):
    EXTRACTED = "extracted"
    SUGGESTED = "suggested"
    USER = "user"


class MemoryCategory(str, Enum):
    PREFERENCE = "preference"
    PERSONAL_CONTEXT = "personal_context"
    PROJECT = "project"
    DECISION = "decision"
    DEADLINE = "deadline"
    SUMMARY = "summary"
    GENERAL = "general"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    AUTO = "auto"


class ExecutionStatus(str, Enum):
    NOT_EXECUTED = "not_executed"
    SUCCESSFUL = "successful"
    FAILED = "failed"


class TaskCreate(BaseModel):
    """Validated payload for creating a task."""

    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    priority: TaskPriority = TaskPriority.MEDIUM
    due_date: str | None = None
    due_date_source: DueDateSource | None = None
    category: TaskCategory = TaskCategory.OTHER
    status: TaskStatus = TaskStatus.PENDING
    source: TaskSource = TaskSource.USER_INPUT
    source_hash: str | None = Field(default=None, max_length=128)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("title", "description", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("due_date")
    @classmethod
    def _validate_due_date(cls, value: str | None) -> str | None:
        canonical, is_ambiguous = validate_due_date(value)
        if is_ambiguous:
            raise ValueError(
                f"Ambiguous or invalid due_date {value!r}. Use ISO format YYYY-MM-DD."
            )
        return canonical


class TaskUpdate(BaseModel):
    """Partial update payload for an existing task."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    priority: TaskPriority | None = None
    due_date: str | None = None
    due_date_source: DueDateSource | None = None
    clear_due_date: bool = False
    category: TaskCategory | None = None
    status: TaskStatus | None = None

    @field_validator("title", "description", mode="before")
    @classmethod
    def _strip_optional_text(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("due_date")
    @classmethod
    def _validate_due_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        canonical, is_ambiguous = validate_due_date(value)
        if is_ambiguous:
            raise ValueError(
                f"Ambiguous or invalid due_date {value!r}. Use ISO format YYYY-MM-DD."
            )
        return canonical


class Task(BaseModel):
    """Persisted task record."""

    id: int
    title: str
    description: str = ""
    priority: TaskPriority = TaskPriority.MEDIUM
    due_date: str | None = None
    due_date_source: DueDateSource | None = None
    category: TaskCategory = TaskCategory.OTHER
    status: TaskStatus = TaskStatus.PENDING
    source: TaskSource = TaskSource.USER_INPUT
    source_hash: str | None = None
    confidence: float | None = None
    created_at: str
    updated_at: str


class MemoryCreate(BaseModel):
    """Validated payload for creating a selective persistent memory."""

    category: MemoryCategory = MemoryCategory.GENERAL
    content: str = Field(..., min_length=1, max_length=2000)
    importance: int = Field(default=3, ge=1, le=5)

    @field_validator("content", mode="before")
    @classmethod
    def _strip_content(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class Memory(BaseModel):
    """Persisted memory record."""

    id: int
    category: MemoryCategory = MemoryCategory.GENERAL
    content: str
    importance: int = 3
    created_at: str


class ConversationMessage(BaseModel):
    """Persisted chat history entry."""

    id: int
    role: MessageRole
    content: str
    created_at: str


class ActionLogCreate(BaseModel):
    """Validated payload for recording a proposed or executed action."""

    action_type: str = Field(..., min_length=1, max_length=100)
    action_data: dict[str, Any] = Field(default_factory=dict)
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    execution_status: ExecutionStatus = ExecutionStatus.NOT_EXECUTED
    result_summary: str = Field(default="", max_length=2000)


class ActionLog(BaseModel):
    """Persisted audit log record for Jenie's approval workflow."""

    id: int
    action_type: str
    action_data: dict[str, Any] = Field(default_factory=dict)
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    execution_status: ExecutionStatus = ExecutionStatus.NOT_EXECUTED
    result_summary: str = ""
    created_at: str


class ApproveOverrides(BaseModel):
    """Optional inline edits supplied by the user right before approving a proposal."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    priority: TaskPriority | None = None
    due_date: str | None = None
    clear_due_date: bool = False
    category: TaskCategory | None = None

    @field_validator("title", "description", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("due_date")
    @classmethod
    def _validate_override_date(cls, value: str | None) -> str | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        canonical, is_ambiguous = validate_due_date(value)
        if is_ambiguous:
            raise ValueError(
                f"Ambiguous or invalid due_date {value!r}. Use ISO format YYYY-MM-DD."
            )
        return canonical


class PlanStep(BaseModel):
    """Single actionable sub-step inside a task's AI + Tavily action plan."""

    step: str = Field(..., min_length=1, max_length=300)
    minutes: int = Field(default=20, ge=5, le=480)
    done: bool = False


class PlanResource(BaseModel):
    """Verified Tavily resource attached to a task action plan."""

    title: str
    url: str
    snippet: str = ""


class TaskActionPlan(BaseModel):
    """Persisted step-by-step action plan chained from Nemotron + Tavily."""

    task_id: int
    summary: str = ""
    estimated_minutes: int = 60
    steps: list[PlanStep] = Field(default_factory=list)
    resources: list[PlanResource] = Field(default_factory=list)
    model: str | None = None
    latency_ms: float | None = None
    created_at: str = ""
    updated_at: str = ""


class WorkloadWarning(BaseModel):
    """Detected deadline collision or tight high-priority workload cluster."""

    severity: str = "warn"  # "warn" | "high"
    headline: str
    dates: list[str] = Field(default_factory=list)
    task_titles: list[str] = Field(default_factory=list)
    advice: str = ""
