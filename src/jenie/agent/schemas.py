"""Pydantic schemas for Jenie's structured AI outputs and JSON extraction."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from jenie.memory.models import (
    DueDateSource,
    Task,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
)
from jenie.utils.dates import validate_due_date

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output safely.

    Handles plain JSON, Markdown fenced ```json blocks, and stray wrapper prose.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Model returned empty output instead of JSON.")

    # 1. Direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        fenced = fence_match.group(1).strip()
        try:
            parsed = json.loads(fenced)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # 3. Outer brace span fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Could not parse a valid JSON object from model response.")


class ExtractedTask(BaseModel):
    """Task proposed from visual screenshot extraction before user approval."""

    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    deadline: str | None = None
    raw_deadline_text: str | None = None
    due_date_source: DueDateSource | None = None
    priority: TaskPriority = TaskPriority.MEDIUM
    category: TaskCategory = TaskCategory.OTHER
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    uncertain: bool = False
    uncertainty_note: str = ""

    @field_validator("title", "description", "uncertainty_note", mode="before")
    @classmethod
    def _strip_strings(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("priority", mode="before")
    @classmethod
    def _normalize_priority(cls, value: Any) -> Any:
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"low", "medium", "high"}:
                return low
        return TaskPriority.MEDIUM

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: Any) -> Any:
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"study", "personal", "project", "work", "other"}:
                return low
        return TaskCategory.OTHER

    @model_validator(mode="after")
    def _check_deadline_rigor(self) -> "ExtractedTask":
        """Never silently invent or guess ambiguous deadlines."""
        if self.deadline is not None:
            canonical, is_ambiguous = validate_due_date(self.deadline)
            if is_ambiguous:
                if not self.raw_deadline_text:
                    self.raw_deadline_text = self.deadline
                self.deadline = None
                self.due_date_source = None
                self.uncertain = True
                note = f"Ambiguous deadline text ({self.raw_deadline_text!r}); confirm manually."
                self.uncertainty_note = (
                    f"{self.uncertainty_note} {note}".strip()
                    if self.uncertainty_note
                    else note
                )
            else:
                self.deadline = canonical
                if self.due_date_source is None:
                    self.due_date_source = DueDateSource.EXTRACTED
        elif self.raw_deadline_text and not self.uncertainty_note:
            self.uncertain = True
            self.uncertainty_note = (
                f"Deadline {self.raw_deadline_text!r} could not be normalized to YYYY-MM-DD."
            )
        return self

    def to_task_create(self, *, source_hash: str | None = None) -> TaskCreate:
        """Convert an approved extracted task into a validated TaskCreate record."""
        desc = self.description
        if self.raw_deadline_text and self.deadline is None:
            extra = f"[Unresolved deadline text: {self.raw_deadline_text}]"
            desc = f"{desc}\n{extra}".strip() if desc else extra
        return TaskCreate(
            title=self.title,
            description=desc,
            priority=self.priority,
            due_date=self.deadline,
            due_date_source=self.due_date_source if self.deadline else None,
            category=self.category,
            source=TaskSource.SCREENSHOT,
            source_hash=source_hash,
            confidence=self.confidence,
        )


class ImageExtractionResult(BaseModel):
    """Structured result of analyzing a screenshot or document image."""

    source_type: str = "unknown"
    has_actionable_tasks: bool = False
    extracted_text: str = ""
    key_facts: list[str] = Field(default_factory=list)
    items: list[ExtractedTask] = Field(default_factory=list)
    missing_or_uncertain: list[str] = Field(default_factory=list)
    summary: str = ""
    source_hash: str | None = None
    source_path: str | None = None
    model: str | None = None
    latency_ms: float | None = None

    @model_validator(mode="after")
    def _sync_actionable_flag(self) -> "ImageExtractionResult":
        self.has_actionable_tasks = len(self.items) > 0
        return self


class ResearchSource(BaseModel):
    """Single source returned by Tavily Search with preserved attribution."""

    title: str
    url: str
    snippet: str = ""
    score: float | None = None
    published_date: str | None = None


class ResearchReport(BaseModel):
    """Structured research output keeping retrieved sources distinct from analysis."""

    query: str
    executive_summary: str = ""
    key_findings: list[str] = Field(default_factory=list)
    relevant_dates: list[str] = Field(default_factory=list)
    suggested_next_steps: list[str] = Field(default_factory=list)
    sources: list[ResearchSource] = Field(default_factory=list)
    synthesized_by_model: bool = False
    model: str | None = None
    latency_ms: float | None = None


class DailyBrief(BaseModel):
    """Daily intelligence briefing grounded strictly in saved SQLite state."""

    date: str
    overdue: list[Task] = Field(default_factory=list)
    due_today: list[Task] = Field(default_factory=list)
    upcoming: list[Task] = Field(default_factory=list)
    no_deadline: list[Task] = Field(default_factory=list)
    completed: list[Task] = Field(default_factory=list)
    relevant_memories: list[str] = Field(default_factory=list)
    suggestion: str = ""
    ai_enhanced: bool = False
    model: str | None = None
