"""In-memory live runtime trace buffer for transparent agent observability."""

from __future__ import annotations

from collections import deque
from threading import Lock

from pydantic import BaseModel, Field

from jenie.utils.dates import utc_now_iso


class TraceStep(BaseModel):
    """One verified runtime step inside a Jenie pipeline run."""

    stage: str
    detail: str
    duration_ms: float | None = None
    status: str = "ok"


class PipelineTrace(BaseModel):
    """Compact runtime trace record surfaced in the optional Trace drawer."""

    id: int
    workflow: str
    summary: str
    provider_tags: list[str] = Field(default_factory=list)
    total_ms: float = 0.0
    tokens: int | None = None
    steps: list[TraceStep] = Field(default_factory=list)
    created_at: str


class TraceService:
    """Thread-safe bounded ring buffer storing recent live execution traces."""

    def __init__(self, max_entries: int = 40) -> None:
        self._buffer: deque[PipelineTrace] = deque(maxlen=max_entries)
        self._next_id = 1
        self._lock = Lock()

    def record(
        self,
        *,
        workflow: str,
        summary: str,
        steps: list[TraceStep],
        provider_tags: list[str] | None = None,
        total_ms: float = 0.0,
        tokens: int | None = None,
    ) -> PipelineTrace:
        with self._lock:
            entry = PipelineTrace(
                id=self._next_id,
                workflow=workflow,
                summary=summary,
                provider_tags=provider_tags or [],
                total_ms=round(total_ms, 1),
                tokens=tokens,
                steps=steps,
                created_at=utc_now_iso(),
            )
            self._next_id += 1
            self._buffer.appendleft(entry)
            return entry

    def recent(self, limit: int = 20) -> list[PipelineTrace]:
        with self._lock:
            return list(self._buffer)[: max(1, min(limit, 40))]

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
