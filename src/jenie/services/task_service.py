"""Business logic for Jenie's persistent task management."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, Field

from jenie.memory.models import (
    Task,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskStatus,
    TaskUpdate,
    WorkloadWarning,
)
from jenie.memory.repository import MemoryRepository
from jenie.utils.dates import (
    is_due_today,
    is_due_within_days,
    is_overdue,
    local_today,
    parse_iso_date,
)


class TaskCreateResult(BaseModel):
    """Outcome of a task creation attempt including duplicate detection."""

    task: Task
    created: bool
    duplicate_of_id: int | None = None


class TaskSummary(BaseModel):
    """Real counts computed from stored tasks."""

    total: int = 0
    pending: int = 0
    in_progress: int = 0
    completed: int = 0
    overdue: int = 0
    due_today: int = 0
    upcoming_7d: int = 0


class DailyTaskBuckets(BaseModel):
    """Tasks grouped cleanly for daily briefings."""

    overdue: list[Task] = Field(default_factory=list)
    due_today: list[Task] = Field(default_factory=list)
    upcoming: list[Task] = Field(default_factory=list)
    no_deadline: list[Task] = Field(default_factory=list)
    completed: list[Task] = Field(default_factory=list)


class TaskService:
    """High-level task operations backed by SQLite via MemoryRepository."""

    def __init__(self, repository: MemoryRepository) -> None:
        self.repo = repository

    def create_task(
        self,
        payload: TaskCreate,
        *,
        allow_duplicate: bool = False,
    ) -> TaskCreateResult:
        """Create a task while preventing silent duplicates from repeated sources."""
        if not allow_duplicate:
            existing = self.repo.find_duplicate_task(
                payload.title,
                source_hash=payload.source_hash,
                due_date=payload.due_date,
            )
            if existing is not None:
                return TaskCreateResult(
                    task=existing,
                    created=False,
                    duplicate_of_id=existing.id,
                )

        created = self.repo.create_task(payload)
        return TaskCreateResult(task=created, created=True)

    def get_task(self, task_id: int) -> Task | None:
        return self.repo.get_task(task_id)

    def list_tasks(
        self,
        *,
        status: TaskStatus | None = None,
        category: TaskCategory | None = None,
        priority: TaskPriority | None = None,
        include_completed: bool = True,
    ) -> list[Task]:
        return self.repo.list_tasks(
            status=status,
            category=category,
            priority=priority,
            include_completed=include_completed,
        )

    def update_task(self, task_id: int, updates: TaskUpdate) -> Task | None:
        return self.repo.update_task(task_id, updates)

    def complete_task(self, task_id: int) -> Task | None:
        return self.repo.complete_task(task_id)

    def delete_task(self, task_id: int) -> bool:
        return self.repo.delete_task(task_id)

    def summarize(self, *, today: date | None = None) -> TaskSummary:
        ref = today or local_today()
        tasks = self.repo.list_tasks(include_completed=True)
        summary = TaskSummary(total=len(tasks))

        for task in tasks:
            if task.status == TaskStatus.COMPLETED:
                summary.completed += 1
                continue
            if task.status == TaskStatus.IN_PROGRESS:
                summary.in_progress += 1
            else:
                summary.pending += 1

            if is_overdue(task.due_date, today=ref):
                summary.overdue += 1
            elif is_due_today(task.due_date, today=ref):
                summary.due_today += 1
            elif is_due_within_days(task.due_date, 7, today=ref):
                summary.upcoming_7d += 1

        return summary

    def bucket_for_daily_brief(
        self,
        *,
        today: date | None = None,
        upcoming_days: int = 7,
    ) -> DailyTaskBuckets:
        ref = today or local_today()
        tasks = self.repo.list_tasks(include_completed=True)
        buckets = DailyTaskBuckets()

        for task in tasks:
            if task.status == TaskStatus.COMPLETED:
                buckets.completed.append(task)
                continue
            if task.due_date is None:
                buckets.no_deadline.append(task)
            elif is_overdue(task.due_date, today=ref):
                buckets.overdue.append(task)
            elif is_due_today(task.due_date, today=ref):
                buckets.due_today.append(task)
            elif is_due_within_days(task.due_date, upcoming_days, today=ref):
                buckets.upcoming.append(task)

        return buckets

    def detect_deadline_collisions(
        self,
        *,
        extra_items: list[tuple[str, str | None, str]] | None = None,
        today: date | None = None,
    ) -> list[WorkloadWarning]:
        """Detect same-day collisions, 48-hour clusters, and overdue pileups.

        `extra_items` is an optional list of `(title, iso_due_date, priority_str)`
        for newly extracted (not yet approved) screenshot items.
        """
        ref = today or local_today()
        active = self.repo.list_tasks(include_completed=False)

        entries: list[tuple[date, str, str]] = []
        seen: set[tuple[date, str]] = set()
        for task in active:
            parsed = parse_iso_date(task.due_date)
            if parsed is None:
                continue
            key = (parsed, task.title.strip().lower())
            seen.add(key)
            entries.append((parsed, task.title, task.priority.value))

        for title, raw_due, priority in extra_items or []:
            parsed = parse_iso_date(raw_due)
            if parsed is None:
                continue
            key = (parsed, title.strip().lower())
            if key in seen:
                continue
            seen.add(key)
            entries.append((parsed, title, priority))

        warnings: list[WorkloadWarning] = []
        if not entries:
            return warnings

        entries.sort(key=lambda item: item[0])

        # 1. Overdue pileup
        overdue_items = [e for e in entries if e[0] < ref]
        if len(overdue_items) >= 2:
            warnings.append(
                WorkloadWarning(
                    severity="high",
                    headline=f"{len(overdue_items)} overdue tasks stacked up",
                    dates=sorted({e[0].isoformat() for e in overdue_items}),
                    task_titles=[e[1] for e in overdue_items[:5]],
                    advice="Clear or reschedule overdue items before taking on new deadlines.",
                )
            )

        # 2. Same-day collisions (upcoming / today)
        by_day: dict[date, list[tuple[date, str, str]]] = defaultdict(list)
        for item in entries:
            if item[0] >= ref:
                by_day[item[0]].append(item)

        flagged_dates: set[date] = set()
        for day, items in sorted(by_day.items()):
            if len(items) >= 2:
                flagged_dates.add(day)
                high_count = sum(1 for _, _, p in items if p == "high")
                warnings.append(
                    WorkloadWarning(
                        severity="high" if high_count >= 1 else "warn",
                        headline=f"{len(items)} deadlines collide on {day.isoformat()}",
                        dates=[day.isoformat()],
                        task_titles=[t for _, t, _ in items],
                        advice="Start the highest-priority item at least 2 days early.",
                    )
                )

        # 3. Tight 48-hour clusters (within next 21 days)
        upcoming = [e for e in entries if ref <= e[0] <= ref + timedelta(days=21)]
        idx = 0
        while idx < len(upcoming):
            start_day = upcoming[idx][0]
            window = [e for e in upcoming if start_day <= e[0] <= start_day + timedelta(days=2)]
            distinct_days = sorted({e[0] for e in window})
            high_count = sum(1 for _, _, p in window if p == "high")
            if len(distinct_days) >= 2 and (len(window) >= 3 or high_count >= 2):
                if not all(d in flagged_dates for d in distinct_days):
                    warnings.append(
                        WorkloadWarning(
                            severity="high" if high_count >= 2 else "warn",
                            headline=(
                                f"Tight 48h workload window: {len(window)} tasks "
                                f"({distinct_days[0].isoformat()} to {distinct_days[-1].isoformat()})"
                            ),
                            dates=[d.isoformat() for d in distinct_days],
                            task_titles=[t for _, t, _ in window[:5]],
                            advice="Split prep across the preceding days so deadlines don't collide.",
                        )
                    )
                    flagged_dates.update(distinct_days)
                idx += len(window)
            else:
                idx += 1

        return warnings

    @staticmethod
    def task_to_preview_dict(task: Task) -> dict[str, Any]:
        """Compact preview dictionary for approval panels and action logs."""
        return {
            "id": task.id,
            "title": task.title,
            "priority": task.priority.value,
            "due_date": task.due_date,
            "due_date_source": task.due_date_source.value if task.due_date_source else None,
            "category": task.category.value,
            "status": task.status.value,
            "source": task.source.value,
        }
