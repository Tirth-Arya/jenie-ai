"""Business logic for Jenie's persistent task management."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel

from jenie.memory.models import (
    Task,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskStatus,
    TaskUpdate,
)
from jenie.memory.repository import MemoryRepository
from jenie.utils.dates import is_due_today, is_due_within_days, is_overdue, local_today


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

    overdue: list[Task] = []
    due_today: list[Task] = []
    upcoming: list[Task] = []
    no_deadline: list[Task] = []
    completed: list[Task] = []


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
            else:
                # Future tasks beyond the brief window stay tracked in DB.
                pass

        return buckets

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
