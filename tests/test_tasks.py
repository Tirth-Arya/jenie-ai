"""Tests for Step 2 TaskService and Rich formatting helpers."""

from __future__ import annotations

from datetime import date

from jenie.memory.database import Database
from jenie.memory.models import (
    DueDateSource,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
)
from jenie.memory.repository import MemoryRepository
from jenie.services.task_service import TaskService
from jenie.utils.formatting import build_task_summary_panel, build_tasks_table


def _make_service(tmp_path) -> TaskService:
    db = Database(tmp_path / "tasks.db")
    db.initialize()
    return TaskService(MemoryRepository(db))


def test_task_service_prevents_duplicate_from_same_screenshot(tmp_path) -> None:
    service = _make_service(tmp_path)
    payload = TaskCreate(
        title="Complete DBMS Assignment",
        priority=TaskPriority.HIGH,
        due_date="2027-01-05",
        due_date_source=DueDateSource.EXTRACTED,
        category=TaskCategory.STUDY,
        source=TaskSource.SCREENSHOT,
        source_hash="sha256:same_image",
        confidence=0.95,
    )

    first = service.create_task(payload)
    second = service.create_task(payload)

    assert first.created is True
    assert second.created is False
    assert second.duplicate_of_id == first.task.id
    assert len(service.list_tasks()) == 1


def test_task_service_summary_and_daily_buckets(tmp_path) -> None:
    service = _make_service(tmp_path)
    today = date(2027, 1, 5)

    service.create_task(TaskCreate(title="Overdue report", due_date="2027-01-03"))
    service.create_task(TaskCreate(title="Due today quiz", due_date="2027-01-05", priority=TaskPriority.HIGH))
    service.create_task(TaskCreate(title="Python practical", due_date="2027-01-08"))
    service.create_task(TaskCreate(title="Later submission", due_date="2027-01-20"))
    service.create_task(TaskCreate(title="Organize notes"))
    done = service.create_task(TaskCreate(title="Install Python", status=TaskStatus.PENDING))
    service.complete_task(done.task.id)

    summary = service.summarize(today=today)
    assert summary.total == 6
    assert summary.completed == 1
    assert summary.overdue == 1
    assert summary.due_today == 1
    assert summary.upcoming_7d == 1

    buckets = service.bucket_for_daily_brief(today=today, upcoming_days=7)
    assert [t.title for t in buckets.overdue] == ["Overdue report"]
    assert [t.title for t in buckets.due_today] == ["Due today quiz"]
    assert [t.title for t in buckets.upcoming] == ["Python practical"]
    assert [t.title for t in buckets.no_deadline] == ["Organize notes"]
    assert [t.title for t in buckets.completed] == ["Install Python"]

    # Rich formatting helpers should build without errors.
    table = build_tasks_table(service.list_tasks(), today=today)
    panel = build_task_summary_panel(summary)
    assert table.row_count == 6
    assert panel.title == "Task Summary"


def test_task_service_update_and_delete(tmp_path) -> None:
    service = _make_service(tmp_path)
    created = service.create_task(TaskCreate(title="Draft outline")).task

    updated = service.update_task(
        created.id,
        TaskUpdate(title="Finalize outline", priority=TaskPriority.HIGH),
    )
    assert updated is not None
    assert updated.title == "Finalize outline"
    assert updated.priority == TaskPriority.HIGH

    assert service.delete_task(created.id) is True
    assert service.get_task(created.id) is None
