"""Tests for Step 1: dates, domain models, SQLite repository, retrieval, and memory service."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from jenie.memory.database import Database
from jenie.memory.models import (
    ActionLogCreate,
    ApprovalStatus,
    DueDateSource,
    ExecutionStatus,
    MemoryCategory,
    MessageRole,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
)
from jenie.memory.repository import MemoryRepository
from jenie.services.memory_service import MemoryService
from jenie.utils.dates import (
    format_due_date,
    is_due_today,
    is_due_within_days,
    is_overdue,
    parse_iso_date,
    validate_due_date,
)


def _make_repo(tmp_path) -> MemoryRepository:
    db = Database(tmp_path / "data" / "jenie_test.db")
    db.initialize()
    return MemoryRepository(db)


def test_date_parsing_accepts_iso_and_rejects_ambiguous() -> None:
    assert parse_iso_date("2027-01-05") == date(2027, 1, 5)
    assert parse_iso_date("2027-01-05T14:30:00Z") == date(2027, 1, 5)
    assert parse_iso_date("01/05/2027") is None
    assert parse_iso_date("next Friday") is None

    assert validate_due_date(None) == (None, False)
    assert validate_due_date("   ") == (None, False)
    assert validate_due_date("2027-01-05") == ("2027-01-05", False)
    assert validate_due_date("next Friday") == (None, True)


def test_date_relative_helpers() -> None:
    ref = date(2027, 1, 5)
    assert is_overdue("2027-01-04", today=ref)
    assert not is_overdue("2027-01-05", today=ref)
    assert is_due_today("2027-01-05", today=ref)
    assert is_due_within_days("2027-01-08", 3, today=ref)
    assert not is_due_within_days("2027-01-09", 3, today=ref)
    assert format_due_date("2027-01-04", today=ref) == "2027-01-04 (1d overdue)"
    assert format_due_date("2027-01-05", today=ref) == "2027-01-05 (today)"
    assert format_due_date("2027-01-06", today=ref) == "2027-01-06 (tomorrow)"
    assert format_due_date("2027-01-10", today=ref) == "2027-01-10 (in 5d)"
    assert format_due_date(None, today=ref) == "No deadline"


def test_task_create_rejects_ambiguous_due_date() -> None:
    with pytest.raises(ValidationError):
        TaskCreate(title="Submit lab report", due_date="next Monday")


def test_persistence_across_database_reconnect(tmp_path) -> None:
    db_path = tmp_path / "persist.db"
    db1 = Database(db_path)
    db1.initialize()
    repo1 = MemoryRepository(db1)

    task = repo1.create_task(
        TaskCreate(
            title="Complete DBMS Assignment",
            priority=TaskPriority.HIGH,
            due_date="2027-01-05",
            due_date_source=DueDateSource.EXTRACTED,
            category=TaskCategory.STUDY,
            source=TaskSource.SCREENSHOT,
            source_hash="sha256:abc123",
            confidence=0.96,
        )
    )
    mem, _ = MemoryService(repo1).remember(
        "User prefers studying Python in the morning.",
        category=MemoryCategory.PREFERENCE,
        importance=4,
    )

    # Re-open from a brand new Database instance to simulate app restart.
    db2 = Database(db_path)
    db2.initialize()
    repo2 = MemoryRepository(db2)

    reloaded_task = repo2.get_task(task.id)
    assert reloaded_task is not None
    assert reloaded_task.title == "Complete DBMS Assignment"
    assert reloaded_task.due_date == "2027-01-05"
    assert reloaded_task.due_date_source == DueDateSource.EXTRACTED
    assert reloaded_task.source_hash == "sha256:abc123"
    assert reloaded_task.confidence == pytest.approx(0.96)

    reloaded_mem = repo2.get_memory(mem.id)
    assert reloaded_mem is not None
    assert reloaded_mem.importance == 4


def test_task_crud_and_parameterised_sql_safety(tmp_path) -> None:
    repo = _make_repo(tmp_path)
    tricky_title = "Review '; DROP TABLE tasks; -- notes"
    created = repo.create_task(
        TaskCreate(title=tricky_title, category=TaskCategory.STUDY, due_date="2027-01-08")
    )
    assert created.title == tricky_title
    assert created.due_date_source == DueDateSource.USER

    updated = repo.update_task(
        created.id,
        TaskUpdate(priority=TaskPriority.HIGH, status=TaskStatus.IN_PROGRESS),
    )
    assert updated is not None
    assert updated.priority == TaskPriority.HIGH
    assert updated.status == TaskStatus.IN_PROGRESS

    cleared = repo.update_task(created.id, TaskUpdate(clear_due_date=True))
    assert cleared is not None
    assert cleared.due_date is None
    assert cleared.due_date_source is None

    done = repo.complete_task(created.id)
    assert done is not None
    assert done.status == TaskStatus.COMPLETED
    assert repo.list_tasks(include_completed=False) == []

    assert repo.delete_task(created.id) is True
    assert repo.get_task(created.id) is None


def test_find_duplicate_task_by_source_hash_and_title_due_date(tmp_path) -> None:
    repo = _make_repo(tmp_path)
    original = repo.create_task(
        TaskCreate(
            title="Complete DBMS Assignment!",
            due_date="2027-01-05",
            source=TaskSource.SCREENSHOT,
            source_hash="hash_xyz",
        )
    )
    dup_by_hash = repo.find_duplicate_task(
        "  complete   dbms assignment  ",
        source_hash="hash_xyz",
    )
    assert dup_by_hash is not None
    assert dup_by_hash.id == original.id

    dup_by_date = repo.find_duplicate_task(
        "Complete DBMS Assignment",
        due_date="2027-01-05",
    )
    assert dup_by_date is not None
    assert dup_by_date.id == original.id

    no_dup = repo.find_duplicate_task(
        "Complete DBMS Assignment",
        due_date="2027-01-12",
    )
    assert no_dup is None


def test_memory_service_dedup_and_retrieval_ranking(tmp_path) -> None:
    repo = _make_repo(tmp_path)
    service = MemoryService(repo)

    m1, created1 = service.remember(
        "Python project submission deadline is Friday.",
        category=MemoryCategory.PROJECT,
        importance=5,
    )
    m2, created2 = service.remember(
        "  python project submission deadline is friday! ",
        category=MemoryCategory.PROJECT,
        importance=5,
    )
    assert created1 is True
    assert created2 is False
    assert m1.id == m2.id

    service.remember(
        "Enjoys dark roast coffee in the morning.",
        category=MemoryCategory.PREFERENCE,
        importance=3,
    )
    service.remember(
        "DBMS exam covers normalization and indexing.",
        category=MemoryCategory.DEADLINE,
        importance=4,
    )

    recalled = service.recall("Python project focus", limit=2, require_match=True)
    assert len(recalled) == 1
    assert "Python project" in recalled[0].content

    ranked_all = service.recall("DBMS normalization", limit=3)
    assert ranked_all[0].category == MemoryCategory.DEADLINE


def test_conversations_and_action_logs(tmp_path) -> None:
    repo = _make_repo(tmp_path)
    service = MemoryService(repo)

    service.record_message(MessageRole.USER, "Hello Jenie")
    service.record_message(MessageRole.ASSISTANT, "Hi! How can I help?")
    recent = service.recent_messages(limit=10)
    assert [m.role for m in recent] == [MessageRole.USER, MessageRole.ASSISTANT]
    assert service.clear_conversation() == 2

    log = repo.create_action_log(
        ActionLogCreate(
            action_type="create_task",
            action_data={"title": "Prepare Python Practical"},
            approval_status=ApprovalStatus.PENDING,
            execution_status=ExecutionStatus.NOT_EXECUTED,
        )
    )
    updated = repo.update_action_log(
        log.id,
        approval_status=ApprovalStatus.APPROVED,
        execution_status=ExecutionStatus.SUCCESSFUL,
        result_summary="Created task #1",
    )
    assert updated is not None
    assert updated.approval_status == ApprovalStatus.APPROVED
    assert updated.execution_status == ExecutionStatus.SUCCESSFUL
    assert updated.action_data["title"] == "Prepare Python Practical"
    assert len(repo.list_action_logs()) == 1
