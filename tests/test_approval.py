"""Tests for Step 2 ApprovalService human-in-the-loop safety workflow."""

from __future__ import annotations

from jenie.memory.database import Database
from jenie.memory.models import (
    ApprovalStatus,
    ExecutionStatus,
    TaskCreate,
    TaskPriority,
    TaskStatus,
    TaskUpdate,
)
from jenie.memory.repository import MemoryRepository
from jenie.services.approval_service import ApprovalService, ProposedAction
from jenie.services.task_service import TaskService


def _make_stack(tmp_path) -> tuple[MemoryRepository, TaskService, ApprovalService]:
    db = Database(tmp_path / "approval.db")
    db.initialize()
    repo = MemoryRepository(db)
    tasks = TaskService(repo)
    approval = ApprovalService(repo, tasks)
    return repo, tasks, approval


def test_create_task_rejected_does_not_mutate_db(tmp_path) -> None:
    repo, tasks, approval = _make_stack(tmp_path)

    result = approval.propose_create_task(
        TaskCreate(title="Should not save"),
        confirm_fn=lambda _: False,
    )

    assert result.approval_status == ApprovalStatus.REJECTED
    assert result.execution_status == ExecutionStatus.NOT_EXECUTED
    assert tasks.list_tasks() == []

    logs = repo.list_action_logs()
    assert len(logs) == 1
    assert logs[0].approval_status == ApprovalStatus.REJECTED


def test_create_task_fails_closed_without_confirm_callback(tmp_path) -> None:
    _, tasks, approval = _make_stack(tmp_path)

    result = approval.propose_create_task(TaskCreate(title="No callback"))
    assert result.approval_status == ApprovalStatus.REJECTED
    assert tasks.list_tasks() == []


def test_approve_create_update_complete_delete_full_lifecycle(tmp_path) -> None:
    repo, tasks, approval = _make_stack(tmp_path)
    approve = lambda _: True  # noqa: E731

    created = approval.propose_create_task(
        TaskCreate(title="Prepare Python Practical", due_date="2027-01-08"),
        confirm_fn=approve,
    )
    assert created.execution_status == ExecutionStatus.SUCCESSFUL
    task_id = created.data.id

    updated = approval.propose_update_task(
        task_id,
        TaskUpdate(priority=TaskPriority.HIGH),
        confirm_fn=approve,
    )
    assert updated.execution_status == ExecutionStatus.SUCCESSFUL
    assert tasks.get_task(task_id).priority == TaskPriority.HIGH

    completed = approval.propose_complete_task(task_id, confirm_fn=approve)
    assert completed.execution_status == ExecutionStatus.SUCCESSFUL
    assert tasks.get_task(task_id).status == TaskStatus.COMPLETED

    deleted = approval.propose_delete_task(task_id, confirm_fn=approve)
    assert deleted.execution_status == ExecutionStatus.SUCCESSFUL
    assert tasks.get_task(task_id) is None

    assert len(repo.list_action_logs()) == 4


def test_missing_task_logs_failure(tmp_path) -> None:
    _, _, approval = _make_stack(tmp_path)

    result = approval.propose_delete_task(999, confirm_fn=lambda _: True)
    assert result.execution_status == ExecutionStatus.FAILED
    assert "not found" in result.message.lower()


def test_executor_exception_is_logged_cleanly(tmp_path) -> None:
    repo, _, approval = _make_stack(tmp_path)

    def _boom():
        raise RuntimeError("simulated error")

    result = approval.execute_with_approval(
        ProposedAction(action_type="test_op", summary="Test failing op"),
        _boom,
        confirm_fn=lambda _: True,
    )
    assert result.approval_status == ApprovalStatus.APPROVED
    assert result.execution_status == ExecutionStatus.FAILED
    assert "simulated error" in result.message
    assert repo.list_action_logs()[0].execution_status == ExecutionStatus.FAILED
