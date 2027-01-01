"""Human-in-the-loop approval manager and action audit logger."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from jenie.memory.models import (
    ActionLog,
    ActionLogCreate,
    ApprovalStatus,
    ApproveOverrides,
    DueDateSource,
    ExecutionStatus,
    TaskCreate,
    TaskUpdate,
)
from jenie.memory.repository import MemoryRepository
from jenie.services.task_service import TaskService


class ProposedAction(BaseModel):
    """Structured preview of a mutating action awaiting user approval."""

    action_type: str = Field(..., min_length=1, max_length=100)
    summary: str = Field(..., min_length=1, max_length=300)
    details: dict[str, Any] = Field(default_factory=dict)


class ActionResult(BaseModel):
    """Recorded result of an approval + execution cycle."""

    log_id: int
    action_type: str
    approval_status: ApprovalStatus
    execution_status: ExecutionStatus
    message: str
    data: Any = None


ConfirmCallback = Callable[[ProposedAction], bool]


class ApprovalService:
    """Validates, previews, confirms, executes, and logs mutating actions.

    Fail-closed design: if no confirmation callback is supplied, proposed
    actions are rejected instead of executed silently.
    """

    def __init__(
        self,
        repository: MemoryRepository,
        task_service: TaskService,
    ) -> None:
        self.repo = repository
        self.task_service = task_service

    def execute_with_approval(
        self,
        proposal: ProposedAction,
        executor: Callable[[], tuple[str, Any]],
        *,
        confirm_fn: ConfirmCallback | None = None,
    ) -> ActionResult:
        """Record proposal, request confirmation, execute only if approved, and log."""
        log_entry = self.repo.create_action_log(
            ActionLogCreate(
                action_type=proposal.action_type,
                action_data=proposal.details,
                approval_status=ApprovalStatus.PENDING,
                execution_status=ExecutionStatus.NOT_EXECUTED,
                result_summary=proposal.summary,
            )
        )

        approved = bool(confirm_fn(proposal)) if confirm_fn is not None else False
        if not approved:
            message = f"Cancelled by user: {proposal.summary}"
            self.repo.update_action_log(
                log_entry.id,
                approval_status=ApprovalStatus.REJECTED,
                execution_status=ExecutionStatus.NOT_EXECUTED,
                result_summary=message,
            )
            return ActionResult(
                log_id=log_entry.id,
                action_type=proposal.action_type,
                approval_status=ApprovalStatus.REJECTED,
                execution_status=ExecutionStatus.NOT_EXECUTED,
                message=message,
            )

        try:
            message, data = executor()
        except Exception as exc:
            error_message = f"Execution failed: {exc}"
            self.repo.update_action_log(
                log_entry.id,
                approval_status=ApprovalStatus.APPROVED,
                execution_status=ExecutionStatus.FAILED,
                result_summary=error_message,
            )
            return ActionResult(
                log_id=log_entry.id,
                action_type=proposal.action_type,
                approval_status=ApprovalStatus.APPROVED,
                execution_status=ExecutionStatus.FAILED,
                message=error_message,
            )

        self.repo.update_action_log(
            log_entry.id,
            approval_status=ApprovalStatus.APPROVED,
            execution_status=ExecutionStatus.SUCCESSFUL,
            result_summary=message,
        )
        return ActionResult(
            log_id=log_entry.id,
            action_type=proposal.action_type,
            approval_status=ApprovalStatus.APPROVED,
            execution_status=ExecutionStatus.SUCCESSFUL,
            message=message,
            data=data,
        )

    def propose_create_task(
        self,
        payload: TaskCreate,
        *,
        confirm_fn: ConfirmCallback | None = None,
        allow_duplicate: bool = False,
    ) -> ActionResult:
        details = payload.model_dump(mode="json", exclude_none=True)
        proposal = ProposedAction(
            action_type="create_task",
            summary=f"Create task: {payload.title}",
            details=details,
        )

        def _run() -> tuple[str, Any]:
            result = self.task_service.create_task(payload, allow_duplicate=allow_duplicate)
            if not result.created:
                return (
                    f"Skipped duplicate of existing task #{result.duplicate_of_id}: "
                    f"{result.task.title}",
                    result.task,
                )
            return f"Created task #{result.task.id}: {result.task.title}", result.task

        return self.execute_with_approval(proposal, _run, confirm_fn=confirm_fn)

    def propose_update_task(
        self,
        task_id: int,
        updates: TaskUpdate,
        *,
        confirm_fn: ConfirmCallback | None = None,
    ) -> ActionResult:
        existing = self.task_service.get_task(task_id)
        if existing is None:
            log_entry = self.repo.create_action_log(
                ActionLogCreate(
                    action_type="update_task",
                    action_data={"task_id": task_id},
                    approval_status=ApprovalStatus.PENDING,
                    execution_status=ExecutionStatus.FAILED,
                    result_summary=f"Task #{task_id} not found.",
                )
            )
            return ActionResult(
                log_id=log_entry.id,
                action_type="update_task",
                approval_status=ApprovalStatus.PENDING,
                execution_status=ExecutionStatus.FAILED,
                message=f"Task #{task_id} not found.",
            )

        changes = updates.model_dump(mode="json", exclude_none=True)
        if not updates.clear_due_date:
            changes.pop("clear_due_date", None)
        proposal = ProposedAction(
            action_type="update_task",
            summary=f"Update task #{task_id}: {existing.title}",
            details={
                "task_id": task_id,
                "current_title": existing.title,
                "changes": changes,
            },
        )

        def _run() -> tuple[str, Any]:
            updated = self.task_service.update_task(task_id, updates)
            if updated is None:
                raise ValueError(f"Task #{task_id} no longer exists.")
            return f"Updated task #{updated.id}: {updated.title}", updated

        return self.execute_with_approval(proposal, _run, confirm_fn=confirm_fn)

    def propose_complete_task(
        self,
        task_id: int,
        *,
        confirm_fn: ConfirmCallback | None = None,
    ) -> ActionResult:
        existing = self.task_service.get_task(task_id)
        if existing is None:
            log_entry = self.repo.create_action_log(
                ActionLogCreate(
                    action_type="complete_task",
                    action_data={"task_id": task_id},
                    approval_status=ApprovalStatus.PENDING,
                    execution_status=ExecutionStatus.FAILED,
                    result_summary=f"Task #{task_id} not found.",
                )
            )
            return ActionResult(
                log_id=log_entry.id,
                action_type="complete_task",
                approval_status=ApprovalStatus.PENDING,
                execution_status=ExecutionStatus.FAILED,
                message=f"Task #{task_id} not found.",
            )

        proposal = ProposedAction(
            action_type="complete_task",
            summary=f"Mark task #{task_id} completed: {existing.title}",
            details=self.task_service.task_to_preview_dict(existing),
        )

        def _run() -> tuple[str, Any]:
            done = self.task_service.complete_task(task_id)
            if done is None:
                raise ValueError(f"Task #{task_id} no longer exists.")
            return f"Completed task #{done.id}: {done.title}", done

        return self.execute_with_approval(proposal, _run, confirm_fn=confirm_fn)

    def propose_delete_task(
        self,
        task_id: int,
        *,
        confirm_fn: ConfirmCallback | None = None,
    ) -> ActionResult:
        existing = self.task_service.get_task(task_id)
        if existing is None:
            log_entry = self.repo.create_action_log(
                ActionLogCreate(
                    action_type="delete_task",
                    action_data={"task_id": task_id},
                    approval_status=ApprovalStatus.PENDING,
                    execution_status=ExecutionStatus.FAILED,
                    result_summary=f"Task #{task_id} not found.",
                )
            )
            return ActionResult(
                log_id=log_entry.id,
                action_type="delete_task",
                approval_status=ApprovalStatus.PENDING,
                execution_status=ExecutionStatus.FAILED,
                message=f"Task #{task_id} not found.",
            )

        proposal = ProposedAction(
            action_type="delete_task",
            summary=f"Delete task #{task_id}: {existing.title}",
            details=self.task_service.task_to_preview_dict(existing),
        )

        def _run() -> tuple[str, Any]:
            deleted = self.task_service.delete_task(task_id)
            if not deleted:
                raise ValueError(f"Task #{task_id} could not be deleted.")
            return f"Deleted task #{task_id}: {existing.title}", {"deleted_id": task_id}

        return self.execute_with_approval(proposal, _run, confirm_fn=confirm_fn)

    def queue_proposal(self, proposal: ProposedAction) -> ActionLog:
        """Persist a proposal as pending so a GUI/API user can approve or reject later."""
        return self.repo.create_action_log(
            ActionLogCreate(
                action_type=proposal.action_type,
                action_data=proposal.details,
                approval_status=ApprovalStatus.PENDING,
                execution_status=ExecutionStatus.NOT_EXECUTED,
                result_summary=proposal.summary,
            )
        )

    def list_pending(self) -> list[ActionLog]:
        """Return all pending approval items awaiting user decision."""
        return self.repo.list_pending_approvals()

    def approve_pending(
        self,
        log_id: int,
        *,
        overrides: ApproveOverrides | None = None,
    ) -> ActionResult:
        """Execute a queued pending action through an explicit allowlist dispatcher."""
        log = self.repo.get_action_log(log_id)
        if log is None:
            raise ValueError(f"Approval item #{log_id} not found.")
        if log.approval_status != ApprovalStatus.PENDING:
            return ActionResult(
                log_id=log.id,
                action_type=log.action_type,
                approval_status=log.approval_status,
                execution_status=log.execution_status,
                message=f"Approval item #{log.id} was already {log.approval_status.value}.",
            )

        updated_data: dict[str, Any] | None = None
        if overrides is not None and log.action_type == "create_task":
            merged = dict(log.action_data)
            if overrides.title is not None:
                merged["title"] = overrides.title
            if overrides.description is not None:
                merged["description"] = overrides.description
            if overrides.priority is not None:
                merged["priority"] = overrides.priority.value
            if overrides.category is not None:
                merged["category"] = overrides.category.value
            if overrides.clear_due_date:
                merged["due_date"] = None
                merged["due_date_source"] = None
            elif overrides.due_date is not None:
                merged["due_date"] = overrides.due_date
                merged["due_date_source"] = DueDateSource.USER.value
            updated_data = merged
            log = log.model_copy(update={"action_data": merged})

        try:
            message, data = self._dispatch_pending_action(log)
        except Exception as exc:
            error_message = f"Execution failed: {exc}"
            self.repo.update_action_log(
                log.id,
                approval_status=ApprovalStatus.APPROVED,
                execution_status=ExecutionStatus.FAILED,
                result_summary=error_message,
                action_data=updated_data,
            )
            return ActionResult(
                log_id=log.id,
                action_type=log.action_type,
                approval_status=ApprovalStatus.APPROVED,
                execution_status=ExecutionStatus.FAILED,
                message=error_message,
            )

        self.repo.update_action_log(
            log.id,
            approval_status=ApprovalStatus.APPROVED,
            execution_status=ExecutionStatus.SUCCESSFUL,
            result_summary=message,
            action_data=updated_data,
        )
        return ActionResult(
            log_id=log.id,
            action_type=log.action_type,
            approval_status=ApprovalStatus.APPROVED,
            execution_status=ExecutionStatus.SUCCESSFUL,
            message=message,
            data=data,
        )

    def reject_pending(self, log_id: int) -> ActionResult:
        """Reject a queued pending action without mutating any data."""
        log = self.repo.get_action_log(log_id)
        if log is None:
            raise ValueError(f"Approval item #{log_id} not found.")
        if log.approval_status != ApprovalStatus.PENDING:
            return ActionResult(
                log_id=log.id,
                action_type=log.action_type,
                approval_status=log.approval_status,
                execution_status=log.execution_status,
                message=f"Approval item #{log.id} was already {log.approval_status.value}.",
            )

        message = f"Rejected by user: {log.result_summary}"
        self.repo.update_action_log(
            log.id,
            approval_status=ApprovalStatus.REJECTED,
            execution_status=ExecutionStatus.NOT_EXECUTED,
            result_summary=message,
        )
        return ActionResult(
            log_id=log.id,
            action_type=log.action_type,
            approval_status=ApprovalStatus.REJECTED,
            execution_status=ExecutionStatus.NOT_EXECUTED,
            message=message,
        )

    def _dispatch_pending_action(self, log: ActionLog) -> tuple[str, Any]:
        data = log.action_data
        if log.action_type == "create_task":
            payload = TaskCreate.model_validate(data)
            result = self.task_service.create_task(payload, allow_duplicate=False)
            if not result.created:
                return (
                    f"Skipped duplicate of existing task #{result.duplicate_of_id}: "
                    f"{result.task.title}",
                    result.task,
                )
            return f"Created task #{result.task.id}: {result.task.title}", result.task

        if log.action_type == "update_task":
            task_id = int(data["task_id"])
            updates = TaskUpdate.model_validate(data.get("changes", {}))
            updated = self.task_service.update_task(task_id, updates)
            if updated is None:
                raise ValueError(f"Task #{task_id} not found.")
            return f"Updated task #{updated.id}: {updated.title}", updated

        if log.action_type == "complete_task":
            task_id = int(data.get("task_id", data.get("id")))
            done = self.task_service.complete_task(task_id)
            if done is None:
                raise ValueError(f"Task #{task_id} not found.")
            return f"Completed task #{done.id}: {done.title}", done

        if log.action_type == "delete_task":
            task_id = int(data.get("task_id", data.get("id")))
            deleted = self.task_service.delete_task(task_id)
            if not deleted:
                raise ValueError(f"Task #{task_id} not found.")
            return f"Deleted task #{task_id}", {"deleted_id": task_id}

        raise ValueError(f"Unsupported pending action type: {log.action_type!r}")

    def recent_logs(self, limit: int = 20) -> list[ActionLog]:
        return self.repo.list_action_logs(limit=limit)
