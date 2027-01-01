"""Parameterised SQLite repository for tasks, memories, conversations, and logs."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from jenie.memory.database import Database
from jenie.memory.models import (
    ActionLog,
    ActionLogCreate,
    ApprovalStatus,
    ConversationMessage,
    DueDateSource,
    ExecutionStatus,
    Memory,
    MemoryCategory,
    MemoryCreate,
    MessageRole,
    PlanResource,
    PlanStep,
    Task,
    TaskActionPlan,
    TaskCategory,
    TaskCreate,
    TaskPriority,
    TaskSource,
    TaskStatus,
    TaskUpdate,
    normalize_text,
)
from jenie.utils.dates import utc_now_iso


_TASK_UPDATE_COLUMNS = frozenset(
    {"title", "description", "priority", "due_date", "due_date_source", "category", "status", "updated_at"}
)
_LOG_UPDATE_COLUMNS = frozenset(
    {"approval_status", "execution_status", "result_summary", "action_data"}
)


class MemoryRepository:
    """All SQLite reads and writes using parameterised queries only."""

    def __init__(self, database: Database) -> None:
        self.db = database

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> Task:
        return Task(
            id=row["id"],
            title=row["title"],
            description=row["description"],
            priority=TaskPriority(row["priority"]),
            due_date=row["due_date"],
            due_date_source=(
                DueDateSource(row["due_date_source"]) if row["due_date_source"] else None
            ),
            category=TaskCategory(row["category"]),
            status=TaskStatus(row["status"]),
            source=TaskSource(row["source"]),
            source_hash=row["source_hash"],
            confidence=row["confidence"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            category=MemoryCategory(row["category"]),
            content=row["content"],
            importance=row["importance"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> ConversationMessage:
        return ConversationMessage(
            id=row["id"],
            role=MessageRole(row["role"]),
            content=row["content"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_action_log(row: sqlite3.Row) -> ActionLog:
        try:
            payload = json.loads(row["action_data"])
            if not isinstance(payload, dict):
                payload = {"raw": payload}
        except json.JSONDecodeError:
            payload = {"raw": row["action_data"]}
        return ActionLog(
            id=row["id"],
            action_type=row["action_type"],
            action_data=payload,
            approval_status=ApprovalStatus(row["approval_status"]),
            execution_status=ExecutionStatus(row["execution_status"]),
            result_summary=row["result_summary"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------
    def add_message(self, role: MessageRole, content: str) -> ConversationMessage:
        now = utc_now_iso()
        with self.db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO conversations (role, content, created_at) VALUES (?, ?, ?)",
                (role.value, content, now),
            )
            message_id = int(cursor.lastrowid)
        return ConversationMessage(id=message_id, role=role, content=content, created_at=now)

    def list_recent_messages(self, limit: int = 20) -> list[ConversationMessage]:
        safe_limit = max(1, min(limit, 200))
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, created_at
                FROM (
                    SELECT id, role, content, created_at
                    FROM conversations
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (safe_limit,),
            ).fetchall()
        return [self._row_to_message(row) for row in rows]

    def clear_conversations(self) -> int:
        with self.db.connect() as conn:
            cursor = conn.execute("DELETE FROM conversations")
            return cursor.rowcount

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------
    def create_task(self, payload: TaskCreate) -> Task:
        now = utc_now_iso()
        due_date_source = payload.due_date_source
        if payload.due_date is not None and due_date_source is None:
            due_date_source = DueDateSource.USER

        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tasks (
                    title, description, priority, due_date, due_date_source,
                    category, status, source, source_hash, confidence,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.title,
                    payload.description,
                    payload.priority.value,
                    payload.due_date,
                    due_date_source.value if due_date_source else None,
                    payload.category.value,
                    payload.status.value,
                    payload.source.value,
                    payload.source_hash,
                    payload.confidence,
                    now,
                    now,
                ),
            )
            task_id = int(cursor.lastrowid)
        created = self.get_task(task_id)
        assert created is not None
        return created

    def get_task(self, task_id: int) -> Task | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def list_tasks(
        self,
        *,
        status: TaskStatus | None = None,
        category: TaskCategory | None = None,
        priority: TaskPriority | None = None,
        include_completed: bool = True,
    ) -> list[Task]:
        clauses: list[str] = []
        params: list[Any] = []

        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        elif not include_completed:
            clauses.append("status != ?")
            params.append(TaskStatus.COMPLETED.value)

        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if priority is not None:
            clauses.append("priority = ?")
            params.append(priority.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT * FROM tasks
            {where_sql}
            ORDER BY
                CASE status
                    WHEN 'in_progress' THEN 0
                    WHEN 'pending' THEN 1
                    ELSE 2
                END,
                CASE WHEN due_date IS NULL THEN 1 ELSE 0 END,
                due_date ASC,
                CASE priority
                    WHEN 'high' THEN 0
                    WHEN 'medium' THEN 1
                    ELSE 2
                END,
                id ASC
        """
        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_task(row) for row in rows]

    def update_task(self, task_id: int, updates: TaskUpdate) -> Task | None:
        existing = self.get_task(task_id)
        if existing is None:
            return None

        fields: dict[str, Any] = {}
        if updates.title is not None:
            fields["title"] = updates.title
        if updates.description is not None:
            fields["description"] = updates.description
        if updates.priority is not None:
            fields["priority"] = updates.priority.value
        if updates.category is not None:
            fields["category"] = updates.category.value
        if updates.status is not None:
            fields["status"] = updates.status.value

        if updates.clear_due_date:
            fields["due_date"] = None
            fields["due_date_source"] = None
        elif updates.due_date is not None:
            fields["due_date"] = updates.due_date
            fields["due_date_source"] = (
                updates.due_date_source.value
                if updates.due_date_source is not None
                else DueDateSource.USER.value
            )
        elif updates.due_date_source is not None:
            fields["due_date_source"] = updates.due_date_source.value

        if not fields:
            return existing

        fields["updated_at"] = utc_now_iso()
        if not set(fields).issubset(_TASK_UPDATE_COLUMNS):
            raise ValueError("Invalid task update column.")
        set_clause = ", ".join(f"{col} = ?" for col in fields)
        params = list(fields.values()) + [task_id]

        with self.db.connect() as conn:
            conn.execute(f"UPDATE tasks SET {set_clause} WHERE id = ?", params)
        return self.get_task(task_id)

    def complete_task(self, task_id: int) -> Task | None:
        return self.update_task(task_id, TaskUpdate(status=TaskStatus.COMPLETED))

    def delete_task(self, task_id: int) -> bool:
        with self.db.connect() as conn:
            cursor = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cursor.rowcount > 0

    def find_duplicate_task(
        self,
        title: str,
        *,
        source_hash: str | None = None,
        due_date: str | None = None,
    ) -> Task | None:
        """Detect an existing task matching the same source/title or title+deadline."""
        target_title = normalize_text(title)
        if not target_title:
            return None

        with self.db.connect() as conn:
            if source_hash:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE source_hash = ?",
                    (source_hash,),
                ).fetchall()
                for row in rows:
                    if normalize_text(row["title"]) == target_title:
                        return self._row_to_task(row)

            rows = conn.execute(
                "SELECT * FROM tasks WHERE status != ?",
                (TaskStatus.COMPLETED.value,),
            ).fetchall()

        for row in rows:
            if normalize_text(row["title"]) != target_title:
                continue
            if due_date is None and row["due_date"] is None:
                return self._row_to_task(row)
            if due_date is not None and row["due_date"] == due_date:
                return self._row_to_task(row)
        return None

    # ------------------------------------------------------------------
    # Memories
    # ------------------------------------------------------------------
    def create_memory(self, payload: MemoryCreate) -> Memory:
        now = utc_now_iso()
        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO memories (category, content, importance, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (payload.category.value, payload.content, payload.importance, now),
            )
            memory_id = int(cursor.lastrowid)
        created = self.get_memory(memory_id)
        assert created is not None
        return created

    def get_memory(self, memory_id: int) -> Memory | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def list_memories(self, *, category: MemoryCategory | None = None) -> list[Memory]:
        if category is not None:
            sql = """
                SELECT * FROM memories
                WHERE category = ?
                ORDER BY importance DESC, id DESC
            """
            params: tuple[Any, ...] = (category.value,)
        else:
            sql = "SELECT * FROM memories ORDER BY importance DESC, id DESC"
            params = ()

        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self.db.connect() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Action logs
    # ------------------------------------------------------------------
    def create_action_log(self, payload: ActionLogCreate) -> ActionLog:
        now = utc_now_iso()
        serialized = json.dumps(payload.action_data, ensure_ascii=False, sort_keys=True)
        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO action_logs (
                    action_type, action_data, approval_status,
                    execution_status, result_summary, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.action_type,
                    serialized,
                    payload.approval_status.value,
                    payload.execution_status.value,
                    payload.result_summary,
                    now,
                ),
            )
            log_id = int(cursor.lastrowid)
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM action_logs WHERE id = ?", (log_id,)).fetchone()
        assert row is not None
        return self._row_to_action_log(row)

    def update_action_log(
        self,
        log_id: int,
        *,
        approval_status: ApprovalStatus | None = None,
        execution_status: ExecutionStatus | None = None,
        result_summary: str | None = None,
        action_data: dict[str, Any] | None = None,
    ) -> ActionLog | None:
        fields: dict[str, Any] = {}
        if approval_status is not None:
            fields["approval_status"] = approval_status.value
        if execution_status is not None:
            fields["execution_status"] = execution_status.value
        if result_summary is not None:
            fields["result_summary"] = result_summary
        if action_data is not None:
            fields["action_data"] = json.dumps(action_data, ensure_ascii=False, sort_keys=True)

        if fields:
            if not set(fields).issubset(_LOG_UPDATE_COLUMNS):
                raise ValueError("Invalid action log update column.")
            set_clause = ", ".join(f"{col} = ?" for col in fields)
            params = list(fields.values()) + [log_id]
            with self.db.connect() as conn:
                conn.execute(f"UPDATE action_logs SET {set_clause} WHERE id = ?", params)

        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM action_logs WHERE id = ?", (log_id,)).fetchone()
        return self._row_to_action_log(row) if row else None

    def get_action_log(self, log_id: int) -> ActionLog | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM action_logs WHERE id = ?", (log_id,)).fetchone()
        return self._row_to_action_log(row) if row else None

    def list_pending_approvals(self) -> list[ActionLog]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM action_logs
                WHERE approval_status = ?
                ORDER BY id ASC
                """,
                (ApprovalStatus.PENDING.value,),
            ).fetchall()
        return [self._row_to_action_log(row) for row in rows]

    def list_action_logs(self, limit: int = 50) -> list[ActionLog]:
        safe_limit = max(1, min(limit, 500))
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM action_logs ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [self._row_to_action_log(row) for row in rows]

    # ------------------------------------------------------------------
    # Task Action Plans
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_plan(row: sqlite3.Row) -> TaskActionPlan:
        raw_steps = json.loads(row["steps_json"] or "[]")
        raw_resources = json.loads(row["resources_json"] or "[]")
        return TaskActionPlan(
            task_id=row["task_id"],
            summary=row["summary"],
            estimated_minutes=row["estimated_minutes"],
            steps=[PlanStep.model_validate(s) for s in raw_steps],
            resources=[PlanResource.model_validate(r) for r in raw_resources],
            model=row["model"],
            latency_ms=row["latency_ms"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def save_task_plan(self, plan: TaskActionPlan) -> TaskActionPlan:
        now = utc_now_iso()
        existing = self.get_task_plan(plan.task_id)
        created_at = existing.created_at if existing else (plan.created_at or now)
        steps_json = json.dumps([s.model_dump(mode="json") for s in plan.steps], ensure_ascii=False)
        resources_json = json.dumps(
            [r.model_dump(mode="json") for r in plan.resources], ensure_ascii=False
        )
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO task_plans (
                    task_id, summary, estimated_minutes, steps_json, resources_json,
                    model, latency_ms, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    summary = excluded.summary,
                    estimated_minutes = excluded.estimated_minutes,
                    steps_json = excluded.steps_json,
                    resources_json = excluded.resources_json,
                    model = excluded.model,
                    latency_ms = excluded.latency_ms,
                    updated_at = excluded.updated_at
                """,
                (
                    plan.task_id,
                    plan.summary,
                    plan.estimated_minutes,
                    steps_json,
                    resources_json,
                    plan.model,
                    plan.latency_ms,
                    created_at,
                    now,
                ),
            )
        saved = self.get_task_plan(plan.task_id)
        assert saved is not None
        return saved

    def get_task_plan(self, task_id: int) -> TaskActionPlan | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM task_plans WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._row_to_plan(row) if row else None

    def list_plan_progress(self) -> dict[int, dict[str, int]]:
        """Return `{task_id: {'done': n, 'total': m}}` for all saved plans."""
        with self.db.connect() as conn:
            rows = conn.execute("SELECT task_id, steps_json FROM task_plans").fetchall()
        progress: dict[int, dict[str, int]] = {}
        for row in rows:
            steps = json.loads(row["steps_json"] or "[]")
            done = sum(1 for s in steps if isinstance(s, dict) and s.get("done"))
            progress[int(row["task_id"])] = {"done": done, "total": len(steps)}
        return progress
