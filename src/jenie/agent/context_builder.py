"""Context assembly from saved tasks, selective memories, and recent chat history."""

from __future__ import annotations

from datetime import date

from jenie.memory.models import Memory, Task
from jenie.services.memory_service import MemoryService
from jenie.services.task_service import TaskService
from jenie.utils.dates import format_due_date, local_today


class ContextBuilder:
    """Builds compact, grounded context snapshots for Nemotron."""

    def __init__(self, task_service: TaskService, memory_service: MemoryService) -> None:
        self.task_service = task_service
        self.memory_service = memory_service

    def build_context_block(
        self,
        query: str,
        *,
        today: date | None = None,
        max_tasks: int = 12,
        max_memories: int = 6,
    ) -> str:
        ref = today or local_today()
        active_tasks = self.task_service.list_tasks(include_completed=False)[:max_tasks]
        recalled_memories = self.memory_service.recall(query, limit=max_memories)

        lines = [f"CURRENT DATE: {ref.isoformat()}"]
        lines.append("\nACTIVE SAVED TASKS:")
        if not active_tasks:
            lines.append("- (none)")
        else:
            for task in active_tasks:
                lines.append(self._format_task(task, ref))

        lines.append("\nRELEVANT SAVED MEMORIES:")
        if not recalled_memories:
            lines.append("- (none)")
        else:
            for mem in recalled_memories:
                lines.append(self._format_memory(mem))

        return "\n".join(lines)

    @staticmethod
    def _format_task(task: Task, ref: date) -> str:
        due = format_due_date(task.due_date, today=ref)
        due_src = f" [{task.due_date_source.value}]" if task.due_date and task.due_date_source else ""
        return (
            f"- [#{task.id}] {task.title} | priority={task.priority.value} "
            f"| status={task.status.value} | category={task.category.value} "
            f"| due={due}{due_src}"
        )

    @staticmethod
    def _format_memory(mem: Memory) -> str:
        return f"- ({mem.category.value}, imp={mem.importance}) {mem.content}"
