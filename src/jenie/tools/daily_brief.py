"""Daily intelligence briefing grounded in real SQLite tasks and memories."""

from __future__ import annotations

from datetime import date

from jenie.agent.prompts import DAILY_BRIEF_PROMPT
from jenie.agent.schemas import DailyBrief
from jenie.llm.nebius_client import NebiusClient, NebiusClientError
from jenie.services.memory_service import MemoryService
from jenie.services.task_service import TaskService
from jenie.utils.dates import format_due_date, local_today


class DailyBriefTool:
    """Combines saved tasks, deadlines, and memories into a prioritized daily briefing."""

    def __init__(
        self,
        task_service: TaskService,
        memory_service: MemoryService,
        nebius_client: NebiusClient | None = None,
    ) -> None:
        self.task_service = task_service
        self.memory_service = memory_service
        self.nebius_client = nebius_client

    def generate(
        self,
        *,
        today: date | None = None,
        upcoming_days: int = 7,
        use_ai: bool = True,
    ) -> DailyBrief:
        ref = today or local_today()
        buckets = self.task_service.bucket_for_daily_brief(
            today=ref,
            upcoming_days=upcoming_days,
        )
        memories = self.memory_service.recall("daily priorities deadline project", limit=4)
        memory_texts = [mem.content for mem in memories]

        suggestion = self._deterministic_suggestion(buckets, ref)
        ai_enhanced = False
        model_name: str | None = None

        if use_ai and self.nebius_client is not None and (
            buckets.overdue or buckets.due_today or buckets.upcoming or buckets.no_deadline
        ):
            ai_text, model_name = self._ai_suggestion(buckets, memory_texts, ref)
            if ai_text:
                suggestion = ai_text
                ai_enhanced = True

        return DailyBrief(
            date=ref.isoformat(),
            overdue=buckets.overdue,
            due_today=buckets.due_today,
            upcoming=buckets.upcoming,
            no_deadline=buckets.no_deadline,
            completed=buckets.completed[:5],
            relevant_memories=memory_texts,
            suggestion=suggestion,
            ai_enhanced=ai_enhanced,
            model=model_name,
        )

    @staticmethod
    def _deterministic_suggestion(buckets, ref: date) -> str:
        if buckets.overdue:
            first = buckets.overdue[0]
            return (
                f"Start with overdue task '{first.title}' "
                f"({format_due_date(first.due_date, today=ref)}) before moving on to newer items."
            )
        if buckets.due_today:
            first = buckets.due_today[0]
            return (
                f"Focus first on '{first.title}' (due today, priority {first.priority.value})."
            )
        if buckets.upcoming:
            first = buckets.upcoming[0]
            return (
                f"Nothing is overdue or due today. Next upcoming deadline is '{first.title}' "
                f"({format_due_date(first.due_date, today=ref)})."
            )
        if buckets.no_deadline:
            first = buckets.no_deadline[0]
            return (
                f"No deadlines are set right now. Consider tackling '{first.title}' "
                "or adding a deadline so it can be prioritized."
            )
        return "You have no active saved tasks yet. Add one or analyze a screenshot to get started."

    def _ai_suggestion(
        self,
        buckets,
        memory_texts: list[str],
        ref: date,
    ) -> tuple[str | None, str | None]:
        assert self.nebius_client is not None
        lines = [f"DATE: {ref.isoformat()}"]
        for label, items in (
            ("OVERDUE", buckets.overdue),
            ("DUE TODAY", buckets.due_today),
            ("UPCOMING (7d)", buckets.upcoming),
            ("NO DEADLINE", buckets.no_deadline[:5]),
        ):
            if items:
                lines.append(f"\n{label}:")
                for t in items:
                    lines.append(
                        f"- {t.title} (priority={t.priority.value}, "
                        f"due={format_due_date(t.due_date, today=ref)})"
                    )
        if memory_texts:
            lines.append("\nMEMORIES:")
            for m in memory_texts:
                lines.append(f"- {m}")

        try:
            reply = self.nebius_client.ask(
                "\n".join(lines),
                system_prompt=DAILY_BRIEF_PROMPT,
                temperature=0.2,
                max_tokens=1024,
            )
            return reply.content.strip() or None, reply.model
        except NebiusClientError:
            return None, None
