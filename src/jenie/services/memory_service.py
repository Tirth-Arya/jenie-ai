"""Selective persistent memory and conversation history service."""

from __future__ import annotations

from jenie.memory.models import (
    ConversationMessage,
    Memory,
    MemoryCategory,
    MemoryCreate,
    MessageRole,
    normalize_text,
)
from jenie.memory.repository import MemoryRepository
from jenie.memory.retrieval import rank_memories


class MemoryService:
    """High-level interface for selective memory storage and context retrieval."""

    def __init__(self, repository: MemoryRepository) -> None:
        self.repo = repository

    def remember(
        self,
        content: str,
        *,
        category: MemoryCategory = MemoryCategory.GENERAL,
        importance: int = 3,
    ) -> tuple[Memory, bool]:
        """Store a useful fact unless an equivalent memory already exists.

        Returns `(memory, created_flag)`.
        """
        payload = MemoryCreate(category=category, content=content, importance=importance)
        normalized_new = normalize_text(payload.content)
        for existing in self.repo.list_memories(category=payload.category):
            if normalize_text(existing.content) == normalized_new:
                return existing, False
        return self.repo.create_memory(payload), True

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        category: MemoryCategory | None = None,
        require_match: bool = False,
    ) -> list[Memory]:
        """Retrieve the most relevant saved memories for a query."""
        candidates = self.repo.list_memories(category=category)
        return rank_memories(query, candidates, limit=limit, require_match=require_match)

    def list_memories(self, *, category: MemoryCategory | None = None) -> list[Memory]:
        return self.repo.list_memories(category=category)

    def forget(self, memory_id: int) -> bool:
        return self.repo.delete_memory(memory_id)

    def record_message(self, role: MessageRole, content: str) -> ConversationMessage:
        return self.repo.add_message(role, content)

    def recent_messages(self, limit: int = 20) -> list[ConversationMessage]:
        return self.repo.list_recent_messages(limit=limit)

    def clear_conversation(self) -> int:
        return self.repo.clear_conversations()
