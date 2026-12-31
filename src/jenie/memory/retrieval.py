"""Deterministic keyword + importance + recency memory retrieval."""

from __future__ import annotations

import re

from jenie.memory.models import Memory

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "should",
    "that",
    "the",
    "this",
    "to",
    "today",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}


def tokenize(text: str) -> set[str]:
    """Extract lowercase content tokens excluding common stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS}


def rank_memories(
    query: str,
    memories: list[Memory],
    *,
    limit: int = 5,
    require_match: bool = False,
) -> list[Memory]:
    """Rank memories using keyword overlap, importance score, and recency."""
    if not memories or limit <= 0:
        return []

    query_tokens = tokenize(query)
    max_id = max(mem.id for mem in memories) or 1

    scored: list[tuple[float, Memory]] = []
    for mem in memories:
        mem_tokens = tokenize(f"{mem.category.value} {mem.content}")
        overlap = len(query_tokens & mem_tokens)
        if require_match and query_tokens and overlap == 0:
            continue

        lexical_score = (overlap / len(query_tokens)) if query_tokens else 0.0
        importance_score = mem.importance / 5.0
        recency_score = mem.id / max_id

        total = (lexical_score * 3.0) + (importance_score * 1.0) + (recency_score * 0.25)
        scored.append((total, mem))

    scored.sort(key=lambda item: (item[0], item[1].importance, item[1].id), reverse=True)
    return [mem for _, mem in scored[:limit]]
