"""Live Tavily web search wrapper preserving original source URLs and titles."""

from __future__ import annotations

from typing import Any

from tavily import TavilyClient

from jenie.agent.schemas import ResearchSource
from jenie.config import Settings


class WebSearchError(RuntimeError):
    """Raised when Tavily search is unconfigured or fails."""


class TavilySearchTool:
    """Thin, safe runtime wrapper around the Tavily Python SDK."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.is_tavily_configured():
            raise WebSearchError(
                "TAVILY_API_KEY is missing or still set to a placeholder in .env."
            )
        self._client = TavilyClient(api_key=self.settings.tavily_api_key)
        return self._client

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[ResearchSource]:
        """Run a live Tavily search and normalize returned sources."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise WebSearchError("Search query cannot be empty.")

        safe_max = max(1, min(int(max_results), 10))
        safe_depth = search_depth if search_depth in {"basic", "advanced"} else "basic"

        client = self._get_client()
        try:
            response = client.search(
                query=cleaned_query,
                search_depth=safe_depth,
                max_results=safe_max,
            )
        except WebSearchError:
            raise
        except Exception as exc:
            raise WebSearchError(f"Tavily search failed: {exc}") from exc

        raw_results = response.get("results", []) if isinstance(response, dict) else []
        sources: list[ResearchSource] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", "")).strip()
            title = str(item.get("title", "")).strip() or url or "Untitled source"
            if not url:
                continue
            snippet = str(item.get("content", "")).strip()
            score = item.get("score")
            published_date = item.get("published_date")
            sources.append(
                ResearchSource(
                    title=title,
                    url=url,
                    snippet=snippet[:600],
                    score=float(score) if isinstance(score, (int, float)) else None,
                    published_date=str(published_date) if published_date else None,
                )
            )
        return sources
