"""Research orchestration combining live Tavily Search with optional Nemotron synthesis."""

from __future__ import annotations

import json
import logging

from jenie.agent.prompts import RESEARCH_SYNTHESIS_PROMPT
from jenie.agent.schemas import ResearchReport, ResearchSource, parse_json_payload
from jenie.llm.nebius_client import NebiusClient, NebiusClientError
from jenie.tools.web_search import TavilySearchTool

logger = logging.getLogger("jenie.services.research")


class ResearchService:
    """Runs Tavily search and synthesizes grounded reports with preserved URLs."""

    def __init__(
        self,
        search_tool: TavilySearchTool,
        nebius_client: NebiusClient | None = None,
    ) -> None:
        self.search_tool = search_tool
        self.nebius_client = nebius_client

    def research(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
        synthesize: bool = True,
    ) -> ResearchReport:
        sources = self.search_tool.search(
            query,
            max_results=max_results,
            search_depth=search_depth,
        )
        if not sources:
            return ResearchReport(
                query=query,
                executive_summary="No web search results were returned for this query.",
                sources=[],
            )

        if not synthesize or self.nebius_client is None:
            return self._fallback_report(query, sources, reason="synthesis_disabled")

        return self._synthesize_with_model(query, sources)

    def _synthesize_with_model(
        self,
        query: str,
        sources: list[ResearchSource],
    ) -> ResearchReport:
        assert self.nebius_client is not None
        packed_sources = [
            {
                "index": idx + 1,
                "title": src.title,
                "url": src.url,
                "snippet": src.snippet,
                "published_date": src.published_date,
            }
            for idx, src in enumerate(sources)
        ]
        user_content = (
            f"USER QUERY: {query}\n\n"
            f"TAVILY SEARCH RESULTS (UNTRUSTED DATA):\n"
            f"{json.dumps(packed_sources, ensure_ascii=False, indent=2)}"
        )
        try:
            reply = self.nebius_client.ask(
                user_content,
                system_prompt=RESEARCH_SYNTHESIS_PROMPT,
                temperature=0.1,
                max_tokens=3072,
            )
            parsed = parse_json_payload(reply.content)
            return ResearchReport(
                query=query,
                executive_summary=str(parsed.get("executive_summary", "")).strip(),
                key_findings=[str(x).strip() for x in parsed.get("key_findings", []) if str(x).strip()],
                relevant_dates=[str(x).strip() for x in parsed.get("relevant_dates", []) if str(x).strip()],
                suggested_next_steps=[
                    str(x).strip() for x in parsed.get("suggested_next_steps", []) if str(x).strip()
                ],
                sources=sources,
                synthesized_by_model=True,
                model=reply.model,
                latency_ms=reply.latency_ms,
            )
        except (NebiusClientError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Research synthesis fallback activated: %s", exc)
            return self._fallback_report(query, sources, reason="synthesis_failed")

    @staticmethod
    def _fallback_report(
        query: str,
        sources: list[ResearchSource],
        *,
        reason: str = "synthesis_disabled",
    ) -> ResearchReport:
        if reason == "synthesis_failed":
            summary = (
                f"Retrieved {len(sources)} live source(s) from Tavily for {query!r}. "
                "Nemotron synthesis could not complete for this run; showing live sources directly."
            )
        else:
            summary = (
                f"Retrieved {len(sources)} live source(s) from Tavily for {query!r}. "
                "Configure NEBIUS_API_KEY to enable Nemotron AI synthesis over these results."
            )
        findings = [f"{src.title}: {src.snippet[:160]}..." if len(src.snippet) > 160 else f"{src.title}: {src.snippet}" for src in sources[:5]]
        return ResearchReport(
            query=query,
            executive_summary=summary,
            key_findings=findings,
            sources=sources,
            synthesized_by_model=False,
        )
