"""Tests for Tavily search, research service, image tool, daily brief, registry, and orchestrator."""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import MagicMock

import pytest

from jenie.agent.context_builder import ContextBuilder
from jenie.agent.orchestrator import AgentOrchestrator
from jenie.config import Settings
from jenie.llm.multimodal import generate_sample_screenshot
from jenie.llm.nebius_client import LLMResponse, ToolCallInfo
from jenie.memory.database import Database
from jenie.memory.models import MemoryCategory, TaskCreate, TaskPriority
from jenie.memory.repository import MemoryRepository
from jenie.services.approval_service import ApprovalService
from jenie.services.memory_service import MemoryService
from jenie.services.research_service import ResearchService
from jenie.services.task_service import TaskService
from jenie.tools.daily_brief import DailyBriefTool
from jenie.tools.image_analysis import ImageAnalysisTool
from jenie.tools.registry import ToolError
from jenie.tools.task_tools import build_default_registry
from jenie.tools.web_search import TavilySearchTool, WebSearchError
from jenie.utils.formatting import build_daily_brief_panel, build_extraction_preview_table, build_research_panel


def _make_services(tmp_path):
    db = Database(tmp_path / "tools.db")
    db.initialize()
    repo = MemoryRepository(db)
    mem = MemoryService(repo)
    tasks = TaskService(repo)
    approval = ApprovalService(repo, tasks)
    return repo, mem, tasks, approval


def _fake_llm_response(content: str, tool_calls: list[ToolCallInfo] | None = None) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="nvidia/Nemotron-3.5-Super-VL",
        base_url="https://api.tokenfactory.nebius.com/v1/",
        latency_ms=120.0,
        total_tokens=45,
        tool_calls=tool_calls or [],
    )


def test_tavily_search_normalizes_sources_and_errors_without_key() -> None:
    with pytest.raises(WebSearchError):
        TavilySearchTool(Settings(tavily_api_key="")).search("python agents")

    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {
        "results": [
            {
                "title": "Python Docs",
                "url": "https://docs.python.org/3/",
                "content": "Official Python 3 documentation.",
                "score": 0.98,
                "published_date": "2026-10-01",
            },
            {"title": "Missing URL should skip", "url": ""},
        ]
    }
    tool = TavilySearchTool(Settings(tavily_api_key="tvly_test_12345"), client=mock_tavily)
    sources = tool.search("python docs", max_results=3)

    assert len(sources) == 1
    assert sources[0].title == "Python Docs"
    assert sources[0].url == "https://docs.python.org/3/"


def test_research_service_synthesizes_and_preserves_urls() -> None:
    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {
        "results": [
            {
                "title": "Nemotron Overview",
                "url": "https://build.nvidia.com/example",
                "content": "Multimodal model with vision and tool calling.",
            }
        ]
    }
    search_tool = TavilySearchTool(Settings(tavily_api_key="tvly_test_12345"), client=mock_tavily)

    mock_nebius = MagicMock()
    mock_nebius.ask.return_value = _fake_llm_response(
        json.dumps(
            {
                "executive_summary": "Nemotron supports vision and tool calling.",
                "key_findings": ["Native multimodal understanding"],
                "relevant_dates": [],
                "suggested_next_steps": ["Test with a sample screenshot"],
            }
        )
    )
    service = ResearchService(search_tool, nebius_client=mock_nebius)
    report = service.research("Nemotron Super VL")

    assert report.synthesized_by_model is True
    assert report.sources[0].url == "https://build.nvidia.com/example"
    assert build_research_panel(report).border_style == "green"


def test_image_analysis_tool_parses_structured_response(tmp_path) -> None:
    sample = generate_sample_screenshot(tmp_path / "sample.png", variant="assignments")
    mock_nebius = MagicMock()
    mock_nebius.chat.return_value = _fake_llm_response(
        json.dumps(
            {
                "source_type": "assignment_announcement",
                "extracted_text": "DBMS Assignment 3 due 2027-01-05",
                "key_facts": ["DBMS Assignment 3 is High priority"],
                "items": [
                    {
                        "title": "DBMS Assignment 3",
                        "deadline": "2027-01-05",
                        "priority": "high",
                        "category": "study",
                        "confidence": 0.96,
                    },
                    {
                        "title": "Optional Reading Group",
                        "deadline": "TBD",
                        "priority": "low",
                        "category": "study",
                        "confidence": 0.7,
                    },
                ],
                "missing_or_uncertain": [],
                "summary": "Found 2 items from the announcements screenshot.",
            }
        )
    )

    result = ImageAnalysisTool(mock_nebius).analyze(sample)
    assert result.has_actionable_tasks is True
    assert result.items[0].deadline == "2027-01-05"
    assert result.items[1].deadline is None
    assert result.items[1].uncertain is True
    assert result.source_hash is not None
    assert build_extraction_preview_table(result).row_count == 2


def test_tool_registry_blocks_unknown_tools_and_bad_args(tmp_path) -> None:
    _, mem, tasks, approval = _make_services(tmp_path)
    brief = DailyBriefTool(tasks, mem)
    registry = build_default_registry(
        task_service=tasks,
        memory_service=mem,
        approval_service=approval,
        daily_brief_tool=brief,
        confirm_fn=lambda _: False,
    )

    with pytest.raises(ToolError):
        registry.execute("run_shell", {"command": "rm -rf /"})

    with pytest.raises(ToolError):
        registry.execute("get_tasks", "{invalid json")

    rejected = registry.execute("create_task", {"title": "Blocked task"})
    assert rejected["approval_status"] == "rejected"
    assert tasks.list_tasks() == []


def test_daily_brief_tool_grounded_in_saved_data(tmp_path) -> None:
    _, mem, tasks, _ = _make_services(tmp_path)
    tasks.create_task(
        TaskCreate(title="Complete DBMS Assignment", priority=TaskPriority.HIGH, due_date="2027-01-05")
    )
    mem.remember("Prefers studying DBMS in the morning.", category=MemoryCategory.PREFERENCE, importance=4)

    brief = DailyBriefTool(tasks, mem).generate(today=date(2027, 1, 5), use_ai=False)
    assert len(brief.due_today) == 1
    assert "Complete DBMS Assignment" in brief.suggestion
    assert build_daily_brief_panel(brief).border_style == "cyan"


def test_orchestrator_executes_tool_call_and_persists_turn(tmp_path) -> None:
    _, mem, tasks, approval = _make_services(tmp_path)
    tasks.create_task(TaskCreate(title="Python Practical", priority=TaskPriority.HIGH, due_date="2027-01-08"))
    brief = DailyBriefTool(tasks, mem)
    registry = build_default_registry(
        task_service=tasks,
        memory_service=mem,
        approval_service=approval,
        daily_brief_tool=brief,
        confirm_fn=lambda _: True,
    )

    mock_nebius = MagicMock()
    mock_nebius.chat.side_effect = [
        _fake_llm_response(
            "",
            tool_calls=[ToolCallInfo(id="call_1", name="get_tasks", arguments_json='{"include_completed": false}')],
        ),
        _fake_llm_response("You have 1 active task: Python Practical (due 2027-01-08)."),
    ]

    orchestrator = AgentOrchestrator(
        nebius_client=mock_nebius,
        context_builder=ContextBuilder(tasks, mem),
        memory_service=mem,
        tool_registry=registry,
    )
    turn = orchestrator.run_turn("What tasks do I have?")

    assert turn.tools_used == ["get_tasks"]
    assert turn.steps == 2
    assert "Python Practical" in turn.content
    assert len(mem.recent_messages(limit=10)) == 2
