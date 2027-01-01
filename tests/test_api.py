"""Tests for Phase B local FastAPI backend bridge."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from jenie.api.app import create_app
from jenie.api.dependencies import build_app_state
from jenie.config import Settings
from jenie.llm.multimodal import generate_sample_screenshot
from jenie.llm.nebius_client import LLMResponse, ToolCallInfo
from jenie.tools.web_search import TavilySearchTool


def _make_client(tmp_path, *, mock_nebius=None, mock_tavily=None) -> TestClient:
    settings = Settings(
        nebius_api_key="neb_super_secret_key_9999" if mock_nebius else "",
        tavily_api_key="tvly_super_secret_key_8888" if mock_tavily else "",
        database_path=tmp_path / "api_test.db",
        upload_path=tmp_path / "uploads",
    )
    search_tool = TavilySearchTool(settings, client=mock_tavily) if mock_tavily else None
    state = build_app_state(settings, nebius_client=mock_nebius, search_tool=search_tool)
    return TestClient(create_app(state=state))


def _fake_llm(content: str, tool_calls: list[ToolCallInfo] | None = None) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="nvidia/Nemotron-3.5-Super-VL",
        base_url="https://api.tokenfactory.nebius.com/v1/",
        latency_ms=110.0,
        total_tokens=42,
        tool_calls=tool_calls or [],
    )


def test_health_masks_secrets_and_reports_status(tmp_path) -> None:
    client = _make_client(tmp_path, mock_nebius=MagicMock())
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["nebius_configured"] is True
    assert "neb_super_secret_key_9999" not in res.text
    assert body["nebius_key_preview"] == "neb_...9999"


def test_task_queue_approve_and_reject_lifecycle(tmp_path) -> None:
    client = _make_client(tmp_path)

    # Create queues into pending approvals (never saves silently)
    r1 = client.post("/api/tasks", json={"title": "Review DBMS Notes", "priority": "high", "due_date": "2027-01-05"})
    assert r1.status_code == 200
    assert r1.json()["queued"] is True
    approval_id = r1.json()["approval"]["id"]
    assert client.get("/api/tasks").json() == []

    # Approve executes and persists task
    approved = client.post(f"/api/approvals/{approval_id}/approve")
    assert approved.status_code == 200
    assert approved.json()["execution_status"] == "successful"
    tasks = client.get("/api/tasks").json()
    assert len(tasks) == 1
    task_id = tasks[0]["id"]

    # Queue delete, then reject -> task stays intact!
    del_q = client.delete(f"/api/tasks/{task_id}")
    del_approval_id = del_q.json()["approval"]["id"]
    rejected = client.post(f"/api/approvals/{del_approval_id}/reject")
    assert rejected.json()["approval_status"] == "rejected"
    assert len(client.get("/api/tasks").json()) == 1

    # Complete via approval queue
    comp_q = client.post(f"/api/tasks/{task_id}/complete")
    comp_id = comp_q.json()["approval"]["id"]
    client.post(f"/api/approvals/{comp_id}/approve")
    assert client.get("/api/tasks").json()[0]["status"] == "completed"


def test_memories_today_and_logs(tmp_path) -> None:
    client = _make_client(tmp_path)
    mem_res = client.post(
        "/api/memories",
        json={"content": "Prefers purple dark theme", "category": "preference", "importance": 4},
    )
    assert mem_res.status_code == 200
    assert mem_res.json()["created"] is True

    found = client.get("/api/memories", params={"q": "purple theme"}).json()
    assert len(found) == 1

    today_res = client.get("/api/today", params={"ai": "false"})
    assert today_res.status_code == 200
    assert "suggestion" in today_res.json()


def test_analyze_image_upload_queues_approvals_and_rejects_bad_ext(tmp_path) -> None:
    mock_nebius = MagicMock()
    mock_nebius.chat.return_value = _fake_llm(
        json.dumps(
            {
                "source_type": "assignment_announcement",
                "extracted_text": "DBMS Assignment 3 due 2027-01-05",
                "key_facts": [],
                "items": [
                    {
                        "title": "DBMS Assignment 3",
                        "deadline": "2027-01-05",
                        "priority": "high",
                        "category": "study",
                        "confidence": 0.95,
                    }
                ],
                "missing_or_uncertain": [],
                "summary": "Found 1 assignment.",
            }
        )
    )
    client = _make_client(tmp_path, mock_nebius=mock_nebius)

    bad = client.post(
        "/api/analyze-image",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad.status_code == 400

    sample_path = generate_sample_screenshot(tmp_path / "sample.png")
    with sample_path.open("rb") as handle:
        ok = client.post(
            "/api/analyze-image",
            files={"file": ("sample.png", handle, "image/png")},
        )
    assert ok.status_code == 200
    body = ok.json()
    assert len(body["queued_approvals"]) == 1
    assert len(client.get("/api/approvals").json()) == 1


def test_search_and_chat_queue_mutating_tool_call(tmp_path) -> None:
    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {
        "results": [{"title": "FastAPI Docs", "url": "https://fastapi.tiangolo.com/", "content": "Modern web APIs."}]
    }
    mock_nebius = MagicMock()
    mock_nebius.ask.return_value = _fake_llm(
        json.dumps(
            {
                "executive_summary": "FastAPI builds Python APIs.",
                "key_findings": ["OpenAPI support"],
                "relevant_dates": [],
                "suggested_next_steps": ["Add routes"],
            }
        )
    )
    mock_nebius.chat.side_effect = [
        _fake_llm(
            "",
            tool_calls=[
                ToolCallInfo(
                    id="call_1",
                    name="create_task",
                    arguments_json='{"title": "Clean Gmail Inbox", "priority": "medium", "category": "personal"}',
                )
            ],
        ),
        _fake_llm("I queued 'Clean Gmail Inbox' in your Approval Inbox."),
    ]
    client = _make_client(tmp_path, mock_nebius=mock_nebius, mock_tavily=mock_tavily)

    search_res = client.post("/api/search", json={"query": "FastAPI docs"})
    assert search_res.status_code == 200
    assert search_res.json()["sources"][0]["url"] == "https://fastapi.tiangolo.com/"

    chat_res = client.post("/api/chat", json={"message": "Add a task to clean my Gmail inbox"})
    assert chat_res.status_code == 200
    assert len(chat_res.json()["queued_approvals"]) == 1
    # Only ONE pending row — no duplicate rejected row!
    approvals = client.get("/api/approvals").json()
    assert len(approvals) == 1
    assert approvals[0]["approval_status"] == "pending"
    assert client.get("/api/tasks").json() == []


def test_desktop_gui_static_assets_and_analyze_sample_route(tmp_path) -> None:
    mock_nebius = MagicMock()
    mock_nebius.chat.return_value = _fake_llm(
        json.dumps(
            {
                "source_type": "assignment_announcement",
                "extracted_text": "DBMS Assignment 3 due 2027-01-05",
                "key_facts": [],
                "items": [
                    {
                        "title": "DBMS Assignment 3",
                        "deadline": "2027-01-05",
                        "priority": "high",
                        "category": "study",
                        "confidence": 0.95,
                    }
                ],
                "missing_or_uncertain": [],
                "summary": "Demo sample parsed.",
            }
        )
    )
    client = _make_client(tmp_path, mock_nebius=mock_nebius)

    root = client.get("/")
    assert root.status_code == 200
    assert "jenie" in root.text.lower()
    assert "/static/styles.css" in root.text

    css = client.get("/static/styles.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200 and "#0a070d" in css.text and "#681f47" in css.text
    assert js.status_code == 200 and "/api/analyze-sample" in js.text

    sample_res = client.post("/api/analyze-sample")
    assert sample_res.status_code == 200
    assert len(sample_res.json()["queued_approvals"]) == 1

    # Verify security headers are applied on localhost responses
    assert root.headers.get("x-content-type-options") == "nosniff"
    assert root.headers.get("x-frame-options") == "DENY"
    assert root.headers.get("referrer-policy") == "no-referrer"
