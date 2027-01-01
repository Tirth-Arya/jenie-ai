"""Tests for all 5 Hackathon Upgrades: inline edit, action plans, batch+PDF+collisions, .ics, traces."""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from PIL import Image

from jenie.api.app import create_app
from jenie.api.dependencies import build_app_state
from jenie.config import Settings
from jenie.llm.multimodal import generate_sample_screenshot, render_pdf_to_images
from jenie.llm.nebius_client import LLMResponse
from jenie.memory.models import DueDateSource, TaskCreate, TaskPriority
from jenie.tools.web_search import TavilySearchTool
from jenie.utils.calendar_export import export_tasks_to_ics


def _make_client(tmp_path, *, mock_nebius=None, mock_tavily=None) -> tuple[TestClient, object]:
    settings = Settings(
        nebius_api_key="neb_secret_upgrade_999" if mock_nebius else "",
        tavily_api_key="tvly_secret_upgrade_888" if mock_tavily else "",
        database_path=tmp_path / "upgrades.db",
        upload_path=tmp_path / "uploads",
    )
    search_tool = TavilySearchTool(settings, client=mock_tavily) if mock_tavily else None
    state = build_app_state(settings, nebius_client=mock_nebius, search_tool=search_tool)
    return TestClient(create_app(state=state)), state


def _fake_llm(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="nvidia/Nemotron-3.5-Super-VL",
        base_url="https://api.tokenfactory.nebius.com/v1/",
        latency_ms=150.0,
        total_tokens=90,
    )


def test_upgrade1_inline_edit_before_approve_resolves_tbd_date(tmp_path) -> None:
    client, _ = _make_client(tmp_path)
    queued = client.post(
        "/api/tasks",
        json={"title": "Optional Reading Group", "priority": "low", "category": "study"},
    ).json()
    log_id = queued["approval"]["id"]

    approved = client.post(
        f"/api/approvals/{log_id}/approve",
        json={
            "title": "Reading Group — LLM Agents",
            "due_date": "2027-01-15",
            "priority": "medium",
            "category": "project",
        },
    )
    assert approved.status_code == 200
    saved = approved.json()["data"]
    assert saved["title"] == "Reading Group — LLM Agents"
    assert saved["due_date"] == "2027-01-15"
    assert saved["due_date_source"] == DueDateSource.USER.value
    assert saved["priority"] == "medium"
    assert saved["category"] == "project"


def test_upgrade2_chained_action_plan_tavily_and_nemotron_with_step_toggle(tmp_path) -> None:
    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {
        "results": [
            {
                "title": "SQL Normalization Guide",
                "url": "https://example.com/dbms-3nf",
                "content": "Step-by-step 1NF, 2NF, 3NF normalization examples.",
            }
        ]
    }
    mock_nebius = MagicMock()
    mock_nebius.ask.return_value = _fake_llm(
        json.dumps(
            {
                "summary": "Review ER diagrams, apply 3NF, then test SQL queries.",
                "estimated_minutes": 75,
                "steps": [
                    {"step": "Sketch entities and primary keys", "minutes": 20},
                    {"step": "Normalize tables to 3NF", "minutes": 30},
                    {"step": "Verify SQL DDL and sample queries", "minutes": 25},
                ],
            }
        )
    )
    client, _ = _make_client(tmp_path, mock_nebius=mock_nebius, mock_tavily=mock_tavily)

    created = client.post(
        "/api/tasks",
        json={"title": "DBMS Assignment 3", "due_date": "2027-01-05", "priority": "high", "auto_approve": True},
    ).json()
    task_id = created["data"]["id"]

    plan_res = client.post(f"/api/tasks/{task_id}/plan")
    assert plan_res.status_code == 200
    plan = plan_res.json()
    assert len(plan["steps"]) == 3
    assert plan["estimated_minutes"] == 75
    assert plan["resources"][0]["url"] == "https://example.com/dbms-3nf"

    # Toggle step 0 -> done=True and verify persisted progress
    toggled = client.patch(f"/api/tasks/{task_id}/plan/steps/0").json()
    assert toggled["steps"][0]["done"] is True

    progress = client.get("/api/tasks/plans/progress").json()
    assert progress[str(task_id)] == {"done": 1, "total": 3}

    # Live trace captured both Tavily + Nemotron
    traces = client.get("/api/traces").json()
    assert any(t["workflow"] == "action_plan" for t in traces)


def test_upgrade3_batch_upload_pdf_render_and_collision_detector(tmp_path) -> None:
    # Verify real Pillow-generated PDF renders through pypdfium2
    pdf_path = tmp_path / "syllabus.pdf"
    Image.new("RGB", (600, 400), color=(248, 250, 252)).save(pdf_path, format="PDF")
    pages = render_pdf_to_images(pdf_path, tmp_path / "rendered")
    assert len(pages) == 1 and pages[0].exists()

    mock_nebius = MagicMock()
    mock_nebius.chat.side_effect = [
        _fake_llm(
            json.dumps(
                {
                    "source_type": "assignment_announcement",
                    "extracted_text": "DBMS Assignment due 2027-01-05",
                    "items": [
                        {
                            "title": "DBMS Assignment",
                            "deadline": "2027-01-05",
                            "priority": "high",
                            "category": "study",
                            "confidence": 0.95,
                        }
                    ],
                    "missing_or_uncertain": [],
                    "summary": "File 1 parsed.",
                }
            )
        ),
        _fake_llm(
            json.dumps(
                {
                    "source_type": "timetable",
                    "extracted_text": "OS Lab Quiz due 2027-01-05",
                    "items": [
                        {
                            "title": "OS Lab Quiz",
                            "deadline": "2027-01-05",
                            "priority": "high",
                            "category": "study",
                            "confidence": 0.92,
                        }
                    ],
                    "missing_or_uncertain": [],
                    "summary": "File 2 parsed.",
                }
            )
        ),
    ]
    client, state = _make_client(tmp_path, mock_nebius=mock_nebius)
    img1 = generate_sample_screenshot(tmp_path / "a.png")
    img2 = generate_sample_screenshot(tmp_path / "b.png")

    with img1.open("rb") as f1, img2.open("rb") as f2:
        res = client.post(
            "/api/analyze-batch",
            files=[
                ("files", ("a.png", f1, "image/png")),
                ("files", ("b.png", f2, "image/png")),
            ],
        )
    assert res.status_code == 200
    body = res.json()
    assert body["extraction"]["files_analyzed"] == 2
    assert len(body["queued_approvals"]) == 2
    # Both land on 2027-01-05 -> collision detected!
    assert any("collide" in w["headline"].lower() for w in body["workload_warnings"])

    # Also test 48h cluster detection directly
    state.task_service.create_task(TaskCreate(title="Exam A", due_date="2027-01-10", priority=TaskPriority.HIGH))
    state.task_service.create_task(TaskCreate(title="Exam B", due_date="2027-01-11", priority=TaskPriority.HIGH))
    cluster_warnings = state.task_service.detect_deadline_collisions(today=date(2027, 1, 1))
    assert any("48h" in w.headline for w in cluster_warnings)


def test_upgrade4_and_5_ics_calendar_export_and_trace_buffer(tmp_path) -> None:
    client, state = _make_client(tmp_path)
    state.task_service.create_task(
        TaskCreate(title="Complete DBMS Assignment", due_date="2027-01-05", priority=TaskPriority.HIGH)
    )
    state.task_service.create_task(TaskCreate(title="Undated brainstorm"))

    ics_res = client.get("/api/tasks/export.ics")
    assert ics_res.status_code == 200
    assert "text/calendar" in ics_res.headers["content-type"]
    text = ics_res.text
    assert "BEGIN:VCALENDAR" in text
    assert "DTSTART;VALUE=DATE:20270105" in text
    assert "SUMMARY:Complete DBMS Assignment" in text
    assert "Undated brainstorm" not in text

    # Direct helper check
    _, count = export_tasks_to_ics(state.task_service.list_tasks())
    assert count == 1

    # Trace buffer logged the export and exposes zero secrets
    traces_res = client.get("/api/traces")
    assert traces_res.status_code == 200
    assert any(t["workflow"] == "calendar_export" for t in traces_res.json())
    assert "neb_secret_upgrade_999" not in traces_res.text
