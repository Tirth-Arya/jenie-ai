"""Tests for extraction schemas, JSON parser, and multimodal image preparation."""

from __future__ import annotations

import pytest
from PIL import Image

from jenie.agent.schemas import (
    ExtractedTask,
    ImageExtractionResult,
    parse_json_payload,
)
from jenie.llm.multimodal import (
    ImagePrepError,
    build_multimodal_messages,
    generate_sample_screenshot,
    prepare_image,
)
from jenie.memory.models import DueDateSource, TaskCategory, TaskPriority, TaskSource


def test_parse_json_payload_handles_plain_fenced_and_wrapped_text() -> None:
    assert parse_json_payload('{"a": 1}') == {"a": 1}
    assert parse_json_payload('```json\n{"a": 2}\n```') == {"a": 2}
    assert parse_json_payload('Here is the result:\n{"a": 3}\nHope this helps!') == {"a": 3}

    with pytest.raises(ValueError):
        parse_json_payload("no json here")


def test_extracted_task_flags_ambiguous_deadline_instead_of_guessing() -> None:
    item = ExtractedTask(
        title="Prepare presentation",
        deadline="next Friday",
        priority="HIGH",
        category="project",
        confidence=0.82,
    )
    assert item.deadline is None
    assert item.raw_deadline_text == "next Friday"
    assert item.due_date_source is None
    assert item.uncertain is True
    assert item.priority == TaskPriority.HIGH
    assert item.category == TaskCategory.PROJECT

    create_payload = item.to_task_create(source_hash="sha256:test")
    assert create_payload.source == TaskSource.SCREENSHOT
    assert create_payload.due_date is None
    assert "next Friday" in create_payload.description


def test_extracted_task_accepts_iso_deadline_and_sets_extracted_source() -> None:
    item = ExtractedTask(
        title="Complete DBMS Assignment",
        deadline="2027-01-05",
        priority="high",
        category="study",
        confidence=0.96,
    )
    assert item.deadline == "2027-01-05"
    assert item.due_date_source == DueDateSource.EXTRACTED
    assert item.uncertain is False


def test_image_extraction_result_syncs_has_actionable_tasks() -> None:
    empty = ImageExtractionResult(source_type="unrelated", items=[])
    assert empty.has_actionable_tasks is False

    filled = ImageExtractionResult(
        source_type="assignment_announcement",
        items=[ExtractedTask(title="Submit report")],
    )
    assert filled.has_actionable_tasks is True


def test_prepare_image_resizes_hashes_and_builds_multimodal_payload(tmp_path) -> None:
    big_path = tmp_path / "large.png"
    img = Image.new("RGB", (2400, 1200), color=(240, 240, 240))
    img.save(big_path, format="PNG")

    prepared1 = prepare_image(big_path, max_dimension=1200)
    prepared2 = prepare_image(big_path, max_dimension=1200)

    assert prepared1.resized is True
    assert max(prepared1.width, prepared1.height) <= 1200
    assert prepared1.sha256_hash == prepared2.sha256_hash
    assert prepared1.data_url.startswith("data:image/png;base64,")

    messages = build_multimodal_messages("Extract tasks", prepared1)
    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0]["type"] == "text"
    assert messages[0]["content"][1]["type"] == "image_url"


def test_prepare_image_rejects_unsupported_extension_and_missing_file(tmp_path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image", encoding="utf-8")

    with pytest.raises(ImagePrepError):
        prepare_image(bad_file)

    with pytest.raises(ImagePrepError):
        prepare_image(tmp_path / "does_not_exist.png")


def test_generate_sample_screenshot_variants(tmp_path) -> None:
    p1 = generate_sample_screenshot(tmp_path / "assign.png", variant="assignments")
    p2 = generate_sample_screenshot(tmp_path / "unrelated.png", variant="unrelated")
    assert p1.exists() and p1.stat().st_size > 1000
    assert p2.exists() and p2.stat().st_size > 500
