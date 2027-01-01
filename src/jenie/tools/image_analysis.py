"""Screenshot-to-structured-tasks tool powered by Nemotron 3.5 Super VL."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from jenie.agent.prompts import IMAGE_EXTRACTION_PROMPT
from jenie.agent.schemas import ExtractedTask, ImageExtractionResult, parse_json_payload
from jenie.llm.multimodal import build_multimodal_messages, prepare_image
from jenie.llm.nebius_client import NebiusClient
from jenie.utils.dates import local_today


class ImageAnalysisError(RuntimeError):
    """Raised when visual extraction fails to produce valid structured output."""


class ImageAnalysisTool:
    """Validates a local screenshot, calls Nemotron VL, and returns structured tasks."""

    def __init__(self, nebius_client: NebiusClient) -> None:
        self.nebius_client = nebius_client

    def analyze(self, image_path: str | Path, *, max_tokens: int = 4096) -> ImageExtractionResult:
        prepared = prepare_image(image_path)
        today_str = local_today().isoformat()
        prompt = (
            f"Today's local date is {today_str}. Use it only as context to understand relative wording "
            "without inventing unstated dates.\n\n"
            f"{IMAGE_EXTRACTION_PROMPT}"
        )
        messages = build_multimodal_messages(prompt, prepared)

        reply = self.nebius_client.chat(
            messages,
            temperature=0.0,
            max_tokens=max_tokens,
        )

        try:
            raw_obj = parse_json_payload(reply.content)
        except ValueError as exc:
            raise ImageAnalysisError(
                f"Nemotron returned non-JSON output for {prepared.path}: {exc}"
            ) from exc

        raw_items = raw_obj.get("items") or []
        validated_items: list[ExtractedTask] = []
        missing_notes = [str(x).strip() for x in (raw_obj.get("missing_or_uncertain") or []) if str(x).strip()]

        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                missing_notes.append(f"Skipped malformed extracted item #{idx + 1}.")
                continue
            try:
                task = ExtractedTask.model_validate(item)
            except ValidationError as exc:
                missing_notes.append(f"Skipped invalid extracted item #{idx + 1}: {exc.error_count()} validation error(s).")
                continue
            validated_items.append(task)
            if task.uncertain and task.uncertainty_note:
                missing_notes.append(f"{task.title}: {task.uncertainty_note}")

        return ImageExtractionResult(
            source_type=str(raw_obj.get("source_type", "unknown")).strip() or "unknown",
            extracted_text=str(raw_obj.get("extracted_text", "")).strip(),
            key_facts=[str(x).strip() for x in (raw_obj.get("key_facts") or []) if str(x).strip()],
            items=validated_items,
            missing_or_uncertain=missing_notes,
            summary=str(raw_obj.get("summary", "")).strip(),
            source_hash=prepared.sha256_hash,
            source_path=prepared.path,
            model=reply.model,
            latency_ms=reply.latency_ms,
        )
