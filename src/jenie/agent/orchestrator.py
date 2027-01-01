"""Controlled tool-calling agent orchestrator for Jenie."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from jenie.agent.context_builder import ContextBuilder
from jenie.agent.prompts import SYSTEM_PROMPT
from jenie.llm.nebius_client import NebiusClient, NebiusClientError
from jenie.memory.models import MessageRole
from jenie.services.memory_service import MemoryService
from jenie.tools.registry import ToolError, ToolRegistry

logger = logging.getLogger("jenie.agent.orchestrator")


class AgentTurnResult(BaseModel):
    """Result of one complete user turn through Jenie's orchestrator."""

    content: str
    tools_used: list[str] = Field(default_factory=list)
    model: str | None = None
    latency_ms: float = 0.0
    total_tokens: int = 0
    steps: int = 0


class AgentOrchestrator:
    """Coordinates Nemotron reasoning, SQLite context, and controlled tool execution."""

    def __init__(
        self,
        *,
        nebius_client: NebiusClient,
        context_builder: ContextBuilder,
        memory_service: MemoryService,
        tool_registry: ToolRegistry,
        max_steps: int = 5,
    ) -> None:
        self.nebius_client = nebius_client
        self.context_builder = context_builder
        self.memory_service = memory_service
        self.tool_registry = tool_registry
        self.max_steps = max(1, min(max_steps, 10))

    def run_turn(
        self,
        user_message: str,
        *,
        history: list[dict[str, Any]] | None = None,
        persist_messages: bool = True,
    ) -> AgentTurnResult:
        cleaned = (user_message or "").strip()
        if not cleaned:
            return AgentTurnResult(content="Please enter a message.")

        if persist_messages:
            self.memory_service.record_message(MessageRole.USER, cleaned)

        context_block = self.context_builder.build_context_block(cleaned)
        system_content = f"{SYSTEM_PROMPT}\n\n---\n{context_block}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": cleaned})

        tool_schemas = self.tool_registry.openai_schemas()
        tools_used: list[str] = []
        total_latency_ms = 0.0
        total_tokens = 0
        last_model: str | None = None
        steps = 0

        for step in range(1, self.max_steps + 1):
            steps = step
            reply = self.nebius_client.chat(
                messages,
                tools=tool_schemas if tool_schemas else None,
                tool_choice="auto" if tool_schemas else None,
                temperature=0.2,
                max_tokens=2048,
            )
            total_latency_ms += reply.latency_ms
            if reply.total_tokens:
                total_tokens += reply.total_tokens
            last_model = reply.model

            if not reply.tool_calls:
                final_text = reply.content or "Done."
                if persist_messages:
                    self.memory_service.record_message(MessageRole.ASSISTANT, final_text)
                return AgentTurnResult(
                    content=final_text,
                    tools_used=tools_used,
                    model=last_model,
                    latency_ms=total_latency_ms,
                    total_tokens=total_tokens,
                    steps=steps,
                )

            assistant_tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                for tc in reply.tool_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content or "",
                    "tool_calls": assistant_tool_calls,
                }
            )

            for tc in reply.tool_calls:
                tools_used.append(tc.name)
                try:
                    output = self.tool_registry.execute(tc.name, tc.arguments_json)
                    serialized = json.dumps(output, ensure_ascii=False, default=str)
                except (ToolError, NebiusClientError, Exception) as exc:
                    logger.warning("Tool %s failed: %s", tc.name, exc)
                    serialized = json.dumps({"error": str(exc)}, ensure_ascii=False)

                # Guard context window against oversized tool outputs.
                if len(serialized) > 8000:
                    serialized = serialized[:8000] + "... [truncated]"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": serialized,
                    }
                )

        fallback = (
            "I reached the maximum number of tool steps for this request. "
            "Please narrow your request or review the completed actions above."
        )
        if persist_messages:
            self.memory_service.record_message(MessageRole.ASSISTANT, fallback)
        return AgentTurnResult(
            content=fallback,
            tools_used=tools_used,
            model=last_model,
            latency_ms=total_latency_ms,
            total_tokens=total_tokens,
            steps=steps,
        )
