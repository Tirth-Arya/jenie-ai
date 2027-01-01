"""Fixed allowlist tool registry with Pydantic argument validation."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolError(RuntimeError):
    """Raised when a requested tool is missing, forbidden, or given invalid arguments."""


class RegisteredTool:
    """Metadata and handler for one explicitly allowed Jenie tool."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[BaseModel], Any],
        requires_approval: bool = False,
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler
        self.requires_approval = requires_approval

    def to_openai_schema(self) -> dict[str, Any]:
        """Export OpenAI-compatible function tool schema for Nebius Token Factory."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Strict allowlist registry: only registered Python functions can be called."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool, *, replace: bool = False) -> None:
        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool {tool.name!r} is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> Any:
        """Validate arguments and execute an allowlisted tool."""
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"Tool {name!r} is not in Jenie's allowlist.")

        if isinstance(raw_arguments, str):
            text = raw_arguments.strip() or "{}"
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ToolError(f"Invalid JSON arguments for {name!r}: {exc}") from exc
        else:
            parsed = raw_arguments

        if not isinstance(parsed, dict):
            raise ToolError(f"Arguments for {name!r} must be a JSON object.")

        try:
            validated = tool.args_model.model_validate(parsed)
        except ValidationError as exc:
            raise ToolError(f"Invalid parameters for {name!r}: {exc}") from exc

        return tool.handler(validated)
