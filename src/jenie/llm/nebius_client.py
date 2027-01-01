"""Direct Nebius Token Factory client (OpenAI-compatible SDK)."""

from __future__ import annotations

import logging
import random
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field

from jenie.config import Settings

logger = logging.getLogger("jenie.llm.nebius")

PROVIDER_NAME = "Nebius Token Factory"

DEFAULT_SYSTEM_PROMPT = (
    "You are Jenie, a practical context-to-action personal productivity agent "
    "powered by NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory. "
    "Be concise, structured, and factual. Never invent dates, deadlines, or facts."
)


class NebiusClientError(RuntimeError):
    """Base exception for Nebius Token Factory errors."""


class NebiusConfigError(NebiusClientError):
    """Raised when required Nebius settings are missing or invalid."""


class NebiusAuthError(NebiusClientError):
    """Raised when Nebius rejects the API key."""


class NebiusRateLimitError(NebiusClientError):
    """Raised after exhausting retries on HTTP 429 rate limits."""


class NebiusConnectionError(NebiusClientError):
    """Raised on persistent network, timeout, or 5xx errors."""


class ToolCallInfo(BaseModel):
    """Normalized tool call returned by an OpenAI-compatible model."""

    id: str
    name: str
    arguments_json: str = "{}"


class LLMResponse(BaseModel):
    """Structured inference response with provenance metadata."""

    content: str
    model: str
    provider: str = PROVIDER_NAME
    base_url: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)

    def provenance_badge(self) -> str:
        """Compact single-line provenance readout for Rich panels."""
        parts = [f"{self.model}", self.provider, f"{self.latency_ms / 1000:.2f}s"]
        if self.total_tokens is not None:
            parts.append(f"{self.total_tokens} tok")
        return " · ".join(parts)


class NebiusClient:
    """Thin wrapper around the OpenAI SDK pointed directly at Nebius Token Factory."""

    def __init__(
        self,
        settings: Settings,
        client: OpenAI | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.settings = settings
        self._sleep = sleep_fn

        if client is not None:
            self._client = client
            return

        issues = settings.validate_for_nebius()
        if issues:
            raise NebiusConfigError(" ".join(issues))

        # Disable SDK-level silent retries so our explicit backoff & logging apply.
        self._client = OpenAI(
            api_key=settings.nebius_api_key,
            base_url=settings.nebius_base_url,
            timeout=settings.nebius_timeout_seconds,
            max_retries=0,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request directly to Nebius Token Factory."""
        target_model = model or self.settings.nebius_model
        max_retries = self.settings.nebius_max_retries
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format:
            kwargs["response_format"] = response_format
        if extra_kwargs:
            kwargs.update(extra_kwargs)

        attempt = 0
        start = time.perf_counter()

        while True:
            try:
                raw = self._client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - start) * 1000.0
                return self._parse_response(raw, target_model, latency_ms)
            except AuthenticationError as exc:
                raise NebiusAuthError(
                    "Authentication failed with Nebius Token Factory. "
                    "Verify NEBIUS_API_KEY in your .env file."
                ) from exc
            except NotFoundError as exc:
                raise NebiusClientError(
                    f"Model or endpoint not found for {target_model!r} at "
                    f"{self.settings.nebius_base_url}. Check NEBIUS_MODEL."
                ) from exc
            except BadRequestError as exc:
                raise NebiusClientError(
                    f"Nebius rejected the request for model {target_model!r}: {exc.message}"
                ) from exc
            except RateLimitError as exc:
                if attempt >= max_retries:
                    raise NebiusRateLimitError(
                        "Nebius rate limit hit repeatedly. Wait briefly and retry."
                    ) from exc
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "Nebius rate limit (attempt %d/%d). Retrying in %.2fs.",
                    attempt + 1,
                    max_retries,
                    delay,
                )
                self._sleep(delay)
                attempt += 1
            except (APITimeoutError, APIConnectionError) as exc:
                if attempt >= max_retries:
                    raise NebiusConnectionError(
                        "Could not reach Nebius Token Factory after retries. "
                        "Check your internet connection and NEBIUS_BASE_URL."
                    ) from exc
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "Nebius connection/timeout error (attempt %d/%d). Retrying in %.2fs.",
                    attempt + 1,
                    max_retries,
                    delay,
                )
                self._sleep(delay)
                attempt += 1
            except APIStatusError as exc:
                status = getattr(exc, "status_code", 0)
                if status >= 500 and attempt < max_retries:
                    delay = self._backoff_delay(attempt)
                    logger.warning(
                        "Nebius server error %s (attempt %d/%d). Retrying in %.2fs.",
                        status,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    attempt += 1
                    continue
                raise NebiusConnectionError(
                    f"Nebius API error (HTTP {status}): {exc.message}"
                ) from exc

    def ask(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        history: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Convenience single-turn (or history-aware) text helper."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)

    def ping(self) -> LLMResponse:
        """Run a lightweight live connectivity check against the configured model."""
        return self.ask(
            "Reply with exactly: JENIE_OK",
            system_prompt="You are performing a connectivity self-test.",
            temperature=0.0,
            max_tokens=256,
        )

    def _parse_response(
        self,
        raw: Any,
        requested_model: str,
        latency_ms: float,
    ) -> LLMResponse:
        choices = getattr(raw, "choices", None) or []
        if not choices:
            raise NebiusClientError("Nebius returned an empty choices list.")

        first = choices[0]
        message = getattr(first, "message", None)
        content = getattr(message, "content", None) or ""
        if isinstance(content, list):
            # Flatten content blocks if a model returns structured segments.
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )

        raw_tool_calls = getattr(message, "tool_calls", None) or []
        parsed_tool_calls: list[ToolCallInfo] = []
        for tc in raw_tool_calls:
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            parsed_tool_calls.append(
                ToolCallInfo(
                    id=getattr(tc, "id", "") or "",
                    name=getattr(fn, "name", "") or "",
                    arguments_json=getattr(fn, "arguments", None) or "{}",
                )
            )

        usage = getattr(raw, "usage", None)
        return LLMResponse(
            content=content.strip(),
            model=getattr(raw, "model", None) or requested_model,
            base_url=self.settings.nebius_base_url,
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            finish_reason=getattr(first, "finish_reason", None),
            tool_calls=parsed_tool_calls,
        )

    @staticmethod
    def _backoff_delay(attempt: int) -> float:
        base = min(8.0, float(2**attempt))
        jitter = random.uniform(0.0, 0.35)
        return base + jitter
