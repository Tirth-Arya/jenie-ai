"""Offline unit tests for Phase 1 config, redaction, and Nebius client wrapper."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIConnectionError, AuthenticationError, RateLimitError

from jenie.config import Settings, load_settings, mask_secret
from jenie.llm.nebius_client import (
    NebiusAuthError,
    NebiusClient,
    NebiusConfigError,
    NebiusRateLimitError,
)
from jenie.utils.logging import SecretRedactionFilter


def _fake_completion(content: str = "Hello from Nemotron", model: str = "nvidia/Nemotron-3.5-Super-VL"):
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8, total_tokens=20),
    )


def _dummy_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.tokenfactory.nebius.com/v1/chat/completions")


def _dummy_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_dummy_request())


def test_mask_secret_handles_missing_placeholder_and_real_values() -> None:
    assert mask_secret("") == "(not set)"
    assert mask_secret("your_nebius_api_key") == "(placeholder)"
    assert mask_secret("short") == "*****"
    assert mask_secret("neb_1234567890abcd") == "neb_...abcd"


def test_settings_validation_flags_placeholder_key() -> None:
    settings = Settings(nebius_api_key="your_nebius_api_key")
    assert not settings.is_nebius_configured()
    issues = settings.validate_for_nebius()
    assert any("NEBIUS_API_KEY" in issue for issue in issues)


def test_settings_load_from_env_file(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "NEBIUS_API_KEY=neb_test_secret_123456\n"
        "NEBIUS_MODEL=nvidia/Nemotron-3.5-Super-VL\n"
        "NEBIUS_TIMEOUT_SECONDS=45\n"
        "NEBIUS_MAX_RETRIES=2\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file=env_file, override=True)
    assert settings.is_nebius_configured()
    assert settings.nebius_timeout_seconds == 45.0
    assert settings.nebius_max_retries == 2
    assert settings.masked_nebius_key == "neb_...3456"
    assert "neb_test_secret_123456" not in str(settings.safe_summary())


def test_secret_redaction_filter_scrubs_api_keys() -> None:
    secret = "neb_super_secret_token_999"
    filt = SecretRedactionFilter([secret])
    import logging

    record = logging.LogRecord(
        name="jenie",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Using key %s",
        args=(secret,),
        exc_info=None,
    )
    assert filt.filter(record) is True
    assert secret not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()


def test_nebius_client_rejects_missing_key_on_init() -> None:
    with pytest.raises(NebiusConfigError):
        NebiusClient(Settings(nebius_api_key=""))


def test_nebius_client_ask_returns_content_and_provenance() -> None:
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _fake_completion("Organized!")

    client = NebiusClient(Settings(nebius_api_key="neb_valid_key_12345"), client=mock_sdk)
    result = client.ask("Help me organize my day.")

    assert result.content == "Organized!"
    assert result.model == "nvidia/Nemotron-3.5-Super-VL"
    assert result.provider == "Nebius Token Factory"
    assert result.total_tokens == 20
    assert "Nebius Token Factory" in result.provenance_badge()
    assert "20 tok" in result.provenance_badge()


def test_nebius_client_maps_auth_error() -> None:
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = AuthenticationError(
        "Invalid API key", response=_dummy_response(401), body=None
    )
    client = NebiusClient(Settings(nebius_api_key="neb_bad_key_12345"), client=mock_sdk)
    with pytest.raises(NebiusAuthError):
        client.ask("Hi")


def test_nebius_client_retries_rate_limit_then_succeeds() -> None:
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        RateLimitError("Too many requests", response=_dummy_response(429), body=None),
        _fake_completion("Recovered"),
    ]
    sleeps: list[float] = []
    client = NebiusClient(
        Settings(nebius_api_key="neb_key_12345678", nebius_max_retries=2),
        client=mock_sdk,
        sleep_fn=sleeps.append,
    )
    result = client.ask("Retry test")
    assert result.content == "Recovered"
    assert len(sleeps) == 1
    assert mock_sdk.chat.completions.create.call_count == 2


def test_nebius_client_exhausts_rate_limit_retries() -> None:
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = RateLimitError(
        "Too many requests", response=_dummy_response(429), body=None
    )
    client = NebiusClient(
        Settings(nebius_api_key="neb_key_12345678", nebius_max_retries=1),
        client=mock_sdk,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(NebiusRateLimitError):
        client.ask("Fail")


def test_nebius_client_retries_connection_error() -> None:
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        APIConnectionError(request=_dummy_request()),
        _fake_completion("Back online"),
    ]
    client = NebiusClient(
        Settings(nebius_api_key="neb_key_12345678", nebius_max_retries=2),
        client=mock_sdk,
        sleep_fn=lambda _: None,
    )
    result = client.ask("Connection test")
    assert result.content == "Back online"
