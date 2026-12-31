"""Typed environment configuration for Jenie."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
DEFAULT_NEBIUS_MODEL = "nvidia/Nemotron-3.5-Super-VL"

_PLACEHOLDER_VALUES = {
    "",
    "your_nebius_api_key",
    "your_tavily_api_key",
    "your_api_key_here",
    "replace_me",
}


def mask_secret(value: str | None) -> str:
    """Return a non-sensitive masked preview of an API key."""
    if not value:
        return "(not set)"
    cleaned = value.strip()
    if cleaned.lower() in _PLACEHOLDER_VALUES:
        return "(placeholder)"
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def _is_real_key(value: str | None) -> bool:
    if not value:
        return False
    return value.strip().lower() not in _PLACEHOLDER_VALUES


def _parse_int(raw: str | None, default: int, minimum: int = 1) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def _parse_float(raw: str | None, default: float, minimum: float = 1.0) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


class Settings(BaseModel):
    """Application settings loaded from environment variables / `.env`."""

    nebius_api_key: str = ""
    nebius_base_url: str = DEFAULT_NEBIUS_BASE_URL
    nebius_model: str = DEFAULT_NEBIUS_MODEL
    nebius_timeout_seconds: float = Field(default=60.0, ge=1.0)
    nebius_max_retries: int = Field(default=3, ge=0, le=10)

    tavily_api_key: str = ""

    database_path: Path = Path("data/database/jenie.db")
    upload_path: Path = Path("data/uploads")

    app_env: str = "development"
    log_level: str = "INFO"

    def is_nebius_configured(self) -> bool:
        """True when a non-placeholder Nebius API key is present."""
        return _is_real_key(self.nebius_api_key)

    def is_tavily_configured(self) -> bool:
        """True when a non-placeholder Tavily API key is present."""
        return _is_real_key(self.tavily_api_key)

    @property
    def masked_nebius_key(self) -> str:
        return mask_secret(self.nebius_api_key)

    @property
    def masked_tavily_key(self) -> str:
        return mask_secret(self.tavily_api_key)

    def secrets_to_redact(self) -> list[str]:
        """Return real secret values that must never appear in logs."""
        secrets: list[str] = []
        if self.is_nebius_configured():
            secrets.append(self.nebius_api_key.strip())
        if self.is_tavily_configured():
            secrets.append(self.tavily_api_key.strip())
        return secrets

    def validate_for_nebius(self) -> list[str]:
        """Return human-readable validation errors for Nebius inference."""
        issues: list[str] = []
        if not self.is_nebius_configured():
            issues.append(
                "NEBIUS_API_KEY is missing or still set to a placeholder in .env."
            )
        if not self.nebius_base_url.startswith(("http://", "https://")):
            issues.append(
                f"NEBIUS_BASE_URL must start with http:// or https:// (got: {self.nebius_base_url!r})."
            )
        if not self.nebius_model.strip():
            issues.append("NEBIUS_MODEL cannot be empty.")
        return issues

    def ensure_directories(self) -> None:
        """Ensure local database parent directory and upload directory exist."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_path.mkdir(parents=True, exist_ok=True)

    def safe_summary(self) -> dict[str, str]:
        """Return non-sensitive config summary suitable for display or logs."""
        return {
            "app_env": self.app_env,
            "log_level": self.log_level,
            "nebius_base_url": self.nebius_base_url,
            "nebius_model": self.nebius_model,
            "nebius_api_key": self.masked_nebius_key,
            "nebius_timeout_seconds": str(self.nebius_timeout_seconds),
            "nebius_max_retries": str(self.nebius_max_retries),
            "tavily_api_key": self.masked_tavily_key,
            "database_path": str(self.database_path),
            "upload_path": str(self.upload_path),
        }


def load_settings(env_file: str | Path | None = None, override: bool = False) -> Settings:
    """Load settings from `.env` (if present) and process environment."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=override)
    else:
        load_dotenv(override=override)

    return Settings(
        nebius_api_key=os.getenv("NEBIUS_API_KEY", "").strip(),
        nebius_base_url=(
            os.getenv("NEBIUS_BASE_URL", DEFAULT_NEBIUS_BASE_URL).strip()
            or DEFAULT_NEBIUS_BASE_URL
        ),
        nebius_model=(
            os.getenv("NEBIUS_MODEL", DEFAULT_NEBIUS_MODEL).strip()
            or DEFAULT_NEBIUS_MODEL
        ),
        nebius_timeout_seconds=_parse_float(
            os.getenv("NEBIUS_TIMEOUT_SECONDS"), default=60.0, minimum=1.0
        ),
        nebius_max_retries=_parse_int(
            os.getenv("NEBIUS_MAX_RETRIES"), default=3, minimum=0
        ),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        database_path=Path(
            os.getenv("DATABASE_PATH", "data/database/jenie.db").strip()
            or "data/database/jenie.db"
        ),
        upload_path=Path(
            os.getenv("UPLOAD_PATH", "data/uploads").strip() or "data/uploads"
        ),
        app_env=os.getenv("APP_ENV", "development").strip() or "development",
        log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
    )
