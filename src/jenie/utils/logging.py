"""Secret-safe logging configuration for Jenie."""

from __future__ import annotations

import logging
from typing import Iterable


class SecretRedactionFilter(logging.Filter):
    """Logging filter that scrubs configured secret values from messages."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s and len(s) >= 4]

    def update_secrets(self, secrets: Iterable[str]) -> None:
        self._secrets = [s for s in secrets if s and len(s) >= 4]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        message = record.getMessage()
        redacted = message
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def configure_logging(
    level: str = "INFO",
    secrets_to_redact: Iterable[str] = (),
) -> logging.Logger:
    """Configure root logger for Jenie without exposing credentials."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("jenie")
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)

    # Remove old redaction filters and attach fresh one
    for handler in logger.handlers:
        handler.filters = [
            f for f in handler.filters if not isinstance(f, SecretRedactionFilter)
        ]
        handler.addFilter(SecretRedactionFilter(secrets_to_redact))

    logger.propagate = False
    return logger
