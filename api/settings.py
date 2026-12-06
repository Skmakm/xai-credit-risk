"""Runtime settings, read from environment variables (12-factor).

Read at call time rather than import time so tests (and operators) can change
them without reloading the module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    log_level: str
    max_batch_size: int
    environment: str


def get_settings() -> Settings:
    return Settings(
        api_key=os.environ.get("API_KEY") or None,
        log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        max_batch_size=int(os.environ.get("MAX_BATCH_SIZE", "1000")),
        environment=os.environ.get("ENVIRONMENT", "local"),
    )
