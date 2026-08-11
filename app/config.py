"""Runtime configuration.

Every tunable knob is resolved from the process environment, falling back to an
optional ``.env`` file for local development. Nothing here touches the network
or the filesystem at import time, which keeps imports cheap and the test suite
free of environment side effects.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

Environment = Literal["development", "staging", "production"]


class Settings(BaseSettings):
    """Typed view over the environment.

    Instantiating this class validates the environment, so a misconfigured
    deployment fails at boot with a readable error instead of surfacing as a
    confusing 500 on the first request.
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # ``model_path`` collides with Pydantic's reserved ``model_`` namespace.
        # The field name is the clearest one for the job, so the guard is lifted
        # rather than the field renamed.
        protected_namespaces=(),
    )

    # --- Service identity -------------------------------------------------
    project_name: str = "Salary Inference API"
    version: str = "1.0.0"
    environment: Environment = "development"
    log_level: str = "INFO"

    # --- Model artefact ---------------------------------------------------
    model_path: Path = Path("models/model.pkl")
    max_batch_size: int = Field(default=256, ge=1, le=1_000)

    # --- Security ---------------------------------------------------------
    api_key: str | None = None
    allowed_origins: str = "*"

    @property
    def is_production(self) -> bool:
        """Whether the stricter production guardrails apply."""
        return self.environment == "production"

    @property
    def resolved_model_path(self) -> Path:
        """Absolute path to the artefact, anchored at the repository root."""
        path = self.model_path.expanduser()
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def cors_origins(self) -> list[str]:
        """Split ``ALLOWED_ORIGINS`` into the list Starlette expects.

        A comma-separated string is used instead of a ``list[str]`` field
        because pydantic-settings JSON-decodes complex types read from the
        environment, which makes ``ALLOWED_ORIGINS=a,b`` a hard error.
        """
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Cached so that FastAPI dependencies resolve without re-reading ``.env`` on
    every request. Tests call ``get_settings.cache_clear()`` after patching the
    environment.
    """
    return Settings()


def configure_logging(level: str) -> None:
    """Install a single structured-ish stream handler for the whole process."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        force=True,
    )
