"""Shared FastAPI dependencies: model access and API-key authentication."""

from __future__ import annotations

import secrets

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings
from app.predictor import ModelNotLoadedError, SalaryPredictor

API_KEY_HEADER = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Static service key. Omitted in development when API_KEY is unset.",
)


def get_predictor(request: Request) -> SalaryPredictor:
    """Return the predictor loaded during application startup.

    The artefact is held on ``app.state`` rather than in a module-level global
    so that multiple app instances (notably in tests) never share one model.
    """
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise ModelNotLoadedError("Model artefact is not loaded; the service is not ready")
    return predictor


async def require_api_key(
    provided_key: str | None = Security(API_KEY_HEADER),
    settings: Settings = Depends(get_settings),
) -> None:
    """Gate a route behind the static service key.

    Authentication is skipped when no key is configured, which keeps local
    development frictionless. Startup refuses to boot a production environment
    without one, so this branch cannot be reached in production.
    """
    expected = settings.api_key
    if not expected:
        return

    if not provided_key or not secrets.compare_digest(provided_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "APIKey"},
        )
