"""Shared fixtures.

Each test session fits a deliberately tiny pipeline on synthetic rows. It is
fast enough to run per-session and exercises the real load/predict path rather
than a mock, so serialisation bugs surface here instead of in staging.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings

SAMPLE_PAYLOAD = {
    "work_year": 2025,
    "experience_level": "SE",
    "employment_type": "FT",
    "job_title": "Machine Learning Engineer",
    "employee_residence": "IN",
    "remote_ratio": 100,
    "company_location": "US",
    "company_size": "M",
}


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a miniature artefact and return its location on disk."""
    from scripts.train_model import FEATURE_ORDER, TARGET, build_pipeline, synthesise_dataset

    frame = synthesise_dataset(rows=300, seed=7)
    pipeline, label = build_pipeline("random_forest", seed=7)
    pipeline.set_params(model__n_estimators=12)
    pipeline.fit(frame[FEATURE_ORDER], frame[TARGET])

    destination = tmp_path_factory.mktemp("models") / "model.pkl"
    joblib.dump(
        {
            "model": pipeline,
            "metadata": {
                "name": "salary-regressor",
                "version": "test",
                "algorithm": label,
                "target": TARGET,
                "features": FEATURE_ORDER,
                "metrics": {"mae": 0.0},
            },
        },
        destination,
    )
    return destination


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> Iterator[TestClient]:
    """An authenticated-by-default client bound to the test artefact."""
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("API_KEY", raising=False)
    get_settings.cache_clear()

    from main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client

    get_settings.cache_clear()


@pytest.fixture
def secured_client(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> Iterator[TestClient]:
    """A client for an instance that enforces the API key."""
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("API_KEY", "test-secret")
    get_settings.cache_clear()

    from main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client

    get_settings.cache_clear()
