"""End-to-end coverage of the HTTP surface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.conftest import SAMPLE_PAYLOAD


def test_health_reports_a_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_ready_returns_200_when_warm(client: TestClient) -> None:
    assert client.get("/ready").status_code == 200


def test_model_info_exposes_provenance(client: TestClient) -> None:
    body = client.get("/model").json()

    assert body["name"] == "salary-regressor"
    assert body["target"] == "salary_in_usd"
    assert "job_title" in body["features"]


def test_predict_returns_a_positive_estimate(client: TestClient) -> None:
    response = client.post("/predict", json=SAMPLE_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_salary_usd"] > 0
    assert body["currency"] == "USD"
    assert body["model_version"] == "test"
    assert response.headers["X-Request-ID"] == body["inference_id"]


def test_predict_reports_a_forest_interval(client: TestClient) -> None:
    """A Random Forest can quantify its own spread, so the band must be present."""
    body = client.post("/predict", json=SAMPLE_PAYLOAD).json()
    interval = body["confidence_interval"]

    assert interval is not None
    assert interval["lower_usd"] <= body["predicted_salary_usd"] <= interval["upper_usd"]


def test_country_codes_are_normalised(client: TestClient) -> None:
    payload = SAMPLE_PAYLOAD | {"employee_residence": " in ", "company_location": "us"}

    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize(
    "override",
    [
        {"experience_level": "PRINCIPAL"},  # outside the trained enum
        {"remote_ratio": 75},  # not one of 0/50/100
        {"work_year": 1999},  # before the dataset begins
        {"company_location": "USA"},  # alpha-3 instead of alpha-2
        {"job_title": ""},  # below min_length
    ],
)
def test_invalid_fields_are_rejected(client: TestClient, override: dict) -> None:
    response = client.post("/predict", json=SAMPLE_PAYLOAD | override)

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_unknown_fields_are_rejected(client: TestClient) -> None:
    """extra='forbid' turns a client-side typo into a 422 rather than a bad answer."""
    response = client.post("/predict", json=SAMPLE_PAYLOAD | {"job_titel": "Analyst"})

    assert response.status_code == 422


def test_missing_field_is_rejected(client: TestClient) -> None:
    payload = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "company_size"}

    assert client.post("/predict", json=payload).status_code == 422


def test_batch_scores_every_row_in_order(client: TestClient) -> None:
    junior = SAMPLE_PAYLOAD | {"experience_level": "EN"}
    response = client.post("/predict/batch", json={"items": [SAMPLE_PAYLOAD, junior]})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert [item["index"] for item in body["predictions"]] == [0, 1]


def test_batch_rejects_an_empty_payload(client: TestClient) -> None:
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_batch_over_the_limit_is_rejected(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "max_batch_size", 1)
    response = client.post("/predict/batch", json={"items": [SAMPLE_PAYLOAD] * 2})

    assert response.status_code == 413


def test_api_key_is_enforced_when_configured(secured_client: TestClient) -> None:
    unauthenticated = secured_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert unauthenticated.status_code == 401

    authenticated = secured_client.post(
        "/predict", json=SAMPLE_PAYLOAD, headers={"X-API-Key": "test-secret"}
    )
    assert authenticated.status_code == 200


def test_health_stays_public_when_secured(secured_client: TestClient) -> None:
    """Probes must not need a credential, or the orchestrator cannot see the pod."""
    assert secured_client.get("/health").status_code == 200


def test_missing_model_surfaces_as_503(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.pkl"))
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("API_KEY", raising=False)
    get_settings.cache_clear()

    from main import create_app

    with TestClient(create_app()) as cold_client:
        assert cold_client.get("/health").json()["status"] == "degraded"
        assert cold_client.get("/ready").status_code == 503

        response = cold_client.post("/predict", json=SAMPLE_PAYLOAD)
        assert response.status_code == 503
        assert response.json()["error"] == "model_unavailable"

    get_settings.cache_clear()
