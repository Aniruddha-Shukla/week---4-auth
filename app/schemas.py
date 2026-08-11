"""Request and response contracts.

These models are the only place where the outside world is trusted to describe
itself. Anything that reaches the estimator has already been coerced into the
exact column layout the training pipeline was fitted on.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import IntEnum, StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

_WHITESPACE_RUN = re.compile(r"\s+")


def _normalise_country(value: Any) -> Any:
    """Upper-case and trim a country code before its pattern is checked."""
    return value.strip().upper() if isinstance(value, str) else value


def _normalise_title(value: Any) -> Any:
    """Trim and collapse internal whitespace so ' Data  Scientist ' is one title."""
    return _WHITESPACE_RUN.sub(" ", value).strip() if isinstance(value, str) else value


# Constraints run against the raw input in Pydantic v2, so normalisation has to
# happen in a BeforeValidator rather than through StringConstraints' own
# strip_whitespace/to_upper flags.
CountryCode = Annotated[
    str,
    BeforeValidator(_normalise_country),
    StringConstraints(pattern=r"^[A-Z]{2}$"),
]

JobTitle = Annotated[
    str,
    BeforeValidator(_normalise_title),
    StringConstraints(min_length=2, max_length=120),
]


class ExperienceLevel(StrEnum):
    """Seniority band, using the encoding of the training dataset."""

    ENTRY = "EN"
    MID = "MI"
    SENIOR = "SE"
    EXECUTIVE = "EX"


class EmploymentType(StrEnum):
    """Contract shape of the engagement."""

    FULL_TIME = "FT"
    PART_TIME = "PT"
    CONTRACT = "CT"
    FREELANCE = "FL"


class CompanySize(StrEnum):
    """Headcount band of the employer."""

    SMALL = "S"
    MEDIUM = "M"
    LARGE = "L"


class RemoteRatio(IntEnum):
    """Share of the role performed remotely, as a percentage."""

    ONSITE = 0
    HYBRID = 50
    REMOTE = 100


class JobFeatures(BaseModel):
    """A single job posting described in the model's feature space.

    ``extra="forbid"`` is deliberate: a typo in a field name is a client bug,
    and silently dropping it would produce a plausible-looking prediction from
    the wrong inputs.
    """

    model_config = ConfigDict(
        extra="forbid",
        use_enum_values=False,
        json_schema_extra={
            "example": {
                "work_year": 2025,
                "experience_level": "SE",
                "employment_type": "FT",
                "job_title": "Machine Learning Engineer",
                "employee_residence": "IN",
                "remote_ratio": 100,
                "company_location": "US",
                "company_size": "M",
            }
        },
    )

    work_year: int = Field(
        ...,
        ge=2020,
        le=2035,
        description="Fiscal year the compensation applies to.",
    )
    experience_level: ExperienceLevel = Field(
        ..., description="EN entry, MI mid, SE senior, EX executive."
    )
    employment_type: EmploymentType = Field(
        ..., description="FT full-time, PT part-time, CT contract, FL freelance."
    )
    job_title: JobTitle = Field(..., description="Free-text role title, e.g. 'Data Scientist'.")
    employee_residence: CountryCode = Field(
        ..., description="Employee's country of residence as an ISO 3166-1 alpha-2 code."
    )
    remote_ratio: RemoteRatio = Field(
        ..., description="0 on-site, 50 hybrid, 100 fully remote."
    )
    company_location: CountryCode = Field(
        ..., description="Country of the employer's main office."
    )
    company_size: CompanySize = Field(
        ..., description="S under 50 staff, M 50-250, L over 250."
    )

    def to_features(self) -> dict[str, Any]:
        """Flatten to the raw column layout the training pipeline was fitted on."""
        return self.model_dump(mode="json")


class BatchPredictionRequest(BaseModel):
    """Envelope for scoring many postings in one round trip."""

    model_config = ConfigDict(extra="forbid")

    items: list[JobFeatures] = Field(
        ...,
        min_length=1,
        description="Job postings to score. Capped by MAX_BATCH_SIZE.",
    )


class SalaryRange(BaseModel):
    """Dispersion of the individual trees around the ensemble mean."""

    lower_usd: float = Field(..., description="Lower bound of the 95% interval.")
    upper_usd: float = Field(..., description="Upper bound of the 95% interval.")


class PredictionItem(BaseModel):
    """One scored row inside a batch response."""

    index: int = Field(..., description="Position of the row in the submitted batch.")
    predicted_salary_usd: float
    confidence_interval: SalaryRange | None = None


class PredictionResponse(BaseModel):
    """Payload returned by ``POST /predict``."""

    # ``model_name``/``model_version`` trip Pydantic's reserved-prefix guard.
    model_config = ConfigDict(protected_namespaces=())

    inference_id: str = Field(..., description="Correlates the response with the access log.")
    predicted_salary_usd: float = Field(..., description="Point estimate in US dollars.")
    currency: Literal["USD"] = "USD"
    confidence_interval: SalaryRange | None = None
    model_name: str
    model_version: str
    latency_ms: float = Field(..., description="Server-side inference time.")
    generated_at: datetime


class BatchPredictionResponse(BaseModel):
    """Payload returned by ``POST /predict/batch``."""

    model_config = ConfigDict(protected_namespaces=())

    inference_id: str
    count: int
    currency: Literal["USD"] = "USD"
    predictions: list[PredictionItem]
    model_name: str
    model_version: str
    latency_ms: float
    generated_at: datetime


class ModelInfoResponse(BaseModel):
    """Provenance of the artefact currently held in memory."""

    model_config = ConfigDict(protected_namespaces=())

    name: str
    version: str
    algorithm: str
    trained_at: str | None = None
    target: str
    features: list[str]
    metrics: dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Payload returned by the liveness and readiness probes."""

    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    environment: str
    version: str
    model_loaded: bool
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Uniform error envelope, so clients only ever parse one shape."""

    error: str = Field(..., description="Stable, machine-readable error code.")
    detail: Any = Field(..., description="Human-readable message or validation report.")
    request_id: str | None = None
