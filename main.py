"""ASGI entry point for the salary inference service.

Run locally with::

    uvicorn main:app --reload

The module exposes a ready-to-serve ``app`` plus the ``create_app`` factory the
test suite uses to build isolated instances.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, configure_logging, get_settings
from app.dependencies import get_predictor, require_api_key
from app.predictor import (
    ModelNotLoadedError,
    Prediction,
    PredictionError,
    SalaryPredictor,
)
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    JobFeatures,
    ModelInfoResponse,
    PredictionItem,
    PredictionResponse,
    SalaryRange,
)

logger = logging.getLogger("salary_api")

REQUEST_ID_HEADER = "X-Request-ID"
PROCESS_TIME_HEADER = "X-Process-Time"

DESCRIPTION = """
Real-time salary predictions from a gradient-boosted / random-forest regression
pipeline trained on global tech compensation data.

The serialised pipeline carries its own preprocessing, so the API accepts raw,
human-readable job attributes and returns a point estimate in US dollars along
with a 95% interval where the underlying estimator can supply one.
"""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _to_interval(prediction: Prediction) -> SalaryRange | None:
    if prediction.lower is None or prediction.upper is None:
        return None
    return SalaryRange(lower_usd=round(prediction.lower, 2), upper_usd=round(prediction.upper, 2))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, before the first request is served.

    Deserialising a forest costs hundreds of milliseconds; doing it per request
    would dominate the latency budget. In production a missing or corrupt
    artefact aborts startup so the orchestrator never routes traffic to a broken
    replica. Locally the service still comes up, reports itself unready, and
    lets the developer train a model without restarting anything else.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    if settings.is_production and not settings.api_key:
        raise RuntimeError("API_KEY must be set when ENVIRONMENT=production")

    app.state.settings = settings
    app.state.started_at = time.monotonic()
    app.state.predictor = None

    try:
        app.state.predictor = SalaryPredictor.load(settings.resolved_model_path)
    except ModelNotLoadedError:
        if settings.is_production:
            raise
        logger.warning(
            "Starting without a model: %s is unavailable. "
            "Run `python scripts/train_model.py --synthetic` to create one.",
            settings.resolved_model_path,
        )

    logger.info("%s v%s ready (%s)", settings.project_name, settings.version, settings.environment)
    yield

    app.state.predictor = None
    logger.info("Shutdown complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI application.

    Exposed as a factory so tests can spin up an instance against a temporary
    artefact without mutating process-wide state.
    """
    settings = settings or get_settings()

    app = FastAPI(
        title=settings.project_name,
        description=DESCRIPTION,
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        responses={
            status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
            status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
            status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
        },
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    _register_middleware(app)
    _register_exception_handlers(app)
    _register_routes(app)
    return app


# ---------------------------------------------------------------------------
# Cross-cutting concerns
# ---------------------------------------------------------------------------


def _register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def tag_and_time_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Attach a correlation id and server-side timing to every response."""
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id

        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000

        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers[PROCESS_TIME_HEADER] = f"{elapsed_ms:.2f}ms"
        return response


def _error_response(
    request: Request, status_code: int, code: str, detail: object
) -> JSONResponse:
    """Render the uniform error envelope declared in ``schemas.ErrorResponse``."""
    payload = ErrorResponse(
        error=code,
        detail=detail,
        request_id=getattr(request.state, "request_id", None),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ModelNotLoadedError)
    async def handle_model_not_loaded(request: Request, exc: ModelNotLoadedError) -> JSONResponse:
        logger.error("Inference attempted without a model: %s", exc)
        return _error_response(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "model_unavailable",
            str(exc),
        )

    @app.exception_handler(PredictionError)
    async def handle_prediction_error(request: Request, exc: PredictionError) -> JSONResponse:
        logger.exception("Inference failed")
        return _error_response(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "inference_failed",
            str(exc),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "validation_error",
            exc.errors(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        response = _error_response(request, exc.status_code, "http_error", exc.detail)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Log the traceback, return an opaque message: internals never leak.
        logger.exception(
            "Unhandled %s while serving %s", type(exc).__name__, request.url.path
        )
        return _error_response(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "internal_error",
            "An unexpected error occurred.",
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def _register_routes(app: FastAPI) -> None:
    @app.get("/", tags=["meta"], summary="Service banner")
    async def root(settings: Settings = Depends(get_settings)) -> dict[str, str]:
        return {
            "service": settings.project_name,
            "version": settings.version,
            "docs": "/docs",
        }

    @app.get(
        "/health",
        tags=["meta"],
        response_model=HealthResponse,
        summary="Liveness probe",
    )
    async def health(request: Request) -> HealthResponse:
        """Report process health, staying 200 while the process is alive.

        Model availability is carried in the body so a liveness probe never
        restarts a container that is merely waiting on its artefact.
        """
        settings: Settings = request.app.state.settings
        loaded = request.app.state.predictor is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            environment=settings.environment,
            version=settings.version,
            model_loaded=loaded,
            uptime_seconds=round(time.monotonic() - request.app.state.started_at, 3),
        )

    @app.get(
        "/ready",
        tags=["meta"],
        response_model=HealthResponse,
        summary="Readiness probe",
        responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    )
    async def ready(request: Request) -> HealthResponse:
        """503 until the artefact is in memory, so rollouts wait for a warm replica."""
        get_predictor(request)
        return await health(request)

    @app.get(
        "/model",
        tags=["model"],
        response_model=ModelInfoResponse,
        dependencies=[Depends(require_api_key)],
        summary="Inspect the loaded artefact",
    )
    async def model_info(
        predictor: SalaryPredictor = Depends(get_predictor),
    ) -> ModelInfoResponse:
        metadata = predictor.metadata
        return ModelInfoResponse(
            name=metadata.name,
            version=metadata.version,
            algorithm=metadata.algorithm,
            trained_at=metadata.trained_at,
            target=metadata.target,
            features=list(metadata.features),
            metrics=dict(metadata.metrics),
        )

    @app.post(
        "/predict",
        tags=["inference"],
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        dependencies=[Depends(require_api_key)],
        summary="Predict the salary for a single job posting",
    )
    async def predict(
        payload: JobFeatures,
        request: Request,
        predictor: SalaryPredictor = Depends(get_predictor),
    ) -> PredictionResponse:
        """Score one posting.

        A 200 means the estimator produced a number. Malformed payloads are
        rejected with 422 before reaching this handler, and a missing artefact
        surfaces as 503 rather than a generic 500.
        """
        started = time.perf_counter()
        results = predictor.predict([payload.to_features()])
        latency_ms = (time.perf_counter() - started) * 1000

        prediction = results[0]
        metadata = predictor.metadata
        return PredictionResponse(
            inference_id=getattr(request.state, "request_id", uuid.uuid4().hex),
            predicted_salary_usd=round(prediction.value, 2),
            confidence_interval=_to_interval(prediction),
            model_name=metadata.name,
            model_version=metadata.version,
            latency_ms=round(latency_ms, 2),
            generated_at=_utcnow(),
        )

    @app.post(
        "/predict/batch",
        tags=["inference"],
        response_model=BatchPredictionResponse,
        status_code=status.HTTP_200_OK,
        dependencies=[Depends(require_api_key)],
        summary="Predict salaries for up to MAX_BATCH_SIZE postings",
        responses={status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse}},
    )
    async def predict_batch(
        payload: BatchPredictionRequest,
        request: Request,
        predictor: SalaryPredictor = Depends(get_predictor),
        settings: Settings = Depends(get_settings),
    ) -> BatchPredictionResponse:
        """Score many postings in a single pass through the pipeline."""
        if len(payload.items) > settings.max_batch_size:
            raise StarletteHTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Batch of {len(payload.items)} exceeds the limit of "
                    f"{settings.max_batch_size}"
                ),
            )

        started = time.perf_counter()
        results = predictor.predict([item.to_features() for item in payload.items])
        latency_ms = (time.perf_counter() - started) * 1000

        metadata = predictor.metadata
        return BatchPredictionResponse(
            inference_id=getattr(request.state, "request_id", uuid.uuid4().hex),
            count=len(results),
            predictions=[
                PredictionItem(
                    index=index,
                    predicted_salary_usd=round(prediction.value, 2),
                    confidence_interval=_to_interval(prediction),
                )
                for index, prediction in enumerate(results)
            ],
            model_name=metadata.name,
            model_version=metadata.version,
            latency_ms=round(latency_ms, 2),
            generated_at=_utcnow(),
        )


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
