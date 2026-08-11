"""Model artefact loading and inference.

The serving layer never imports scikit-learn or xgboost directly. It talks to
:class:`SalaryPredictor`, which owns the artefact and hides whichever estimator
happens to be inside it. Swapping a Random Forest for a gradient-boosted model
is therefore a training-time decision with no API surface change.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Column order the training pipeline was fitted on. Used as a fallback when an
# artefact carries no metadata of its own.
DEFAULT_FEATURES: tuple[str, ...] = (
    "work_year",
    "experience_level",
    "employment_type",
    "job_title",
    "employee_residence",
    "remote_ratio",
    "company_location",
    "company_size",
)

# Two-sided 95% normal quantile, used to widen the per-tree standard deviation
# into a reportable interval.
Z_SCORE_95 = 1.96


class ModelNotLoadedError(RuntimeError):
    """Raised when the artefact is missing, unreadable, or not an estimator."""


class PredictionError(RuntimeError):
    """Raised when a well-formed payload still fails to score."""


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Provenance written alongside the estimator at training time."""

    name: str = "salary-regressor"
    version: str = "unknown"
    algorithm: str = "unknown"
    trained_at: str | None = None
    target: str = "salary_in_usd"
    features: tuple[str, ...] = DEFAULT_FEATURES
    metrics: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> ModelMetadata:
        """Build metadata from an artefact, ignoring keys we do not model."""
        if not raw:
            return cls()

        known = {f.name for f in fields(cls)}
        payload = {key: value for key, value in raw.items() if key in known}
        if "features" in payload:
            payload["features"] = tuple(payload["features"])
        if "metrics" in payload:
            payload["metrics"] = dict(payload["metrics"])
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class Prediction:
    """A single scored row."""

    value: float
    lower: float | None = None
    upper: float | None = None


class SalaryPredictor:
    """Thin, stateless wrapper around a fitted scikit-learn compatible pipeline."""

    def __init__(self, estimator: Any, metadata: ModelMetadata) -> None:
        if not hasattr(estimator, "predict"):
            raise ModelNotLoadedError(
                f"Loaded object of type {type(estimator).__name__!r} has no predict() method"
            )
        self._estimator = estimator
        self.metadata = metadata

    # -- construction ------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> SalaryPredictor:
        """Deserialise an artefact from disk.

        Accepts either a bare estimator or a ``{"model": ..., "metadata": ...}``
        bundle, so artefacts produced before metadata was introduced still load.
        """
        if not path.exists():
            raise ModelNotLoadedError(f"Model artefact not found at {path}")

        try:
            artefact = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - surfaced as a startup failure
            raise ModelNotLoadedError(f"Failed to deserialise {path}: {exc}") from exc

        estimator, metadata = cls._unpack(artefact)
        logger.info(
            "Loaded model %s v%s (%s) from %s",
            metadata.name,
            metadata.version,
            metadata.algorithm,
            path,
        )
        return cls(estimator, metadata)

    @staticmethod
    def _unpack(artefact: Any) -> tuple[Any, ModelMetadata]:
        if isinstance(artefact, Mapping):
            for key in ("model", "estimator", "pipeline"):
                estimator = artefact.get(key)
                if estimator is not None:
                    break
            else:
                raise ModelNotLoadedError(
                    "Artefact is a mapping but contains no 'model', 'estimator' or 'pipeline' key"
                )
            return estimator, ModelMetadata.from_mapping(artefact.get("metadata"))

        return artefact, ModelMetadata(algorithm=type(artefact).__name__)

    # -- inference ---------------------------------------------------------

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Column order the artefact was fitted on."""
        return self.metadata.features

    def predict(self, payloads: Sequence[Mapping[str, Any]]) -> list[Prediction]:
        """Score a batch of feature mappings.

        Batching is the only entry point; a single prediction is a batch of one.
        Vectorising through one ``predict`` call keeps per-row overhead flat as
        the batch grows.
        """
        if not payloads:
            return []

        frame = self._build_frame(payloads)

        try:
            point = np.asarray(self._estimator.predict(frame), dtype=float).ravel()
        except Exception as exc:  # noqa: BLE001 - translated into a 500 upstream
            raise PredictionError(f"Estimator failed to score the batch: {exc}") from exc

        bounds = self._prediction_interval(frame, point)
        if bounds is None:
            return [Prediction(value=float(value)) for value in point]

        lower, upper = bounds
        return [
            Prediction(value=float(v), lower=float(lo), upper=float(hi))
            for v, lo, hi in zip(point, lower, upper, strict=True)
        ]

    def _build_frame(self, payloads: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        """Project the payloads onto the fitted column order."""
        frame = pd.DataFrame(list(payloads))
        missing = [column for column in self.feature_names if column not in frame.columns]
        if missing:
            raise PredictionError(f"Payload is missing required features: {', '.join(missing)}")
        return frame.loc[:, list(self.feature_names)]

    def _prediction_interval(
        self, frame: pd.DataFrame, point: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Derive a 95% interval from the spread of the individual trees.

        Only forests expose their members as a plain ``list`` of sub-estimators;
        boosted models store a NumPy array of stages whose spread means nothing
        in this context, and XGBoost exposes nothing at all. Those cases return
        ``None`` and the API simply omits the interval.
        """
        trees = getattr(self._final_estimator, "estimators_", None)
        if not isinstance(trees, list) or not trees:
            return None

        try:
            matrix = self._transform(frame)
            spread = np.stack(
                [np.asarray(tree.predict(matrix), dtype=float).ravel() for tree in trees]
            )
        except Exception:  # noqa: BLE001 - the interval is a nicety, not a contract
            logger.debug("Could not derive a prediction interval", exc_info=True)
            return None

        deviation = Z_SCORE_95 * spread.std(axis=0)
        return point - deviation, point + deviation

    @property
    def _final_estimator(self) -> Any:
        """The regressor itself, unwrapped from any surrounding Pipeline."""
        steps = getattr(self._estimator, "steps", None)
        return steps[-1][1] if steps else self._estimator

    def _transform(self, frame: pd.DataFrame) -> Any:
        """Run the preprocessing half of the pipeline, if there is one."""
        if hasattr(self._estimator, "steps"):
            return self._estimator[:-1].transform(frame)
        return frame
