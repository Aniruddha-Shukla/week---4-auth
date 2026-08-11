"""Fit the salary regression pipeline and write the artefact the API serves.

The preprocessing lives inside the pipeline on purpose: encoders fitted here are
serialised with the estimator, so the service can accept raw job attributes and
there is no second copy of the feature logic to drift out of sync.

Examples
--------
Train on a real extract::

    python scripts/train_model.py --data data/salaries.csv --algorithm xgboost

Bootstrap a demo artefact with no dataset on hand::

    python scripts/train_model.py --synthetic
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent

TARGET = "salary_in_usd"
CATEGORICAL_FEATURES = [
    "experience_level",
    "employment_type",
    "job_title",
    "employee_residence",
    "company_location",
    "company_size",
]
NUMERIC_FEATURES = ["work_year", "remote_ratio"]

# Explicit, stable column order. The API projects every payload onto this list
# before calling predict(), so it must match what the pipeline was fitted on.
FEATURE_ORDER = [
    "work_year",
    "experience_level",
    "employment_type",
    "job_title",
    "employee_residence",
    "remote_ratio",
    "company_location",
    "company_size",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_dataset(path: Path) -> pd.DataFrame:
    """Read a CSV extract and fail loudly on a schema mismatch."""
    frame = pd.read_csv(path)
    required = set(FEATURE_ORDER) | {TARGET}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")

    frame = frame.loc[:, FEATURE_ORDER + [TARGET]].dropna()
    logger.info("Loaded %d rows from %s", len(frame), path)
    return frame


def synthesise_dataset(rows: int, seed: int) -> pd.DataFrame:
    """Generate a plausible stand-in dataset.

    Only used to produce a runnable demo artefact. The relationships are made
    up; never read anything into a model trained on this.
    """
    rng = np.random.default_rng(seed)

    titles = {
        "Data Analyst": 85_000,
        "Data Scientist": 120_000,
        "Data Engineer": 125_000,
        "Machine Learning Engineer": 140_000,
        "MLOps Engineer": 135_000,
        "Research Scientist": 150_000,
    }
    experience_multiplier = {"EN": 0.65, "MI": 0.9, "SE": 1.25, "EX": 1.7}
    employment_multiplier = {"FT": 1.0, "PT": 0.55, "CT": 0.95, "FL": 0.8}
    size_multiplier = {"S": 0.85, "M": 1.0, "L": 1.15}
    country_multiplier = {"US": 1.0, "GB": 0.78, "DE": 0.74, "IN": 0.35, "CA": 0.85}

    frame = pd.DataFrame(
        {
            "work_year": rng.choice([2022, 2023, 2024, 2025], size=rows),
            "experience_level": rng.choice(list(experience_multiplier), size=rows),
            "employment_type": rng.choice(
                list(employment_multiplier), size=rows, p=[0.85, 0.05, 0.07, 0.03]
            ),
            "job_title": rng.choice(list(titles), size=rows),
            "employee_residence": rng.choice(list(country_multiplier), size=rows),
            "remote_ratio": rng.choice([0, 50, 100], size=rows),
            "company_location": rng.choice(list(country_multiplier), size=rows),
            "company_size": rng.choice(list(size_multiplier), size=rows, p=[0.25, 0.5, 0.25]),
        }
    )

    base = frame["job_title"].map(titles).to_numpy(dtype=float)
    base *= frame["experience_level"].map(experience_multiplier).to_numpy(dtype=float)
    base *= frame["employment_type"].map(employment_multiplier).to_numpy(dtype=float)
    base *= frame["company_size"].map(size_multiplier).to_numpy(dtype=float)
    base *= frame["company_location"].map(country_multiplier).to_numpy(dtype=float)
    base *= 1 + 0.03 * (frame["work_year"].to_numpy(dtype=float) - 2022)
    base *= 1 + 0.05 * (frame["remote_ratio"].to_numpy(dtype=float) / 100)

    frame[TARGET] = np.round(base * rng.normal(1.0, 0.12, size=rows)).clip(20_000, 600_000)
    logger.info("Synthesised %d rows", rows)
    return frame


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_pipeline(algorithm: str, seed: int) -> tuple[Pipeline, str]:
    """Assemble preprocessing plus the requested regressor."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                # Unseen job titles and countries are expected in production;
                # ignoring them beats raising on an otherwise valid request.
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    if algorithm == "xgboost":
        from xgboost import XGBRegressor

        model = XGBRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        )
        label = "XGBRegressor"
    else:
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        label = "RandomForestRegressor"

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    return pipeline, label


def evaluate(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Score the holdout split and return the metrics stored in the artefact."""
    predictions = pipeline.predict(x_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(root_mean_squared_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    logger.info(
        "Holdout metrics | MAE $%s | RMSE $%s | R2 %.3f",
        f"{metrics['mae']:,.0f}",
        f"{metrics['rmse']:,.0f}",
        metrics["r2"],
    )
    return metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line interface."""
    parser = argparse.ArgumentParser(description="Train the salary regression pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "salaries.csv",
        help="CSV extract with the feature columns and salary_in_usd.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Ignore --data and fit on generated data (demo artefacts only).",
    )
    parser.add_argument("--synthetic-rows", type=int, default=6_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "models" / "model.pkl",
        help="Destination for the joblib bundle.",
    )
    parser.add_argument(
        "--algorithm",
        choices=("random_forest", "xgboost"),
        default="random_forest",
    )
    parser.add_argument("--version", default="1.0.0", help="Artefact version tag.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Train, evaluate and serialise the pipeline. Returns a shell exit code."""
    args = parse_args(argv)

    if args.synthetic:
        frame = synthesise_dataset(args.synthetic_rows, args.seed)
    elif args.data.exists():
        frame = load_dataset(args.data)
    else:
        logger.error(
            "No dataset at %s. Supply --data or pass --synthetic to bootstrap a demo artefact.",
            args.data,
        )
        return 1

    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURE_ORDER],
        frame[TARGET],
        test_size=args.test_size,
        random_state=args.seed,
    )

    pipeline, label = build_pipeline(args.algorithm, args.seed)
    logger.info("Fitting %s on %d rows", label, len(x_train))
    pipeline.fit(x_train, y_train)

    metrics = evaluate(pipeline, x_test, y_test)

    bundle = {
        "model": pipeline,
        "metadata": {
            "name": "salary-regressor",
            "version": args.version,
            "algorithm": label,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "target": TARGET,
            "features": FEATURE_ORDER,
            "metrics": metrics,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    logger.info("Wrote %s (%.1f MB)", args.output, args.output.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
