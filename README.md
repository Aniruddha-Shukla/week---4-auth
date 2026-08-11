# Salary Inference API

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E)
![License](https://img.shields.io/badge/license-MIT-green)

A production-shaped REST service that turns a pre-trained tree-ensemble regressor
into a real-time salary prediction endpoint. The serialised artefact carries its
own preprocessing, so callers submit raw, human-readable job attributes and get
back a point estimate in US dollars — plus a 95% interval when the underlying
estimator can supply one.

The model itself comes from the exploratory phase of the project (feature
engineering, model selection, hyper-parameter search). This repository is the
part that has to survive contact with real traffic: strict input validation,
one-time model loading, uniform error contracts, health and readiness probes,
and an authenticated surface.

---

## Contents

- [Architecture](#architecture)
- [Data flow](#data-flow)
- [Feature contract](#feature-contract)
- [API reference](#api-reference)
- [Error contract](#error-contract)
- [Local setup](#local-setup)
- [Training an artefact](#training-an-artefact)
- [Tests and linting](#tests-and-linting)
- [Performance](#performance)
- [Design decisions](#design-decisions)
- [Project structure](#project-structure)

---

## Architecture

```mermaid
flowchart LR
    client([Client])

    subgraph proc["Uvicorn worker (single process)"]
        direction TB
        mw["Middleware<br/>CORS · request-id · timing"]
        auth["Dependency: require_api_key<br/>constant-time compare"]
        val["Pydantic v2 layer<br/>JobFeatures · extra = forbid"]
        route["Route handler<br/>/predict · /predict/batch"]
        pred["SalaryPredictor<br/>held on app.state"]
    end

    subgraph art["models/model.pkl"]
        direction TB
        pipe["sklearn Pipeline<br/>OneHotEncoder → Regressor"]
        meta["metadata<br/>version · features · metrics"]
    end

    client -->|HTTP JSON| mw --> auth --> val --> route --> pred
    art -.->|joblib.load, once at startup| pred
    pred -->|"DataFrame in FEATURE_ORDER"| pipe
    pipe -->|ndarray| pred
    pred -->|PredictionResponse| client
```

Three properties are worth calling out.

**The artefact is loaded exactly once.** Deserialising a 300-tree forest costs
roughly 200 ms; doing that per request would dwarf the inference itself. The
lifespan handler loads it before the server accepts traffic and hands it to
routes through `app.state`, not a module-level global, so multiple app
instances never share one model.

**Preprocessing travels inside the artefact.** The `OneHotEncoder` fitted during
training is pickled with the estimator. There is no second copy of the feature
logic in the serving path, which removes the most common source of
training/serving skew.

**The estimator is behind an interface.** `main.py` never imports scikit-learn or
xgboost. It talks to `SalaryPredictor`, so switching a Random Forest for a
gradient-boosted model is a training-time decision with no API change.

---

## Data flow

A request travels this path:

1. **Middleware** stamps an `X-Request-ID` (honouring a caller-supplied one) and
   starts the timer that becomes the `X-Process-Time` response header.
2. **Authentication** — `require_api_key` compares `X-API-Key` against the
   configured secret with `secrets.compare_digest`. Skipped when no key is
   configured; startup refuses to boot a production environment without one.
3. **Validation** — the JSON body is parsed into `JobFeatures`. Enums, ISO-3166
   country codes and numeric ranges are enforced here, and `extra="forbid"`
   turns a client-side field typo into a 422 rather than a confident prediction
   from the wrong inputs. Nothing downstream re-checks these invariants.
4. **Projection** — the validated model is flattened to a dict and assembled
   into a single-row `DataFrame`, reindexed onto the exact column order the
   pipeline was fitted on. A missing column fails loudly instead of shifting
   every feature by one position.
5. **Inference** — one vectorised `pipeline.predict` call for the whole batch.
6. **Interval** — for a forest, per-tree predictions give a standard deviation,
   widened to a 95% band. Estimators that cannot supply one simply omit the field.
7. **Response** — assembled into `PredictionResponse` and serialised by FastAPI
   against the declared `response_model`, so the schema in `/docs` and the bytes
   on the wire cannot drift apart.

---

## Feature contract

| Field | Type | Constraint |
| --- | --- | --- |
| `work_year` | integer | 2020–2035 |
| `experience_level` | enum | `EN` entry · `MI` mid · `SE` senior · `EX` executive |
| `employment_type` | enum | `FT` · `PT` · `CT` · `FL` |
| `job_title` | string | 2–120 chars, whitespace collapsed |
| `employee_residence` | string | ISO 3166-1 alpha-2, upper-cased on ingest |
| `remote_ratio` | integer | `0` on-site · `50` hybrid · `100` remote |
| `company_location` | string | ISO 3166-1 alpha-2 |
| `company_size` | enum | `S` <50 · `M` 50–250 · `L` >250 |

Unknown job titles and country codes are tolerated at inference time — the
encoder is fitted with `handle_unknown="ignore"`, since a role the training set
never saw is an expected production event, not a client error.

---

## API reference

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | no | Liveness. Always 200 while the process is up. |
| `GET` | `/ready` | no | Readiness. 503 until the artefact is in memory. |
| `GET` | `/model` | yes | Provenance of the loaded artefact. |
| `POST` | `/predict` | yes | Score one job posting. |
| `POST` | `/predict/batch` | yes | Score up to `MAX_BATCH_SIZE` postings. |
| `GET` | `/docs` | no | Swagger UI (OpenAPI 3.1). |

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
        "work_year": 2025,
        "experience_level": "SE",
        "employment_type": "FT",
        "job_title": "Machine Learning Engineer",
        "employee_residence": "IN",
        "remote_ratio": 100,
        "company_location": "US",
        "company_size": "M"
      }'
```

`200 OK`

```json
{
  "inference_id": "cdb4806260994882aff2e1dc5bf0ecda",
  "predicted_salary_usd": 197393.85,
  "currency": "USD",
  "confidence_interval": {
    "lower_usd": 171082.58,
    "upper_usd": 223705.11
  },
  "model_name": "salary-regressor",
  "model_version": "1.0.0",
  "latency_ms": 112.07,
  "generated_at": "2026-08-11T19:41:12.101221Z"
}
```

`inference_id` matches the `X-Request-ID` response header, so a support ticket
quoting one number is enough to find the request in the access log.

### `POST /predict/batch`

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"items": [
        {"work_year": 2025, "experience_level": "SE", "employment_type": "FT",
         "job_title": "Machine Learning Engineer", "employee_residence": "IN",
         "remote_ratio": 100, "company_location": "US", "company_size": "M"},
        {"work_year": 2025, "experience_level": "EN", "employment_type": "FT",
         "job_title": "Data Analyst", "employee_residence": "GB",
         "remote_ratio": 0, "company_location": "GB", "company_size": "S"}
      ]}'
```

`200 OK`

```json
{
  "inference_id": "bcc91b96717d441db25053d5545a38c7",
  "count": 2,
  "currency": "USD",
  "predictions": [
    {
      "index": 0,
      "predicted_salary_usd": 197393.85,
      "confidence_interval": {"lower_usd": 171082.58, "upper_usd": 223705.11}
    },
    {
      "index": 1,
      "predicted_salary_usd": 42412.78,
      "confidence_interval": {"lower_usd": 32874.70, "upper_usd": 51950.85}
    }
  ],
  "model_name": "salary-regressor",
  "model_version": "1.0.0",
  "latency_ms": 85.52,
  "generated_at": "2026-08-11T19:41:23.167636Z"
}
```

`index` mirrors the position in the submitted array, so clients can zip results
back onto their own records without relying on ordering guarantees.

### `GET /model`

```json
{
  "name": "salary-regressor",
  "version": "1.0.0",
  "algorithm": "RandomForestRegressor",
  "trained_at": "2026-08-11T19:39:42+00:00",
  "target": "salary_in_usd",
  "features": ["work_year", "experience_level", "employment_type", "job_title",
               "employee_residence", "remote_ratio", "company_location", "company_size"],
  "metrics": {"mae": 12636.95, "rmse": 17850.19, "r2": 0.907}
}
```

---

## Error contract

Every failure — validation, auth, missing model, unhandled exception — returns
the same envelope, so a client only ever writes one parser.

```json
{
  "error": "validation_error",
  "detail": [
    {
      "type": "enum",
      "loc": ["body", "experience_level"],
      "msg": "Input should be 'EN', 'MI', 'SE' or 'EX'",
      "input": "PRINCIPAL"
    }
  ],
  "request_id": "815d2532089e461182dede8c26c8df1b"
}
```

| Status | `error` | Cause |
| --- | --- | --- |
| 401 | `http_error` | Missing or wrong `X-API-Key`. |
| 404 | `http_error` | Unknown route. |
| 413 | `http_error` | Batch larger than `MAX_BATCH_SIZE`. |
| 422 | `validation_error` | Payload failed the Pydantic contract. |
| 500 | `inference_failed` | Estimator raised on a well-formed payload. |
| 500 | `internal_error` | Anything unhandled. Message is deliberately opaque. |
| 503 | `model_unavailable` | Artefact not loaded; the service is not ready. |

Tracebacks are logged, never serialised. The `500 internal_error` body carries a
fixed string plus the request id.

---

## Local setup

Requires Python 3.11 or newer.

```bash
git clone <your-repo-url>
cd salary-inference-api
```

```bash
python3 -m venv .venv && source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate`.

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Everything in `.env` has a working default. The two worth setting are
`MODEL_PATH` (if the artefact lives outside `models/`) and `API_KEY` (leave
blank to disable auth locally).

| Variable | Default | Notes |
| --- | --- | --- |
| `ENVIRONMENT` | `development` | `production` makes `API_KEY` mandatory and turns a missing artefact into a startup failure. |
| `LOG_LEVEL` | `INFO` | |
| `MODEL_PATH` | `models/model.pkl` | Relative paths resolve against the repo root. |
| `API_KEY` | *(unset)* | Blank disables authentication. |
| `ALLOWED_ORIGINS` | `*` | Comma-separated browser origins. |
| `MAX_BATCH_SIZE` | `256` | Upper bound for `/predict/batch`. |

Run the development server:

```bash
uvicorn main:app --reload
```

Then open <http://127.0.0.1:8000/docs>.

For a production-shaped run — no reloader, multiple workers, bound to all
interfaces:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

Each worker loads its own copy of the artefact, so memory scales linearly with
`--workers`. Size accordingly.

---

## Training an artefact

The service needs `models/model.pkl` to serve predictions. Point the trainer at
a CSV carrying the eight feature columns plus `salary_in_usd`:

```bash
python scripts/train_model.py --data data/salaries.csv --algorithm random_forest
```

Swap the estimator without touching the API:

```bash
python scripts/train_model.py --data data/salaries.csv --algorithm xgboost
```

To bring the service up with no dataset on hand, fit on generated rows:

```bash
python scripts/train_model.py --synthetic
```

> The `models/model.pkl` currently checked in was produced by `--synthetic`. It
> exists so the service runs immediately after cloning. Replace it with the
> artefact from the modelling phase before reading anything into its output.

The script writes a bundle rather than a bare estimator:

```python
{
    "model": Pipeline([("preprocessor", ColumnTransformer), ("model", Regressor)]),
    "metadata": {"name", "version", "algorithm", "trained_at",
                 "target", "features", "metrics"},
}
```

`SalaryPredictor.load` also accepts a bare pickled estimator, so artefacts
produced before the metadata convention existed still load — they just report
`version: unknown` on `/model`.

---

## Tests and linting

```bash
pip install -r requirements-dev.txt
```

```bash
pytest
```

The suite fits a miniature 12-tree forest into a temp directory and exercises the
real load-and-predict path rather than a mock, so a pickle or column-order
regression fails here instead of in staging. It covers the happy path, batch
ordering, every validation rejection, API-key enforcement, and the cold-start
503.

```bash
ruff check .
```

---

## Performance

Measured on the checked-in 300-tree forest, Apple silicon, single process:

| Batch size | Total | Per row |
| --- | --- | --- |
| 1 | 76 ms | 76 ms |
| 64 | 97 ms | 1.5 ms |
| 256 | 74 ms | 0.29 ms |

Roughly 45 ms of every call is the forest's own `predict`, which is dominated by
joblib's thread dispatch across 300 estimators and is therefore near-constant
regardless of batch size. The practical consequences:

- Batching is close to free. Clients scoring more than one posting should use
  `/predict/batch`; 256 rows cost about the same wall-clock as one.
- Single-row latency is bounded by the model, not the framework. If it needs to
  drop, the lever is a smaller forest or `n_jobs=1` for single-row work — not
  the serving layer.
- The per-tree interval adds ~30 ms because it re-runs each estimator
  individually. It is a deliberate trade: a bare point estimate would be faster,
  and a caller that does not need the band can be served by an artefact whose
  estimator does not expose one.

Handlers are `async` but the inference call is synchronous and CPU-bound, so it
occupies the event loop for its duration. That is the right call for a
single-purpose inference service where the model *is* the work; a service mixing
inference with I/O should move `predict` to a thread pool.

---

## Design decisions

**`extra="forbid"` on the input schema.** Silently ignoring an unknown field
means a client that sends `job_titel` gets a confident prediction computed
without a job title. A 422 is far cheaper than the resulting bug report.

**Separate liveness and readiness.** `/health` stays 200 while the process is
alive and reports model state in the body; `/ready` returns 503 until the
artefact is in memory. Collapsing the two makes an orchestrator restart
containers that are merely still warming up.

**Fail fast in production, degrade locally.** A missing artefact aborts startup
when `ENVIRONMENT=production`, so a broken replica never enters the load
balancer. In development the service still boots, reports itself unready, and
lets you train a model without restarting anything.

**A string, not a list, for `ALLOWED_ORIGINS`.** pydantic-settings JSON-decodes
complex types read from the environment, which makes `ALLOWED_ORIGINS=a,b` a
hard error rather than a two-element list. The field is a string and the split
happens in a property.

**Normalisation in a `BeforeValidator`.** `StringConstraints(to_upper=True)`
applies its transforms *after* the pattern check in Pydantic v2, so `"us"` would
be rejected before it was ever upper-cased. The country and title normalisers
run first, then the constraint.

### Known limitations

- Authentication is a single static key. Real multi-tenant deployments want
  per-client keys with rotation, or OAuth2 with scopes.
- No rate limiting. Add it at the ingress or with a Redis-backed limiter.
- The confidence interval is the dispersion of the ensemble, not a calibrated
  prediction interval. It reflects model uncertainty, not the residual variance
  of the target — quantile regression or conformal prediction would be needed
  for the latter.
- No metrics export. A Prometheus middleware exposing request counts, latency
  histograms and prediction distributions is the natural next addition, and is
  what would catch feature drift in production.

---

## Project structure

```
salary-inference-api/
├── app/
│   ├── __init__.py
│   ├── config.py           # pydantic-settings, cached singleton, logging setup
│   ├── dependencies.py     # model accessor + API-key guard
│   ├── predictor.py        # artefact loading, DataFrame projection, inference
│   └── schemas.py          # request/response contracts
├── models/
│   └── model.pkl           # serialised pipeline + metadata
├── scripts/
│   └── train_model.py      # fit, evaluate, serialise
├── tests/
│   ├── conftest.py         # fixtures: temp artefact, plain and secured clients
│   └── test_api.py
├── main.py                 # lifespan, middleware, error handlers, routes
├── pyproject.toml          # pytest, ruff, coverage config
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── .gitignore
```

---

## License

MIT.
