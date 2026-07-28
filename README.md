# ML Agent — LangGraph + MLflow + Ollama + FastAPI + Docker

A config-driven machine learning pipeline wrapped in a **decision agent**: instead of just training a model and stopping, a [LangGraph](https://github.com/langchain-ai/langgraph) state graph decides — deterministically, based on a validation metric — whether to promote the model to the [MLflow](https://mlflow.org/) Model Registry or retrain with a variation. A local LLM ([Ollama](https://ollama.com/)) then writes a plain-language explanation of that decision, with a safe fallback if the LLM is unavailable. The result is served through a [FastAPI](https://fastapi.tiangolo.com/) endpoint and monitored through a [Streamlit](https://streamlit.io/) dashboard, all containerized with Docker.

> **Why this project exists:** this is a portfolio/learning project built to get hands-on engineering experience with Docker, FastAPI, LangGraph, and MLflow — not a research contribution. The dataset (California housing) is intentionally simple; the point is the system around it. See [Known limitations](#known-limitations--next-steps) for an honest account of what's *not* production-grade here.

[![CI](https://github.com/Anxinho98/ml-agent-langgraph-mlflow/actions/workflows/ci.yaml/badge.svg)](https://github.com/Anxinho98/ml-agent-langgraph-mlflow/actions/workflows/ci.yaml)

---

## Architecture

```mermaid
flowchart TD
    A[Ingest<br/>ingest.py] --> B[Preprocess<br/>train / val / test split]
    B --> C[Train<br/>GridSearchCV]
    C --> D[Evaluate on VALIDATION]
    D --> E{Decision Agent<br/>LangGraph}
    E -- retrain --> C
    E -- promote or reject --> F[Evaluate on TEST<br/>once, final]
    F --> G[Explain<br/>Ollama LLM + fallback]
    G --> H[(MLflow<br/>Tracking + Registry)]
    H --> I[FastAPI<br/>/predict]
    H --> J[Streamlit<br/>Dashboard]
```

The core design decision: the agent decides using a **validation** split (checked on every retry), and computes the **test** metric exactly once, after the decision is final. This avoids leaking test information into the decision through repeated retries — see [`src/preprocess.py`](src/preprocess.py) and [`src/decision_agent.py`](src/decision_agent.py) for the full rationale.

## Key features

- **Dataset-agnostic pipeline** — every module (`ingest`, `preprocess`, `train`, `evaluate`) reads column names, problem type, and hyperparameters from a YAML config. Adding a new dataset means writing a new config file, not touching code.
- **LangGraph decision agent** — a real state graph (`train → evaluate → decide → (retrain | finalize)`), not just a linear script. The decision (promote / retrain / reject) is deterministic and reproducible, based on a configurable metric and threshold.
- **No train/val/test leakage** — the agent's retries only ever look at the validation split. The test split is evaluated once, after the decision is locked in, so the reported metric is an honest estimate.
- **LLM explanation with graceful fallback** — a local Ollama model writes a natural-language summary of the decision. If Ollama is unreachable, the pipeline falls back to a deterministic text summary instead of failing. The LLM never influences the decision itself.
- **MLflow tracking + registry** — every run logs parameters, validation metrics per retry, final validation/test metrics, the decision tag, and the LLM explanation (as both a tag and a text artifact). Promoted models are versioned in the Model Registry.
- **FastAPI serving** — loads the latest registered model (preprocessor + estimator combined in a single sklearn `Pipeline`) once at startup, validates incoming features, and returns clear `422` errors listing exactly what's missing.
- **Streamlit dashboard** — reads directly from the MLflow tracking API: KPIs, validation metric evolution, run history, the latest LLM explanation, and registered model versions.
- **Dockerized** — separate images for the MLflow server and the API/trainer, orchestrated with Docker Compose.
- **Tested + CI** — a pytest suite (ingestion validation, split proportions, no-leakage checks, agent decision branches, API endpoints) runs automatically on every push via GitHub Actions.

## Project structure

```
ai-agent/
├── configs/
│   └── california_housing.yaml   # dataset, split ratios, model grid, decision threshold, LLM config
├── src/
│   ├── ingest.py                  # loads data from sklearn or CSV, validates config
│   ├── preprocess.py              # train/val/test split + ColumnTransformer
│   ├── train.py                   # GridSearchCV over the configured model
│   ├── evaluate.py                # metrics on any split (train/val/test)
│   ├── decision_agent.py          # the LangGraph state graph
│   ├── explain.py                 # Ollama LLM explanation + fallback
│   └── mlflow_registry.py         # logs everything to MLflow, registers the model
├── api/
│   └── main.py                    # FastAPI: /health, /predict
├── tests/                         # pytest suite (see below)
├── dashboard.py                   # Streamlit monitoring dashboard
├── Dockerfile                     # API / trainer image
├── Dockerfile.mlflow              # MLflow server image
├── docker-compose.yml             # orchestrates mlflow + trainer + api
├── requirements.txt               # runtime dependencies
├── requirements-dev.txt           # + pytest, httpx
└── .github/workflows/ci.yaml      # runs the test suite on every push
```

## Quickstart

### Option A — Docker Compose (recommended)

```bash
# 1. Start MLflow (stays running)
docker compose up -d mlflow

# 2. Run the pipeline once: ingest -> preprocess -> agent -> register
docker compose run --rm trainer

# 3. Start the API (only works once step 2 has registered a model)
docker compose up -d api
```

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"MedInc": 8.3, "HouseAge": 30, "AveRooms": 6.1, "AveBedrms": 1.0, "Population": 800, "AveOccup": 2.5, "Latitude": 34.1, "Longitude": -118.3}}'
```

### Option B — local Python (no Docker)

```bash
pip install -r requirements.txt

mlflow server --host 0.0.0.0 --port 5000 &

python src/mlflow_registry.py --config configs/california_housing.yaml

CONFIG_PATH=configs/california_housing.yaml uvicorn api.main:app --reload --port 8000
```

### Enabling the LLM explanation node

Install [Ollama](https://ollama.com/download), pull a small model, and make sure `llm.enabled: true` in your config:

```bash
ollama pull llama3.2
```

If Ollama isn't running, `explain.py` automatically falls back to a deterministic summary — the pipeline never breaks because of it.

### Dashboard

```bash
pip install streamlit
CONFIG_PATH=configs/california_housing.yaml streamlit run dashboard.py
```

## Configuration

Everything dataset-specific lives in a single YAML file (see [`configs/california_housing.yaml`](configs/california_housing.yaml)):

```yaml
dataset:
  name: california_housing
  source: sklearn            # or "csv"
  target_column: MedHouseVal
  problem_type: regression   # or "classification"

preprocessing:
  numeric_features: [MedInc, HouseAge, ...]
  test_size: 0.2
  val_size: 0.2              # both are fractions of the TOTAL dataset

model:
  type: random_forest
  param_grid:
    n_estimators: [100, 200]
    max_depth: [10, 20, null]

decision:
  metric: rmse
  threshold: 0.6
  direction: minimize         # "maximize" for accuracy/f1

mlflow:
  tracking_uri: http://localhost:5000
  experiment_name: agent_models
  registered_model_name: california_housing_rf

llm:
  enabled: true
  provider: ollama
  model: llama3.2
  host: http://localhost:11434
```

To use a different dataset: copy this file, point `dataset.source`/`path`/`target_column` at your data, adjust `preprocessing.numeric_features`/`categorical_features`, and set `problem_type`/`decision.metric`/`direction` accordingly. No code changes required.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

24 tests covering config validation, split proportions and leakage checks, the two decision-agent branches (promote / reject after max retries), the LLM fallback behavior, and the API endpoints (`/health`, `/predict`, missing-feature validation).

## Known limitations & next steps

This project intentionally stops short of "production-grade" in a few places, since the goal was breadth of tooling experience rather than shipping a real product:

- **No authentication** on the API — anyone reaching the port can request predictions.
- **CORS is fully open** (`*`) on the MLflow server — convenient for local/ngrok development, not something to expose publicly as-is.
- **SQLite as the MLflow backend** — fine for a single-user project, wouldn't hold up under concurrent writes; a real deployment would use Postgres.
- **No `HEALTHCHECK`/`depends_on: condition: service_healthy`** in Docker Compose — the `api` service can start before `mlflow` is actually ready to serve requests.
- **No nested MLflow runs** — retries are logged as metrics with a `step`, not as child runs, so comparing hyperparameters across retries side-by-side in the UI isn't as clean as it could be.
- **No hallucination guardrails on the LLM explanation node** — the prompt asks the model not to invent data, but there's no verification step confirming it didn't.
- **The API always serves the latest model version** — there's no way to pin a specific version, which matters if a worse model ever gets promoted by mistake.

## Tech stack

Python · scikit-learn · LangGraph · MLflow · Ollama · FastAPI · Streamlit · Docker / Docker Compose · pytest · GitHub Actions

## License

MIT