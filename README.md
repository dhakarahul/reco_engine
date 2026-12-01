# RecoEngine: Production-Grade 2-Stage Recommendation Engine

A modular, production-ready recommendation system combining collaborative filtering candidate retrieval, popularity ranking fallbacks, contract-driven data validation, automated MLflow promotion gating, and local operational telemetry.

Built on **MovieLens 100K** using **Python 3.13**, **FastAPI**, **Scikit-Learn**, **Pandera**, **MLflow**, and **SQLite**.

---

## Architecture Overview

```
                          ┌───────────────────────────┐
                          │   Raw MovieLens 100K      │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                         [ Pandera Contract Checks ]
                                        │
                                        ▼
                       [ Chronological Split 80/10/10 ]
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
       [ Popularity Baseline ]                      [ SVD Latent Retrieval ]
       (Global Benchmark / Fallback)                (Candidate Generator)
                 │                                             │
                 └──────────────────────┬──────────────────────┘
                                        │
                                        ▼
                         [ MLflow Promotion Gate ]
                   (Coverage@10 Boost >= 50% & NDCG Retained)
                                        │
                                        ▼
                        artifacts/recommender_engine.pkl
                                        │
                                        ▼
                 ┌─────────────────────────────────────────────┐
                 │             FastAPI Serving Engine          │
                 │   - /recommendations/{user_id}              │
                 │   - /items/{item_id}                        │
                 │   - /events (Feedback Loop)                 │
                 │   - /monitoring/report                      │
                 └──────────────────────┬──────────────────────┘
                                        │
                                        ▼
                         [ Local SQLite Telemetry ]
                          (Latency p50/p95, Feedback)
```

---

## Project Structure

```text
reco_engine/
├── artifacts/                  # Serialized active models (recommender_engine.pkl)
├── configs/                    # System and pipeline configuration files
├── data/
│   ├── processed/              # Parquet snapshots (train, val, test, items)
│   ├── raw/                    # Downloaded raw dataset files
│   └── events.db               # SQLite operational store (latency & feedback)
├── mlruns/                     # Local MLflow tracking directory
├── scripts/
│   ├── prepare_data.py         # Ingestion, validation, chronological split
│   ├── evaluate_baseline.py    # Popularity baseline benchmarking
│   ├── train_evaluate_mf.py    # SVD vs Popularity comparative evaluation
│   └── train_and_save.py       # Offline model artifact serialization
├── src/
│   └── recoengine/
│       ├── data/
│       │   ├── ingest.py       # Data fetching and unzipping
│       │   ├── split.py        # Strict chronological splitting
│       │   └── validate.py     # Pandera DataFrame schema contracts
│       ├── evaluation/
│       │   └── metrics.py      # Recall@K, Precision@K, NDCG@K, Coverage@K
│       ├── models/
│       │   ├── matrix_factorization.py # TruncatedSVD collaborative filtering
│       │   └── popularity.py   # Global popularity baseline & fallback
│       ├── monitoring/
│       │   ├── drift.py        # Population Stability Index (PSI) & report
│       │   └── store.py        # SQLite event logging and latency telemetry
│       ├── pipelines/
│       │   └── train_and_promote.py # MLflow tracking & champion gate
│       └── serving/
│           ├── api.py          # FastAPI application & lifespan management
│           ├── engine.py       # Two-stage recommendation inference engine
│           └── schemas.py      # Pydantic request and response schemas
├── tests/
│   ├── test_api.py             # FastAPI endpoint & fallback tests
│   ├── test_data_contracts.py  # Pandera validation & orphan check tests
│   └── test_metrics.py         # Evaluation metrics unit tests
├── .dockerignore
├── Dockerfile
├── pyproject.toml              # Editable package configuration
├── requirements.txt
├── run_pipeline.ps1            # End-to-end automation script
└── README.md
```

---

## Getting Started

### 1. Prerequisites & Environment Setup

Create and activate a Python 3.13 virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and install `recoengine` in editable mode:

```powershell
pip install -r requirements.txt
pip install -e .
```

---

## Pipeline Execution

You can run the entire pipeline end-to-end using the automated PowerShell script:

```powershell
.\run_pipeline.ps1
```

Or execute each stage individually:

### Step 1: Data Ingestion & Contract Validation

Downloads MovieLens 100K, validates row integrity and schemas, enforces duplicate interaction rules, and produces a leak-free chronological 80/10/10 split:

```powershell
python scripts/prepare_data.py
```

### Step 2: Benchmark Baselines

Fits the popularity benchmark to establish ranking targets:

```powershell
python scripts/evaluate_baseline.py
```

### Step 3: Train, Evaluate & Promote (MLflow)

Trains the Truncated SVD matrix factorization candidate generator, logs parameters and metrics to MLflow, and executes the automated Quality Gate:

```powershell
python -m recoengine.pipelines.train_and_promote
```

**Quality Gate Criteria:**
* **Coverage@10 Boost**: Candidate must exceed champion coverage by $\ge 50\%$.
* **NDCG@10 Retained**: Candidate NDCG@10 must maintain $\ge 90\%$ of baseline performance.
* **Action**: If gates pass, `artifacts/recommender_engine.pkl` is updated with the candidate model.

---

## Model Evaluation Results

Evaluated on the held-out validation set ($K=10$, relevance threshold $\ge 4.0$):

| Metric | Popularity Baseline | Matrix Factorization (SVD) | Delta |
| :--- | :--- | :--- | :--- |
| **NDCG@5** | 0.2553 | 0.2537 | -0.0016 |
| **NDCG@10** | 0.2361 | 0.2310 | -0.0051 |
| **Recall@5** | 0.0489 | 0.0503 | +0.0014 |
| **Recall@10** | 0.0855 | 0.0811 | -0.0044 |
| **Coverage@10** | **0.0428** | **0.1855** | **+0.1427 (+333%)** |

*Personalized SVD candidate generation exposes over **4x more of the unique catalog** to users compared to popularity, while maintaining parity in ranking relevance.*

---

## Serving & Real-Time Inference

Start the FastAPI serving layer:

```powershell
uvicorn recoengine.serving.api:app --host 127.0.0.1 --port 8000 --reload
```

Interactive documentation is available at:
* **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Key Endpoints

#### 1. Get Recommendations (Known User)
```http
GET /recommendations/1?k=5
```
```json
{
  "user_id": 1,
  "request_id": "9d4f2b98-382a-43a0-8a71-419b16ec221b",
  "model_version": "svd-k32-run-68cea99c",
  "is_fallback": false,
  "recommendations": [
    { "item_id": 50, "title": "Star Wars (1977)", "score": 4.1205, "rank": 1 },
    { "item_id": 127, "title": "Godfather, The (1972)", "score": 3.9854, "rank": 2 },
    { "item_id": 174, "title": "Raiders of the Lost Ark (1981)", "score": 3.8451, "rank": 3 }
  ]
}
```

#### 2. Cold-Start Fallback (Unknown User)
```http
GET /recommendations/999999?k=5
```
Automatically serves non-personalized global popularity recommendations with `"is_fallback": true`.

#### 3. Capture Feedback Event
```http
POST /events
Content-Type: application/json

{
  "user_id": 1,
  "item_id": 50,
  "rating": 5.0,
  "event_type": "rating"
}
```

#### 4. System Health & Drift Diagnostics
```http
GET /monitoring/report
```
Computes real-time latency percentiles (p50, p95, p99) and Population Stability Index (PSI) drift against baseline rating distributions.

---

## Operational Monitoring & MLflow

### View Experiment Tracking
To inspect runs, parameters, and metric plots:

```powershell
mlflow ui --port 5000
```
Navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000).

### Query Local SQLite Store
Inspect request latencies and feedback records directly:

```powershell
python -m recoengine.monitoring.drift
```

---

## Automated Test Suite

Run unit and integration tests across data contracts, metrics calculations, and API endpoints:

```powershell
pytest -v
```

---

## Docker Deployment

Build and run the container locally:

```powershell
# Build image
docker build -t reco-engine:latest .

# Run container
docker run -p 8000:8000 --name reco-service reco-engine:latest
```

Check container health:
```powershell
curl http://localhost:8000/health
```