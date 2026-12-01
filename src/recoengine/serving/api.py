import os
import time
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query, Request

from recoengine.serving.engine import TwoStageRecommenderEngine
from recoengine.serving.schemas import (
    HealthResponse,
    RecommendationResponse,
    ItemMetadataResponse,
    FeedbackEvent
)
from recoengine.monitoring.store import init_db, record_feedback, log_request_metric
from recoengine.monitoring.drift import generate_drift_and_health_report

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "recommender_engine.pkl"
engine: Optional[TwoStageRecommenderEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes SQLite telemetry store and loads the active model artifact."""
    global engine
    init_db()

    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                engine = pickle.load(f)
            print(f"Recommender engine successfully loaded (version: {engine.model_version}).")
        except Exception as e:
            print(f"Error loading model artifact from {MODEL_PATH}: {e}")
            engine = None
    else:
        print(f"Warning: {MODEL_PATH} not found. Train and promote model first.")
    yield


app = FastAPI(
    title="RecoEngine API",
    description="Production-oriented local recommendation serving platform",
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    """Logs endpoint execution latency in milliseconds to local SQLite store."""
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000.0

    if request.url.path not in ["/docs", "/openapi.json", "/redoc"]:
        log_request_metric(
            endpoint=request.url.path,
            status_code=response.status_code,
            latency_ms=round(duration_ms, 2)
        )
    return response


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy" if engine is not None else "degraded",
        model_loaded=engine is not None,
        model_version=engine.model_version if engine else None
    )


@app.get("/model-info")
def get_model_info() -> Dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return {
        "model_version": engine.model_version,
        "n_factors": getattr(engine.candidate_model, "n_factors", None),
        "total_users_indexed": len(engine.candidate_model.user_to_idx),
        "total_items_indexed": len(engine.candidate_model.item_to_idx),
        "catalog_size": len(engine.items_df)
    }


@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def get_recommendations(
    user_id: int,
    k: int = Query(default=10, ge=1, le=50, description="Number of recommendations to return"),
    exclude_seen: bool = Query(default=True, description="Filter out previously interacted items")
):
    if user_id <= 0:
        raise HTTPException(status_code=400, detail="User ID must be a positive integer.")
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    result = engine.recommend(user_id=user_id, k=k, exclude_seen=exclude_seen)
    return result


@app.get("/items/{item_id}", response_model=ItemMetadataResponse)
def get_item(item_id: int):
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    item_meta = engine.get_item_details(item_id)
    if not item_meta:
        raise HTTPException(status_code=404, detail="Item not found in catalog.")
    return item_meta


@app.post("/events")
def record_event(event: FeedbackEvent):
    record_feedback(
        user_id=event.user_id,
        item_id=event.item_id,
        rating=event.rating,
        event_type=event.event_type
    )
    return {
        "status": "recorded",
        "user_id": event.user_id,
        "item_id": event.item_id,
        "rating": event.rating
    }


@app.get("/monitoring/report")
def get_monitoring_report() -> Dict[str, Any]:
    """Generates on-demand system latency percentiles and statistical drift metrics."""
    return generate_drift_and_health_report()