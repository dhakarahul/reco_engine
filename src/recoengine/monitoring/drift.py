import sqlite3
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "events.db"
TRAIN_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "train.parquet"


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 5) -> float:
    """Computes Population Stability Index (PSI) between baseline and production distributions."""
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    # Define bins based on reference quantiles
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(reference, quantiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    curr_counts, _ = np.histogram(current, bins=bin_edges)

    # Normalize to probabilities and apply smoothing to avoid zero division
    ref_probs = np.clip(ref_counts / len(reference), 1e-4, 1.0)
    curr_probs = np.clip(curr_counts / len(current), 1e-4, 1.0)

    psi = np.sum((curr_probs - ref_probs) * np.log(curr_probs / ref_probs))
    return float(psi)


def generate_drift_and_health_report() -> Dict[str, Any]:
    """Reads telemetry and feedback from SQLite and compares against training distribution."""
    if not DB_PATH.exists():
        return {"status": "no_telemetry_found", "message": "No events recorded in database yet."}

    conn = sqlite3.connect(str(DB_PATH))
    metrics_df = pd.read_sql_query("SELECT * FROM request_metrics", conn)
    feedback_df = pd.read_sql_query("SELECT * FROM feedback_events", conn)
    conn.close()

    report: Dict[str, Any] = {
        "total_served_requests": len(metrics_df),
        "total_feedback_events": len(feedback_df),
    }

    # 1. Latency Profile
    if not metrics_df.empty:
        report["latency"] = {
            "p50_ms": float(np.percentile(metrics_df["latency_ms"], 50)),
            "p95_ms": float(np.percentile(metrics_df["latency_ms"], 95)),
            "p99_ms": float(np.percentile(metrics_df["latency_ms"], 99)),
            "max_ms": float(metrics_df["latency_ms"].max()),
        }
        report["status_code_distribution"] = metrics_df["status_code"].value_counts().to_dict()

    # 2. Rating Drift Check
    if not feedback_df.empty and TRAIN_PARQUET_PATH.exists():
        train_df = pd.read_parquet(TRAIN_PARQUET_PATH)
        baseline_ratings = train_df["rating"].to_numpy()
        production_ratings = feedback_df["rating"].to_numpy()

        rating_psi = compute_psi(baseline_ratings, production_ratings)
        report["drift"] = {
            "rating_psi": round(rating_psi, 4),
            "status": "stable" if rating_psi < 0.1 else "moderate_shift" if rating_psi < 0.25 else "significant_drift",
            "production_mean_rating": round(float(production_ratings.mean()), 2),
            "training_mean_rating": round(float(baseline_ratings.mean()), 2)
        }
    else:
        report["drift"] = {
            "status": "insufficient_data",
            "message": "Awaiting more production feedback events."
        }

    return report


if __name__ == "__main__":
    import json
    report = generate_drift_and_health_report()
    print("\n================ SYSTEM HEALTH & TELEMETRY REPORT ================")
    print(json.dumps(report, indent=2))
    print("==================================================================")