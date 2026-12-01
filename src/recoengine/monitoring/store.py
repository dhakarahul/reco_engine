
import sqlite3
import time
from pathlib import Path
from typing import Optional

# Anchor DB path relative to the reco_engine root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "events.db"


def init_db(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            rating REAL NOT NULL,
            event_type TEXT NOT NULL,
            created_at REAL NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS request_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            endpoint TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            user_id INTEGER,
            is_fallback INTEGER,
            created_at REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def record_feedback(user_id: int, item_id: int, rating: float, event_type: str = "rating"):
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO feedback_events (user_id, item_id, rating, event_type, created_at) VALUES (?, ?, ?, ?, ?)",
        (user_id, item_id, rating, event_type, time.time())
    )
    conn.commit()
    conn.close()


def log_request_metric(endpoint: str, status_code: int, latency_ms: float, user_id: Optional[int] = None, is_fallback: bool = False):
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO request_metrics (endpoint, status_code, latency_ms, user_id, is_fallback, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (endpoint, status_code, latency_ms, user_id, int(is_fallback), time.time())
    )
    conn.commit()
    conn.close()