"""Persist only allowlisted operational metrics; never prompts or answers."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from math import isfinite
import sqlite3

DEFAULT_DB = Path(__file__).resolve().parents[2] / "logs" / "rag_requests.sqlite3"

FIELDS = (
    "request_id", "timestamp_utc", "http_status", "outcome", "http_seconds",
    "retrieval_seconds", "generation_seconds", "total_seconds", "context_chunks",
    "retrieved_chunks", "llm_call_count", "prompt_tokens", "generated_tokens",
    "scope_guard_triggered", "rewrite_attempted", "citation_ids_valid",
)
TIMINGS = {"retrieval_seconds", "generation_seconds", "total_seconds"}
COUNTS = {"context_chunks", "retrieved_chunks", "llm_call_count", "prompt_tokens", "generated_tokens"}
FLAGS = {"scope_guard_triggered", "rewrite_attempted", "citation_ids_valid"}
OUTCOMES = {
    "success", "insufficient_context", "invalid_input", "busy", "service_unavailable",
    "generation_failed", "structured_validation_failed", "citation_validation_failed",
    "word_limit_exceeded", "truncated_response", "server_error",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def normalize_metrics(metrics):
    safe = {}
    for key in TIMINGS | COUNTS | FLAGS:
        value = metrics.get(key)
        if key in TIMINGS:
            safe[key] = float(value) if type(value) in (int, float) and isfinite(value) and value >= 0 else None
        elif key in COUNTS:
            safe[key] = value if type(value) is int and 0 <= value < 2**63 else None
        else:
            safe[key] = int(value) if type(value) is bool else None
    return safe


class TelemetryStore:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS request_metrics (
                        request_id TEXT PRIMARY KEY,
                        timestamp_utc TEXT NOT NULL,
                        http_status INTEGER NOT NULL,
                        outcome TEXT NOT NULL,
                        http_seconds REAL NOT NULL,
                        retrieval_seconds REAL,
                        generation_seconds REAL,
                        total_seconds REAL,
                        context_chunks INTEGER,
                        retrieved_chunks INTEGER,
                        llm_call_count INTEGER,
                        prompt_tokens INTEGER,
                        generated_tokens INTEGER,
                        scope_guard_triggered INTEGER,
                        rewrite_attempted INTEGER,
                        citation_ids_valid INTEGER
                    )
                """)
                connection.execute("CREATE INDEX IF NOT EXISTS ix_request_time ON request_metrics(timestamp_utc)")

    def record(self, request_id, http_status, outcome, http_seconds, metrics=None):
        data = {
            "request_id": request_id,
            "timestamp_utc": utc_now(),
            "http_status": http_status,
            "outcome": outcome if outcome in OUTCOMES else "server_error",
            "http_seconds": max(0.0, float(http_seconds)),
            **normalize_metrics(metrics or {}),
        }
        with closing(sqlite3.connect(self.path, timeout=2)) as connection, connection:
            connection.execute(
                f"INSERT INTO request_metrics ({', '.join(FIELDS)}) VALUES ({', '.join('?' for _ in FIELDS)})",
                tuple(data[field] for field in FIELDS)
            )

    def read(self, since=None, limit=5000):
        """Latest N events in UTC; does not create or mutate the database."""
        if not self.path.is_file():
            return []
        limit = min(5000, max(1, int(limit)))
        uri = self.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=2)) as connection:
            connection.row_factory = sqlite3.Row
            query = f"SELECT {', '.join(FIELDS)} FROM request_metrics"
            params = []
            if since is not None:
                query += " WHERE timestamp_utc >= ?"
                params.append(since)
            query += " ORDER BY timestamp_utc DESC, rowid DESC LIMIT ?"
            params.append(limit)
            return [dict(row) for row in connection.execute(query, params)]
