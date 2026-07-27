"""SQLite-backed audit trail for every arbitration.

Same philosophy as the rest of this repo's storage: zero infrastructure,
one portable file, full history inspectable with any SQLite browser.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

from src.models import ArbitrationResult

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "arbitrations.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS arbitrations (
    arbitration_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    quality_score REAL NOT NULL,
    confidence REAL NOT NULL,
    short_circuited INTEGER NOT NULL,
    num_confirmed_issues INTEGER NOT NULL,
    num_dismissed_flags INTEGER NOT NULL,
    num_disagreements INTEGER NOT NULL,
    total_latency_ms REAL NOT NULL,
    label TEXT,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_arbitrations_timestamp ON arbitrations(timestamp);
"""


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(_SCHEMA)
    return conn


def save_arbitration(result: ArbitrationResult, db_path: Path = DB_PATH) -> None:
    conn = _connect(db_path)
    with conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO arbitrations
                (arbitration_id, timestamp, quality_score, confidence, short_circuited,
                 num_confirmed_issues, num_dismissed_flags, num_disagreements,
                 total_latency_ms, label, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.arbitration_id,
                result.timestamp.isoformat(),
                result.verdict.quality_score,
                result.verdict.confidence,
                int(result.short_circuited),
                len(result.verdict.confirmed_issues),
                len(result.verdict.dismissed_flags),
                len(result.disagreements),
                result.total_latency_ms,
                result.request.label,
                result.model_dump_json(),
            ),
        )
    conn.close()


def get_arbitration(arbitration_id: str, db_path: Path = DB_PATH) -> Optional[ArbitrationResult]:
    conn = _connect(db_path)
    row = conn.execute(
        "SELECT result_json FROM arbitrations WHERE arbitration_id = ?", (arbitration_id,)
    ).fetchone()
    conn.close()
    if row is None:
        return None
    return ArbitrationResult.model_validate_json(row[0])


def list_recent(n: int = 50, db_path: Path = DB_PATH) -> List[ArbitrationResult]:
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT result_json FROM arbitrations ORDER BY timestamp DESC LIMIT ?", (n,)
    ).fetchall()
    conn.close()
    return [ArbitrationResult.model_validate_json(r[0]) for r in rows]


def count_arbitrations(db_path: Path = DB_PATH) -> int:
    conn = _connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM arbitrations").fetchone()[0]
    conn.close()
    return count
