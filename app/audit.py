from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/audit.db")


def init_audit() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            event_type TEXT,
            status TEXT,
            payload_json TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_event(event_type: str, status: str = "ok", payload: dict | None = None) -> None:
    init_audit()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO audit_events (ts, event_type, status, payload_json) VALUES (?, ?, ?, ?)",
        (
            datetime.now(timezone.utc).isoformat(),
            event_type,
            status,
            json.dumps(payload or {}, default=str),
        ),
    )
    conn.commit()
    conn.close()
