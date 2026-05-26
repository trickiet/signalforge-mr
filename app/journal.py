import sqlite3
import time
from pathlib import Path
from typing import Optional

DB_PATH = Path("data/trades.db")

_db_initialized = False


def init_db() -> None:
    global _db_initialized
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            ts                TEXT,
            symbol            TEXT,
            side              TEXT,
            price             REAL,
            amount            REAL,
            mode              TEXT,
            status            TEXT,
            note              TEXT,
            pnl               REAL DEFAULT 0,
            exchange_order_id TEXT DEFAULT '',
            genome_id         TEXT DEFAULT NULL,
            signal_source     TEXT DEFAULT NULL,
            decision_id       TEXT DEFAULT NULL,
            closed_at         REAL DEFAULT NULL
        )
        """
    )
    # Migration: add columns to existing DB if they're missing
    existing = {row[1] for row in cur.execute("PRAGMA table_info(trades)")}
    if "genome_id" not in existing:
        cur.execute("ALTER TABLE trades ADD COLUMN genome_id TEXT DEFAULT NULL")
    if "signal_source" not in existing:
        cur.execute("ALTER TABLE trades ADD COLUMN signal_source TEXT DEFAULT NULL")
    if "decision_id" not in existing:
        cur.execute("ALTER TABLE trades ADD COLUMN decision_id TEXT DEFAULT NULL")
    if "closed_at" not in existing:
        cur.execute("ALTER TABLE trades ADD COLUMN closed_at REAL DEFAULT NULL")
    if "regime" not in existing:
        cur.execute("ALTER TABLE trades ADD COLUMN regime TEXT DEFAULT NULL")
    conn.commit()
    conn.close()
    _db_initialized = True


def log_trade(
    ts: str,
    symbol: str,
    side: str,
    price: float,
    amount: float,
    mode: str,
    status: str,
    note: str = "",
    pnl: float = 0.0,
    exchange_order_id: str = "",
    genome_id: Optional[str] = None,
    signal_source: Optional[str] = None,
    decision_id: Optional[str] = None,
    regime: Optional[str] = None,
) -> None:
    if not _db_initialized:
        init_db()
    # Mark exit trades (non-zero pnl or exit note) with closed_at timestamp
    closed_at = time.time() if (pnl != 0.0 or "exit" in note) else None
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO trades
            (ts, symbol, side, price, amount, mode, status, note, pnl, exchange_order_id, genome_id, signal_source, decision_id, closed_at, regime)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ts,
            symbol,
            side,
            price,
            amount,
            mode,
            status,
            note,
            pnl,
            exchange_order_id,
            genome_id,
            signal_source,
            decision_id,
            closed_at,
            regime,
        ),
    )
    conn.commit()
    conn.close()


def get_closed_since(since_ts: float) -> list[dict]:
    """Return closed trades (genome_id not null) with closed_at > since_ts."""
    if not _db_initialized:
        init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT * FROM trades
        WHERE genome_id IS NOT NULL
          AND closed_at IS NOT NULL
          AND closed_at > ?
        ORDER BY closed_at
        """,
        (since_ts,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
