"""
Evaluate leaderboard quality + paper trading performance against live-promotion gates.
Writes data/promotion_report.json — read by live_promotion_lock.py at launch.

Run manually:  python3 -m app.promotion_checker
Auto-run:      launcher calls it after each nightly EvolutionLab run
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# ── Paths (absolute so this module runs from any cwd) ───────────────────────
BASE_DIR          = Path(__file__).resolve().parent.parent
LEADERBOARD_PATH  = BASE_DIR / "data" / "walk_forward_leaderboard.csv"
AUDIT_DB_PATH     = BASE_DIR / "data" / "audit.db"
TRADES_DB_PATH    = BASE_DIR / "data" / "trades.db"
REPORT_PATH       = BASE_DIR / "data" / "promotion_report.json"

# ── Gate thresholds ──────────────────────────────────────────────────────────
MIN_SYMBOLS_COVERED   = 2       # leaderboard must cover at least this many distinct symbols
STARTING_BALANCE      = 500.0   # Must match config.json starting_balance
MIN_GA_DAYS           = 3      # distinct UTC calendar days with a completed GA run
MIN_LEADERBOARD_ROWS  = 5      # total rows in leaderboard
MIN_OOS_SHARPE        = 0.10    # best OOS Sharpe in leaderboard
MIN_PAPER_TRADES      = 15     # closed paper trades (total)
MIN_WIN_RATE          = 0.40   # win rate on last 30 closed paper trades
MAX_DRAWDOWN_PCT      = 0.15   # abs(min(0, total_pnl)) / starting_balance
MAX_STALENESS_DAYS    = 2      # days since last completed GA run


# ── Shared helpers ───────────────────────────────────────────────────────────

def _load_leaderboard() -> pd.DataFrame | None:
    if not LEADERBOARD_PATH.exists():
        return None
    try:
        df = pd.read_csv(LEADERBOARD_PATH)
        return df if not df.empty else None
    except Exception:
        return None


def _best_genome(df: pd.DataFrame | None) -> dict:
    if df is None or df.empty:
        return {}
    sharpe_col = "oos_sharpe" if "oos_sharpe" in df.columns else "avg_sharpe"
    if sharpe_col not in df.columns or not df[sharpe_col].notna().any():
        return {}
    row = df.loc[df[sharpe_col].idxmax()]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def _fetch_closed_paper_trades() -> tuple[list[float], list[float]]:
    """
    Returns (all_pnl, last30_pnl) for closed paper trades.
    Uses closed_at IS NOT NULL if the column exists; falls back to pnl != 0.
    """
    if not TRADES_DB_PATH.exists():
        return [], []
    try:
        conn = sqlite3.connect(str(TRADES_DB_PATH))
        cur = conn.cursor()
        columns = {row[1] for row in cur.execute("PRAGMA table_info(trades)")}
        has_closed_at = "closed_at" in columns

        if has_closed_at:
            all_rows = cur.execute(
                "SELECT pnl FROM trades WHERE mode='paper' AND closed_at IS NOT NULL"
                " AND note != 'exit_orphaned_restart' ORDER BY closed_at ASC"
            ).fetchall()
            last30_rows = cur.execute(
                "SELECT pnl FROM trades WHERE mode='paper' AND closed_at IS NOT NULL"
                " AND note != 'exit_orphaned_restart' ORDER BY closed_at DESC LIMIT 30"
            ).fetchall()
        else:
            all_rows = cur.execute(
                "SELECT pnl FROM trades WHERE mode='paper' AND pnl != 0"
                " AND note != 'exit_orphaned_restart' ORDER BY id ASC"
            ).fetchall()
            last30_rows = cur.execute(
                "SELECT pnl FROM trades WHERE mode='paper' AND pnl != 0"
                " AND note != 'exit_orphaned_restart' ORDER BY id DESC LIMIT 30"
            ).fetchall()

        conn.close()
        return [r[0] for r in all_rows], [r[0] for r in last30_rows]
    except Exception:
        return [], []


def _ga_completed_run_dates() -> list[str]:
    """
    Returns list of UTC calendar date strings (YYYY-MM-DD) on which a full
    GA run completed (i.e. a generation event with gen==10 was logged).
    Falls back to Python-side filtering if SQLite json_extract is unavailable.
    """
    if not AUDIT_DB_PATH.exists():
        return []
    try:
        conn = sqlite3.connect(str(AUDIT_DB_PATH))
        cur = conn.cursor()

        # Try SQLite json_extract first (requires SQLite >= 3.38)
        try:
            rows = cur.execute(
                "SELECT ts FROM audit_events "
                "WHERE event_type='evolution_lab_generation' "
                "AND json_extract(payload_json, '$.gen') = 10"
            ).fetchall()
        except sqlite3.OperationalError:
            # json_extract not supported — filter in Python
            all_rows = cur.execute(
                "SELECT ts, payload_json FROM audit_events "
                "WHERE event_type='evolution_lab_generation'"
            ).fetchall()
            rows = []
            for ts, pj in all_rows:
                try:
                    if json.loads(pj).get("gen") == 10:
                        rows.append((ts,))
                except Exception:
                    pass

        conn.close()

        dates = set()
        for (ts,) in rows:
            try:
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                dates.add(dt.astimezone(timezone.utc).date().isoformat())
            except Exception:
                pass
        return sorted(dates)
    except Exception:
        return []


def _last_ga_run_ts() -> datetime | None:
    """Return UTC datetime of the most recent completed GA run, or None."""
    if not AUDIT_DB_PATH.exists():
        return None
    try:
        conn = sqlite3.connect(str(AUDIT_DB_PATH))
        cur = conn.cursor()
        try:
            row = cur.execute(
                "SELECT MAX(ts) FROM audit_events "
                "WHERE event_type='evolution_lab_generation' "
                "AND json_extract(payload_json, '$.gen') = 10"
            ).fetchone()
        except sqlite3.OperationalError:
            all_rows = cur.execute(
                "SELECT ts, payload_json FROM audit_events "
                "WHERE event_type='evolution_lab_generation'"
            ).fetchall()
            max_ts = None
            for ts, pj in all_rows:
                try:
                    if json.loads(pj).get("gen") == 10:
                        max_ts = ts if max_ts is None else max(max_ts, ts)
                except Exception:
                    pass
            row = (max_ts,)
        conn.close()
        if not row or not row[0]:
            return None
        dt = datetime.fromisoformat(row[0])
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


# ── Gate functions ────────────────────────────────────────────────────────────

def _gate(name: str, passed: bool, value: Any, threshold: Any, message: str) -> dict:
    return {"name": name, "passed": passed, "value": value, "threshold": threshold, "message": message}


def _gate_ga_runs() -> dict:
    dates = _ga_completed_run_dates()
    n = len(dates)
    return _gate(
        "ga_runs", n >= MIN_GA_DAYS, n, MIN_GA_DAYS,
        f"{n} completed GA day(s) (need {MIN_GA_DAYS})"
        + (f" — latest: {dates[-1]}" if dates else ""),
    )


def _gate_leaderboard_populated(df: pd.DataFrame | None) -> dict:
    n = len(df) if df is not None else 0
    return _gate(
        "leaderboard_populated", n >= MIN_LEADERBOARD_ROWS, n, MIN_LEADERBOARD_ROWS,
        f"{n} leaderboard rows (need {MIN_LEADERBOARD_ROWS})",
    )


REQUIRED_METRIC_SCHEMA_VERSION = 2  # Must match LEADERBOARD_SCHEMA_VERSION in evolution_lab.py


def _gate_oos_sharpe(df: pd.DataFrame | None) -> dict:
    if df is None or df.empty:
        return _gate("oos_sharpe", False, 0.0, MIN_OOS_SHARPE,
                     f"best OOS Sharpe 0.000 (need {MIN_OOS_SHARPE:.1f}) — no v{REQUIRED_METRIC_SCHEMA_VERSION} rows yet")
    # Only count rows from the current metric schema (correct fees, slippage, drawdown penalty)
    if "metric_schema_version" in df.columns:
        df = df[df["metric_schema_version"] == REQUIRED_METRIC_SCHEMA_VERSION]
    else:
        return _gate("oos_sharpe", False, 0.0, MIN_OOS_SHARPE,
                     f"best OOS Sharpe 0.000 — leaderboard has no metric_schema_version column (run GA to rebuild)")
    if df.empty:
        return _gate("oos_sharpe", False, 0.0, MIN_OOS_SHARPE,
                     f"best OOS Sharpe 0.000 — no v{REQUIRED_METRIC_SCHEMA_VERSION} rows yet; waiting for first post-fix GA run")
    sharpe_col = "oos_sharpe" if "oos_sharpe" in df.columns else "avg_sharpe"
    valid = df[sharpe_col].dropna()
    best = round(float(valid.max()), 4) if not valid.empty else 0.0
    return _gate(
        "oos_sharpe", best >= MIN_OOS_SHARPE, best, MIN_OOS_SHARPE,
        f"best OOS Sharpe {best:.3f} (need {MIN_OOS_SHARPE:.1f})",
    )


def _gate_symbols_covered(df: pd.DataFrame | None) -> dict:
    if df is None or df.empty or "symbol" not in df.columns:
        n = 0
    else:
        n = len(set(df["symbol"].dropna().unique()))
    passes = n >= MIN_SYMBOLS_COVERED
    msg = f"{n} distinct symbols in leaderboard (need {MIN_SYMBOLS_COVERED})"
    return _gate("symbols_covered", passes, n, MIN_SYMBOLS_COVERED, msg)


def _gate_paper_trades_floor(all_pnl: list[float]) -> dict:
    n = len(all_pnl)
    return _gate(
        "paper_trades_floor", n >= MIN_PAPER_TRADES, n, MIN_PAPER_TRADES,
        f"{n} closed paper trades (need {MIN_PAPER_TRADES})",
    )


def _gate_recent_win_rate(last30: list[float]) -> dict:
    if not last30:
        wr = 0.0
    else:
        wins = sum(1 for p in last30 if p > 0)
        wr = round(wins / len(last30), 4)
    return _gate(
        "recent_win_rate", wr >= MIN_WIN_RATE, wr, MIN_WIN_RATE,
        f"win rate {wr:.1%} on last {len(last30)} closed trades (need {MIN_WIN_RATE:.0%})",
    )


def _gate_drawdown(all_pnl: list[float]) -> dict:
    total_pnl = sum(all_pnl)
    dd = round(abs(min(0.0, total_pnl)) / STARTING_BALANCE, 4)
    return _gate(
        "drawdown", dd <= MAX_DRAWDOWN_PCT, dd, MAX_DRAWDOWN_PCT,
        f"drawdown {dd:.1%} of starting balance (max {MAX_DRAWDOWN_PCT:.0%})",
    )


def _gate_leaderboard_recency(df: pd.DataFrame | None) -> dict:
    if df is None:
        return _gate("leaderboard_recency", False, None, MAX_STALENESS_DAYS,
                     "no leaderboard — cannot assess recency")
    last_run = _last_ga_run_ts()
    if last_run is None:
        return _gate("leaderboard_recency", False, None, MAX_STALENESS_DAYS,
                     "no completed GA run found in audit log")
    now = datetime.now(timezone.utc)
    age_days = round((now - last_run).total_seconds() / 86400, 2)
    return _gate(
        "leaderboard_recency", age_days <= MAX_STALENESS_DAYS, age_days, MAX_STALENESS_DAYS,
        f"last GA run {age_days:.1f} day(s) ago (max {MAX_STALENESS_DAYS})",
    )


# ── Public API ────────────────────────────────────────────────────────────────

def run_checks() -> dict:
    """Evaluate all gates, write data/promotion_report.json, return the report."""
    now = datetime.now(timezone.utc)
    df = _load_leaderboard()
    all_pnl, last30_pnl = _fetch_closed_paper_trades()

    gates = [
        _gate_ga_runs(),
        _gate_leaderboard_populated(df),
        _gate_oos_sharpe(df),
        _gate_symbols_covered(df),
        _gate_paper_trades_floor(all_pnl),
        _gate_recent_win_rate(last30_pnl),
        _gate_drawdown(all_pnl),
        _gate_leaderboard_recency(df),
    ]

    passed = sum(1 for g in gates if g["passed"])
    eligible = passed == len(gates)

    report: dict[str, Any] = {
        "eligible": eligible,
        "evaluated_at": now.isoformat(),
        "gates": gates,
        "best_genome": _best_genome(df),
        "summary": (
            f"{passed}/{len(gates)} gates passed — "
            f"{'ELIGIBLE for live trading' if eligible else 'not eligible for live trading'}"
        ),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    return report


def main() -> None:
    report = run_checks()
    status = "✓ ELIGIBLE" if report["eligible"] else "✗ NOT ELIGIBLE"
    print(f"\n[promotion_checker] {report['summary']}")
    print(f"[promotion_checker] {status}\n")
    for gate in report["gates"]:
        mark = "PASS" if gate["passed"] else "FAIL"
        print(f"  [{mark}] {gate['name']:<25}  {gate['message']}")
    print(f"\n[promotion_checker] report written → {REPORT_PATH}")


if __name__ == "__main__":
    main()
