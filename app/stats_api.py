"""
Lightweight stats API for the SignalForge org-chart widget.
Serves JSON on port 8510 with CORS so the browser can fetch it.
No external deps — uses only stdlib.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DB_PATH           = Path("data/trades.db")
STATE_PATH        = Path("data/runtime_state.json")
LEADERBOARD_PATH  = Path("data/walk_forward_leaderboard.csv")
AUDIT_DB_PATH     = Path("data/audit.db")
CONFIG_PATH       = Path("config.json")
PORT              = 8510
MAX_DAILY_LOSS_LIMIT_PCT = 0.15


def _load_starting_balance() -> float:
    try:
        return float(json.loads(CONFIG_PATH.read_text()).get("starting_balance", 500.0))
    except Exception:
        return 500.0


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            pass
    return {}


def _load_trade_stats() -> dict:
    if not DB_PATH.exists():
        return {}

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Closed trades (pnl != 0) — single query for count/sum/wins/losses
    cur.execute(
        "SELECT COUNT(*), SUM(pnl),"
        " SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END)"
        " FROM trades WHERE pnl != 0 AND mode='paper'"
    )
    row = cur.fetchone()
    closed_count = row[0] or 0
    total_pnl    = row[1] or 0.0
    wins         = row[2] or 0
    losses       = row[3] or 0

    win_rate = round(wins / (wins + losses) * 100, 1) if (wins + losses) > 0 else 0.0

    # P&L by symbol (closed trades only)
    cur.execute(
        "SELECT symbol, COUNT(*), SUM(pnl) FROM trades WHERE pnl != 0 AND mode='paper' GROUP BY symbol ORDER BY SUM(pnl) DESC"
    )
    pnl_by_symbol = {r["symbol"]: {"count": r[1], "pnl": round(r[2], 4)} for r in cur.fetchall()}

    # Best / worst single trade
    cur.execute("SELECT symbol, side, pnl FROM trades WHERE pnl != 0 AND mode='paper' ORDER BY pnl DESC LIMIT 1")
    best_row = cur.fetchone()
    best_trade = dict(best_row) if best_row else None

    cur.execute("SELECT symbol, side, pnl FROM trades WHERE pnl != 0 AND mode='paper' ORDER BY pnl ASC LIMIT 1")
    worst_row = cur.fetchone()
    worst_trade = dict(worst_row) if worst_row else None

    # Total trade count (including open fills)
    cur.execute("SELECT COUNT(*) FROM trades WHERE mode='paper'")
    total_fills = cur.fetchone()[0] or 0

    # Recent closed trades (last 20, newest first)
    cur.execute("""
        SELECT symbol, side, price, amount, pnl, ts, closed_at, genome_id, signal_source, decision_id, note
        FROM trades
        WHERE pnl != 0 AND mode='paper'
        ORDER BY COALESCE(closed_at, 0) DESC
        LIMIT 20
    """)
    recent_closed = []
    for r in cur.fetchall():
        recent_closed.append({
            "symbol":    r["symbol"],
            "side":      r["side"],
            "price":     r["price"],
            "amount":    r["amount"] or 0,
            "pnl":       round(r["pnl"], 4),
            "ts":        r["ts"],
            "closed_at": r["closed_at"],
            "genome_id": r["genome_id"] or "",
            "signal_source": r["signal_source"] or "",
            "decision_id": r["decision_id"] or "",
            "exit_reason": (r["note"] or "").replace("exit_", "", 1) if (r["note"] or "").startswith("exit_") else "",
        })

    conn.close()

    return {
        "closed_count":        closed_count,
        "total_fills":         total_fills,
        "total_pnl":           round(total_pnl, 4),
        "wins":                wins,
        "losses":              losses,
        "win_rate":            win_rate,
        "pnl_by_symbol":       pnl_by_symbol,
        "best_trade":          best_trade,
        "worst_trade":         worst_trade,
        "recent_closed_trades": recent_closed,
    }


def _load_leaderboard() -> dict:
    """Read walk_forward_leaderboard.csv and return summary + top rows."""
    if not LEADERBOARD_PATH.exists():
        return {"available": False, "rows": [], "summary": {}}
    try:
        import csv
        rows = []
        with open(LEADERBOARD_PATH, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append({
                    "genome_id":      row.get("genome_id", ""),
                    "symbol":         row.get("symbol", ""),
                    "regime":         row.get("regime", "all"),
                    "strategy_type":  row.get("strategy_type", ""),
                    "avg_score":      round(float(row.get("avg_score", 0)), 3),
                    "avg_sharpe":     round(float(row.get("avg_sharpe", 0)), 3),
                    "oos_sharpe":     round(float(row.get("oos_sharpe", row.get("avg_sharpe", 0))), 3),
                    "in_sample_sharpe": round(float(row.get("in_sample_sharpe", row.get("avg_sharpe", 0))), 3),
                    "avg_return_pct": round(float(row.get("avg_return_pct", 0)), 3),
                    "ema_fast":       row.get("ema_fast", ""),
                    "ema_slow":       row.get("ema_slow", ""),
                })
        rows.sort(key=lambda r: r["avg_score"], reverse=True)
        types = [r["strategy_type"] for r in rows]
        summary = {
            "total":    len(rows),
            "ema_count":    types.count("ema_rsi_bb"),
            "volume_count": types.count("volume"),
            "mean_reversion_count": types.count("mean_reversion"),
            "top_sharpe": max((r["avg_sharpe"] for r in rows), default=0.0),
            "top_score":  rows[0]["avg_score"] if rows else 0.0,
        }
        return {"available": True, "rows": rows[:10], "summary": summary}
    except Exception as e:
        return {"available": False, "error": str(e), "rows": [], "summary": {}}


def _last_evolution_run() -> str | None:
    """Return ISO timestamp of the last EvolutionLab run from audit.db, or None."""
    if not AUDIT_DB_PATH.exists():
        return None
    try:
        conn = sqlite3.connect(str(AUDIT_DB_PATH))
        cur = conn.cursor()
        cur.execute(
            "SELECT ts FROM audit_events WHERE event_type='evolution_lab_generation' ORDER BY ts DESC LIMIT 1"
        )
        row = cur.fetchone()
        conn.close()
        return row[0] if row else None
    except Exception:
        return None


def _build_response() -> dict:
    state  = _load_state()
    trades = _load_trade_stats()

    starting_balance = _load_starting_balance()
    total_pnl = trades.get("total_pnl", 0.0)
    balance   = round(starting_balance + total_pnl, 2)

    # Heartbeat / online check
    last_hb_str = state.get("last_heartbeat")
    is_online   = False
    hb_age_days = None
    if last_hb_str:
        try:
            last_hb = datetime.fromisoformat(last_hb_str)
            if last_hb.tzinfo is None:
                last_hb = last_hb.replace(tzinfo=timezone.utc)
            now = datetime.now(tz=timezone.utc)
            age_secs = (now - last_hb).total_seconds()
            hb_age_days  = round(age_secs / 86400, 1)
            is_online = age_secs < 120   # consider online if heartbeat < 2 min ago
        except Exception:
            pass

    # Drawdown: worst daily loss / starting balance
    dd_pct = round(abs(min(0, total_pnl)) / starting_balance * 100, 2)

    open_positions = state.get("open_positions", [])

    return {
        "mode":              state.get("mode", "paper"),
        "is_online":         is_online,
        "last_heartbeat":    last_hb_str,
        "hb_age_days":       hb_age_days,
        "is_paused":         state.get("is_paused", False),
        "kill_switch":       state.get("kill_switch", False),
        "starting_balance":  starting_balance,
        "balance":           balance,
        "total_pnl":         total_pnl,
        "closed_trades":     trades.get("closed_count", 0),
        "total_fills":       trades.get("total_fills", 0),
        "wins":              trades.get("wins", 0),
        "losses":            trades.get("losses", 0),
        "win_rate":          trades.get("win_rate", 0.0),
        "drawdown_pct":      dd_pct,
        "drawdown_limit_pct": MAX_DAILY_LOSS_LIMIT_PCT * 100,
        "open_positions":    open_positions,
        "open_count":        len(open_positions),
        "config_path":       state.get("config_path", ""),
        "config_fingerprint": state.get("config_fingerprint", ""),
        "active_agent_map":  state.get("active_agent_map", {}),
        "latest_exit_event": state.get("latest_exit_event"),
        "recent_exit_events": state.get("recent_exit_events", []),
        "pnl_by_symbol":          trades.get("pnl_by_symbol", {}),
        "best_trade":             trades.get("best_trade"),
        "worst_trade":            trades.get("worst_trade"),
        "recent_closed_trades":   trades.get("recent_closed_trades", []),
        "watched_symbols":   state.get("watched_symbols", []),
        "scanner_candidates": state.get("scanner_candidates", []),
        "generated_at":      datetime.now(tz=timezone.utc).isoformat(),
        "leaderboard":       _load_leaderboard(),
        "last_evolution_run": _last_evolution_run(),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # suppress default access log noise
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-cache")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path not in ("/", "/stats", "/leaderboard"):
            self.send_response(404)
            self.end_headers()
            return
        try:
            if self.path == "/leaderboard":
                data = _load_leaderboard()
                data["last_evolution_run"] = _last_evolution_run()
                payload = json.dumps(data, indent=2).encode()
            else:
                payload = json.dumps(_build_response(), indent=2).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self._cors()
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode())


def run():
    server = HTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[stats_api] Listening on http://127.0.0.1:{PORT}/  (Ctrl-C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    run()
