from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.config import BotConfig
from app.resilient_exchange import ResilientBinanceExchange
from app.indicators import enrich

RUNTIME_PATH = Path("data/runtime_state.json")
DB_PATH = Path("data/trades.db")


def load_runtime() -> dict:
    if not RUNTIME_PATH.exists():
        return {}
    return json.loads(RUNTIME_PATH.read_text())


def load_trades(limit: int = 50) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM trades ORDER BY id DESC LIMIT {int(limit)}", conn)
    conn.close()
    return df


st.set_page_config(page_title="SignalForge Live Dashboard", layout="wide")
st.title("SignalForge Live Dashboard")

cfg = BotConfig.load()
runtime = load_runtime()
exchange = ResilientBinanceExchange(live=False)

symbol = cfg.symbol
try:
    candles = exchange.fetch_ohlcv(symbol, cfg.timeframe, limit=200)
    candles = enrich(candles, cfg.ema_fast, cfg.ema_slow, cfg.rsi_length, cfg.bb_length, cfg.bb_stddev)
except Exception as exc:
    st.error(f"Market data error: {exc}")
    candles = pd.DataFrame()

trades = load_trades(limit=100)

row1 = st.columns(6)
row1[0].metric("Primary Symbol", symbol)
row1[1].metric("Timeframe", cfg.timeframe)
row1[2].metric("Open positions", len(runtime.get("open_positions", [])))
row1[3].metric("Heartbeat", str(runtime.get("last_heartbeat", "n/a"))[-8:])
row1[4].metric("Candidates", len(runtime.get("alpha_candidates", [])))
row1[5].metric("Scanner", len(runtime.get("scanner_candidates", [])))

row_cfg = st.columns(3)
row_cfg[0].metric("Config Fingerprint", runtime.get("config_fingerprint", "n/a"))
row_cfg[1].metric("Config Mode", runtime.get("config_mode", "n/a"))
row_cfg[2].metric("Latest Exit", (runtime.get("latest_exit_event") or {}).get("reason", "n/a"))

if not candles.empty:
    latest = candles.iloc[-1]
    row2 = st.columns(6)
    row2[0].metric("Close", round(float(latest["close"]), 6))
    row2[1].metric("EMA Fast", round(float(latest["ema_fast"]), 6))
    row2[2].metric("EMA Slow", round(float(latest["ema_slow"]), 6))
    row2[3].metric("RSI", round(float(latest["rsi"]), 2) if pd.notna(latest["rsi"]) else "n/a")
    row2[4].metric("BB Upper", round(float(latest["bb_upper"]), 6) if pd.notna(latest["bb_upper"]) else "n/a")
    row2[5].metric("BB Lower", round(float(latest["bb_lower"]), 6) if pd.notna(latest["bb_lower"]) else "n/a")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=candles["timestamp"], open=candles["open"], high=candles["high"], low=candles["low"], close=candles["close"], name="Price"))
    fig.add_trace(go.Scatter(x=candles["timestamp"], y=candles["ema_fast"], mode="lines", name="EMA Fast"))
    fig.add_trace(go.Scatter(x=candles["timestamp"], y=candles["ema_slow"], mode="lines", name="EMA Slow"))
    fig.add_trace(go.Scatter(x=candles["timestamp"], y=candles["bb_upper"], mode="lines", name="BB Upper"))
    fig.add_trace(go.Scatter(x=candles["timestamp"], y=candles["bb_lower"], mode="lines", name="BB Lower"))
    fig.update_layout(height=600, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Growth Path: $500 → $15k/month")
_starting_cap = 500.0
_all_trades = load_trades(limit=10000)
_closed = _all_trades[_all_trades["pnl"] != 0] if not _all_trades.empty and "pnl" in _all_trades.columns else pd.DataFrame()
_total_pnl = float(_closed["pnl"].sum()) if not _closed.empty else 0.0
_balance = _starting_cap + _total_pnl
_win_count = int((_closed["pnl"] > 0).sum()) if not _closed.empty else 0
_trade_count = len(_closed)
_win_rate = _win_count / _trade_count if _trade_count else 0.0
_avg_pnl = float(_closed["pnl"].mean()) if not _closed.empty else 0.0
_est_monthly = _avg_pnl * 144  # 6 symbols × 4 signals/day × 6 days/week

_g1, _g2, _g3, _g4 = st.columns(4)
_g1.metric("Account Balance", f"${_balance:,.2f}", f"{((_balance / _starting_cap) - 1) * 100:.1f}% vs $500 start")
_g2.metric("Win Rate", f"{_win_rate * 100:.1f}%", "Target: 70%")
_g3.metric("Expectancy / Trade", f"${_avg_pnl:.4f}" if _trade_count else "$0.00")
_g4.metric("Est. Monthly Income", f"${_est_monthly:,.0f}" if _trade_count else "$0", "144 trades/mo basis")

left, right = st.columns([1, 1])
with left:
    st.subheader("Open positions")
    st.json(runtime.get("open_positions", []))
    st.subheader("Active decisions")
    st.json(runtime.get("active_agent_map", {}))
    st.subheader("Alpha candidates")
    st.json(runtime.get("alpha_candidates", []))

with right:
    st.subheader("Latest trades")
    if not trades.empty:
        st.dataframe(trades, use_container_width=True)
        st.metric("Total logged PnL", round(float(trades["pnl"].sum()), 4) if "pnl" in trades.columns else 0.0)
    else:
        st.info("No trades logged yet")
    st.subheader("Recent exit events")
    st.json(runtime.get("recent_exit_events", []))
    st.subheader("Scanner candidates")
    st.json(runtime.get("scanner_candidates", []))

LEADERBOARD_PATH = Path("data/walk_forward_leaderboard.csv")

st.subheader("Evolution Lab — Top Genomes")
if LEADERBOARD_PATH.exists():
    lb = pd.read_csv(LEADERBOARD_PATH)
    if not lb.empty:
        display_cols = ["genome_id", "symbol", "strategy_type", "regime",
                        "avg_score", "oos_sharpe", "in_sample_sharpe", "avg_return_pct"]
        cols = [c for c in display_cols if c in lb.columns]
        top = lb.sort_values("avg_score", ascending=False).head(10)[cols]
        st.dataframe(top, use_container_width=True)
        best = lb.loc[lb["avg_score"].idxmax()]
        c1, c2, c3 = st.columns(3)
        c1.metric("Best Genome", str(best.get("genome_id", "n/a"))[:24])
        c2.metric("Best OOS Sharpe", round(float(best.get("oos_sharpe", best.get("avg_sharpe", 0))), 3))
        c3.metric("Best Return %", round(float(best.get("avg_return_pct", 0)), 2))
    else:
        st.info("Leaderboard is empty — waiting for nightly GA run")
else:
    st.info("Leaderboard not found — run `python -m app.evolution_lab` to generate")
