from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app.audit import log_event
from app.config_versions import snapshot_config
from app.live_promotion_lock import live_mode_allowed

CONFIG_PATH = Path("config.json")
RUNTIME_PATH = Path("data/runtime_state.json")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def save_config(cfg: dict, reason: str = "save") -> None:
    snapshot_config(reason=f"before_{reason}")
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    log_event("config_change", payload={"reason": reason, "config": cfg})


def load_runtime() -> dict:
    if not RUNTIME_PATH.exists():
        return {}
    return json.loads(RUNTIME_PATH.read_text())


def save_runtime(runtime: dict) -> None:
    RUNTIME_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_PATH.write_text(json.dumps(runtime, indent=2))


st.set_page_config(page_title="SignalForge Control Center", layout="wide")
st.title("SignalForge Control Center")

cfg = load_config()
runtime = load_runtime()

left, right = st.columns([1.1, 1])

with left:
    st.subheader("Trading Settings")
    with st.form("settings_form"):
        cfg["symbol"] = st.text_input("Primary symbol", value=cfg.get("symbol", "BTC/USDT"))
        symbols_csv = st.text_input("Multi-symbol list", value=",".join(cfg.get("symbols", [cfg.get("symbol", "BTC/USDT")])))
        cfg["symbols"] = [x.strip() for x in symbols_csv.split(",") if x.strip()]
        cfg["timeframe"] = st.selectbox("Timeframe", options=["1m", "3m", "5m", "15m", "30m", "1h", "4h"], index=["1m", "3m", "5m", "15m", "30m", "1h", "4h"].index(cfg.get("timeframe", "5m")))
        cfg["mode"] = st.selectbox("Mode", options=["paper", "live"], index=["paper", "live"].index(cfg.get("mode", "paper")))
        cfg["quote_risk_per_trade"] = float(st.number_input("Quote risk per trade", value=float(cfg.get("quote_risk_per_trade", 100)), step=10.0))
        cfg["max_open_positions"] = int(st.number_input("Max open positions", value=int(cfg.get("max_open_positions", 3)), step=1))
        cfg["ema_fast"] = int(st.number_input("EMA fast", value=int(cfg.get("ema_fast", 9)), step=1))
        cfg["ema_slow"] = int(st.number_input("EMA slow", value=int(cfg.get("ema_slow", 21)), step=1))
        cfg["rsi_length"] = int(st.number_input("RSI length", value=int(cfg.get("rsi_length", 10)), step=1))
        cfg["bb_length"] = int(st.number_input("BB length", value=int(cfg.get("bb_length", 14)), step=1))
        cfg["bb_stddev"] = float(st.number_input("BB stddev", value=float(cfg.get("bb_stddev", 1.6)), step=0.1, format="%.2f"))
        cfg["min_volume_usd"] = float(st.number_input("Min volume USD", value=float(cfg.get("min_volume_usd", 50000)), step=10000.0))
        cfg["stop_loss_pct"] = float(st.number_input("Stop loss pct", value=float(cfg.get("stop_loss_pct", 0.008)), step=0.001, format="%.4f"))
        cfg["take_profit_pct"] = float(st.number_input("Take profit pct", value=float(cfg.get("take_profit_pct", 0.012)), step=0.001, format="%.4f"))
        cfg["trailing_stop_pct"] = float(st.number_input("Trailing stop pct", value=float(cfg.get("trailing_stop_pct", 0.006)), step=0.001, format="%.4f"))
        cfg["max_daily_loss_pct"] = float(st.number_input("Max daily loss pct", value=float(cfg.get("max_daily_loss_pct", 0.03)), step=0.005, format="%.4f"))
        cfg["cooldown_minutes_after_loss"] = int(st.number_input("Cooldown minutes after loss", value=int(cfg.get("cooldown_minutes_after_loss", 10)), step=1))
        cfg["poll_seconds"] = int(st.number_input("Poll seconds", value=int(cfg.get("poll_seconds", 5)), step=1))
        cfg["max_total_risk_pct"] = float(st.number_input("Max total account risk", value=float(cfg.get("max_total_risk_pct", 0.30)), step=0.01, format="%.2f"))
        cfg["max_symbol_allocation_pct"] = float(st.number_input("Max symbol allocation", value=float(cfg.get("max_symbol_allocation_pct", 0.15)), step=0.01, format="%.2f"))
        cfg["max_correlated_positions"] = int(st.number_input("Max correlated positions", value=int(cfg.get("max_correlated_positions", 2)), step=1))
        cfg["heartbeat_timeout_seconds"] = int(st.number_input("Heartbeat timeout seconds", value=int(cfg.get("heartbeat_timeout_seconds", 90)), step=5))
        cfg["enable_telegram"] = st.checkbox("Enable Telegram alerts", value=bool(cfg.get("enable_telegram", True)))
        cfg["enable_x_signal_filter"] = st.checkbox("Enable X signal filter", value=bool(cfg.get("enable_x_signal_filter", False)))
        cfg["kill_switch"] = st.checkbox("Kill switch", value=bool(cfg.get("kill_switch", False)))
        cfg["starting_balance"] = float(st.number_input("Starting balance", value=float(cfg.get("starting_balance", 10000)), step=100.0))
        cfg["websocket_enabled"] = st.checkbox("Websocket enabled", value=bool(cfg.get("websocket_enabled", True)))

        if st.form_submit_button("Save settings"):
            save_config(cfg, reason="ui_save")
            st.success("config.json updated")

with right:
    st.subheader("Runtime")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Paused", str(runtime.get("is_paused", False)))
    c2.metric("Kill switch", str(runtime.get("kill_switch", False)))
    c3.metric("Open positions", len(runtime.get("open_positions", [])))
    c4.metric("Heartbeat", str(runtime.get("last_heartbeat", "n/a"))[-8:])
    st.json(runtime)

    st.subheader("Quick actions")
    a1, a2, a3, a4 = st.columns(4)
    if a1.button("Pause bot"):
        runtime["is_paused"] = True
        save_runtime(runtime)
        log_event("bot_pause", payload=runtime)
        st.success("Bot paused")
    if a2.button("Resume bot"):
        runtime["is_paused"] = False
        save_runtime(runtime)
        log_event("bot_resume", payload=runtime)
        st.success("Bot resumed")
    if a3.button("Toggle kill switch"):
        runtime["kill_switch"] = not bool(runtime.get("kill_switch", False))
        save_runtime(runtime)
        log_event("kill_switch_toggle", payload={"kill_switch": runtime["kill_switch"]})
        st.success(f"Kill switch set to {runtime['kill_switch']}")
    if a4.button("Switch paper/live"):
        target = "live" if cfg.get("mode", "paper") == "paper" else "paper"
        if target == "live":
            ok, report = live_mode_allowed()
            if not ok:
                st.error(f"Live blocked by promotion lock: {report.get('reasons', [])}")
                log_event("promotion_lock_block_ui", status="blocked", payload=report)
            else:
                cfg["mode"] = "live"
                save_config(cfg, reason="switch_live")
                st.success("Mode switched to live")
        else:
            cfg["mode"] = "paper"
            save_config(cfg, reason="switch_paper")
            st.success("Mode switched to paper")
