from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlencode

import websocket

from app.audit import log_event

CONFIG_PATH = Path("config.json")
CACHE_DIR = Path("data/ws_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def sanitize_symbol(symbol: str) -> str:
    return symbol.replace("/", "").lower()


def cache_path(symbol: str, timeframe: str) -> Path:
    return CACHE_DIR / f"{sanitize_symbol(symbol)}_{timeframe}.json"


def append_candle(symbol: str, timeframe: str, candle: dict) -> None:
    p = cache_path(symbol, timeframe)
    rows = []
    if p.exists():
        rows = json.loads(p.read_text())
    rows.append(candle)
    dedup = {(r["timestamp"], r["close"]): r for r in rows}
    rows = list(dedup.values())[-1000:]
    p.write_text(json.dumps(rows, indent=2))


def main() -> None:
    cfg = load_config()
    symbols = cfg.get("symbols", [cfg.get("symbol", "BTC/USDT")])
    timeframe = cfg.get("timeframe", "5m")

    streams = [f"{sanitize_symbol(s)}@kline_{timeframe}" for s in symbols]
    url = "wss://stream.binance.com:9443/stream?" + urlencode({"streams": "/".join(streams)})
    log_event("ws_start", payload={"url": url})

    def on_message(ws, message):
        data = json.loads(message)
        payload = data.get("data", {})
        k = payload.get("k", {})
        if not k.get("x", False):
            return
        symbol = payload.get("s", "")
        mapped = symbol.replace("USDT", "/USDT") if symbol.endswith("USDT") else symbol
        candle = {
            "timestamp": int(k["t"]),
            "open": float(k["o"]),
            "high": float(k["h"]),
            "low": float(k["l"]),
            "close": float(k["c"]),
            "volume": float(k["v"]),
        }
        append_candle(mapped, timeframe, candle)

    def on_error(ws, error):
        log_event("ws_error", status="error", payload={"error": str(error)})

    def on_close(ws, code, msg):
        log_event("ws_close", payload={"code": code, "msg": msg})

    while True:
        ws = websocket.WebSocketApp(url, on_message=on_message, on_error=on_error, on_close=on_close)
        try:
            ws.run_forever(ping_interval=20, ping_timeout=10)
        except Exception as exc:
            log_event("ws_run_forever_error", status="error", payload={"error": str(exc)})
        time.sleep(3)


if __name__ == "__main__":
    main()
