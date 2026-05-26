from __future__ import annotations

import os
import time
import uuid
from typing import Any

import ccxt
import pandas as pd
from dotenv import load_dotenv

from app.audit import log_event
from app.retry_utils import retry_call

load_dotenv()


class ResilientBinanceExchange:
    def __init__(self, live: bool = False) -> None:
        common = {
            "enableRateLimit": True,
            "timeout": 20000,
            "options": {"defaultType": "spot"},
        }
        self.public_client = ccxt.binance(common.copy())
        self.private_client = ccxt.binance(
            {
                **common,
                "apiKey": os.getenv("BINANCE_API_KEY", ""),
                "secret": os.getenv("BINANCE_API_SECRET", ""),
            }
        )
        self.live = live

    # Binance hard cap per request
    _OHLCV_PAGE = 1000
    # 15m bar duration in ms (used as fallback; ccxt timeframes below cover all used values)
    _TF_MS: dict[str, int] = {
        "1m": 60_000,
        "5m": 300_000,
        "15m": 900_000,
        "30m": 1_800_000,
        "1h": 3_600_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
        if limit <= self._OHLCV_PAGE:
            def _call():
                rows = self.public_client.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
                df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                return df
            return retry_call(_call, tries=4)

        # Paginate forward from (now - limit * bar_ms) to fill the full window
        bar_ms = self._TF_MS.get(timeframe, 900_000)
        since_ms = int(time.time() * 1000) - limit * bar_ms

        all_rows: list = []
        while len(all_rows) < limit:
            s = since_ms

            def _call(s=s):
                return self.public_client.fetch_ohlcv(
                    symbol, timeframe=timeframe, since=s, limit=self._OHLCV_PAGE
                )

            chunk = retry_call(_call, tries=4)
            if not chunk:
                break
            all_rows.extend(chunk)
            since_ms = chunk[-1][0] + bar_ms  # advance past last returned bar
            if len(chunk) < self._OHLCV_PAGE:
                break  # exchange has no more data

        df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = (
            df.drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        return df.tail(limit).reset_index(drop=True)

    def fetch_balance(self) -> dict:
        return retry_call(lambda: self.private_client.fetch_balance(), tries=4)

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict]:
        return retry_call(lambda: self.private_client.fetch_open_orders(symbol), tries=4)

    def fetch_ticker(self, symbol: str) -> dict:
        return retry_call(lambda: self.public_client.fetch_ticker(symbol), tries=4)

    def create_market_order(self, symbol: str, side: str, amount: float) -> dict[str, Any]:
        if not self.live:
            order = {
                "id": f"paper-{uuid.uuid4().hex[:12]}",
                "symbol": symbol,
                "side": side,
                "amount": amount,
                "status": "filled",
            }
            log_event("order_request", payload=order)
            log_event("order_response", payload=order)
            return order

        client_order_id = f"sgf-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        req = {"symbol": symbol, "type": "market", "side": side, "amount": amount, "newClientOrderId": client_order_id}
        log_event("order_request", payload=req)

        def _call():
            return self.private_client.create_order(symbol, "market", side, amount, params={"newClientOrderId": client_order_id})

        order = retry_call(_call, tries=4)
        log_event("order_response", payload=order)
        return order

    def cancel_order(self, order_id: str, symbol: str) -> dict:
        req = {"order_id": order_id, "symbol": symbol}
        log_event("cancel_request", payload=req)
        order = retry_call(lambda: self.private_client.cancel_order(order_id, symbol), tries=4)
        log_event("cancel_response", payload=order)
        return order

    def estimate_equity_usdt(self, watched_symbols: list[str]) -> float:
        try:
            bal = self.fetch_balance()
        except Exception:
            return 0.0

        total = 0.0
        usdt = bal.get("total", {}).get("USDT", 0) or bal.get("free", {}).get("USDT", 0) or 0
        total += float(usdt)

        for symbol in watched_symbols:
            base = symbol.split("/")[0]
            qty = float(bal.get("total", {}).get(base, 0) or 0)
            if qty <= 0:
                continue
            try:
                ticker = self.fetch_ticker(symbol)
                total += qty * float(ticker["last"])
            except Exception:
                pass
        return total
