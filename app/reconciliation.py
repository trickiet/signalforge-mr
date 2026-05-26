from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.audit import log_event

RUNTIME_PATH = Path("data/runtime_state.json")


class ExchangeReconciler:
    def __init__(self, exchange, cfg) -> None:
        self.exchange = exchange
        self.cfg = cfg

    def _load_runtime(self) -> dict:
        if not RUNTIME_PATH.exists():
            return {}
        return json.loads(RUNTIME_PATH.read_text())

    def _save_runtime(self, runtime: dict) -> None:
        RUNTIME_PATH.parent.mkdir(parents=True, exist_ok=True)
        RUNTIME_PATH.write_text(json.dumps(runtime, indent=2))

    def rebuild_runtime_from_exchange(self, symbols: list[str]) -> dict:
        runtime = self._load_runtime()
        runtime.setdefault("open_positions", [])
        runtime["reconciled_at"] = datetime.now(timezone.utc).isoformat()

        if self.cfg.mode != "live":
            self._save_runtime(runtime)
            log_event("reconcile_runtime", payload={"mode": self.cfg.mode, "positions": runtime.get("open_positions", [])})
            return runtime

        bal = self.exchange.fetch_balance()
        open_positions = []

        for symbol in symbols:
            base = symbol.split("/")[0]
            qty = float(bal.get("total", {}).get(base, 0) or 0)
            if qty <= 0:
                continue
            try:
                ticker = self.exchange.fetch_ticker(symbol)
                last = float(ticker["last"])
            except Exception:
                last = 0.0
            open_positions.append(
                {
                    "symbol": symbol,
                    "side": "buy",
                    "entry_price": last,
                    "amount": qty,
                    "stop_loss": last * (1 - self.cfg.stop_loss_pct) if last else 0.0,
                    "take_profit": last * (1 + self.cfg.take_profit_pct) if last else 0.0,
                    "trailing_stop": last * (1 - self.cfg.trailing_stop_pct) if last else 0.0,
                    "opened_at": runtime["reconciled_at"],
                    "exchange_order_id": "reconciled-balance",
                }
            )

        runtime["open_positions"] = open_positions
        self._save_runtime(runtime)
        log_event("reconcile_runtime", payload={"mode": self.cfg.mode, "positions": open_positions})
        return runtime

    def cancel_stale_open_orders(self, symbols: list[str], max_age_minutes: int = 30) -> list[dict]:
        cancelled = []
        if self.cfg.mode != "live":
            return cancelled
        for symbol in symbols:
            try:
                orders = self.exchange.fetch_open_orders(symbol)
            except Exception:
                continue
            for order in orders:
                try:
                    cancelled.append(self.exchange.cancel_order(order["id"], symbol))
                except Exception:
                    pass
        log_event("cancel_stale_orders", payload={"count": len(cancelled)})
        return cancelled
