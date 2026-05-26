from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

from app.journal import log_trade

RUNTIME_PATH = Path("data/runtime_state.json")


@dataclass
class MultiSymbolPosition:
    symbol: str
    side: str
    entry_price: float
    amount: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    opened_at: str
    exchange_order_id: str = ""
    genome_id: Optional[str] = None
    signal_source: str = "unknown"
    decision_id: Optional[str] = None


class MultiSymbolLiveExecutionEngine:
    def __init__(self, exchange, cfg):
        self.exchange = exchange
        self.cfg = cfg
        self.positions: dict[str, MultiSymbolPosition] = {}
        self._restore_positions()

    def _restore_positions(self) -> None:
        """Reload open positions from runtime_state.json on startup to survive restarts."""
        try:
            if not RUNTIME_PATH.exists():
                return
            runtime = json.loads(RUNTIME_PATH.read_text())
            open_pos = runtime.get("open_positions", [])
            for p in open_pos:
                symbol = p.get("symbol")
                if not symbol or symbol in self.positions:
                    continue
                self.positions[symbol] = MultiSymbolPosition(
                    symbol=symbol,
                    side=p["side"],
                    entry_price=float(p["entry_price"]),
                    amount=float(p["amount"]),
                    stop_loss=float(p["stop_loss"]),
                    take_profit=float(p["take_profit"]),
                    trailing_stop=float(p["trailing_stop"]),
                    opened_at=p.get("opened_at", datetime.now(timezone.utc).isoformat()),
                    exchange_order_id=p.get("exchange_order_id", ""),
                    genome_id=p.get("genome_id"),
                    signal_source=p.get("signal_source", "unknown"),
                    decision_id=p.get("decision_id"),
                )
            if self.positions:
                import logging
                logging.getLogger(__name__).info(
                    f"[restart-recovery] restored {len(self.positions)} open positions: {list(self.positions.keys())}"
                )
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"[restart-recovery] failed to restore positions: {e}")

    def snapshot_runtime(self) -> None:
        runtime = {}
        if RUNTIME_PATH.exists():
            runtime = json.loads(RUNTIME_PATH.read_text())
        runtime["open_positions"] = [p.__dict__ for p in self.positions.values()]
        runtime["last_heartbeat"] = datetime.now(timezone.utc).isoformat()
        RUNTIME_PATH.parent.mkdir(parents=True, exist_ok=True)
        RUNTIME_PATH.write_text(json.dumps(runtime, indent=2))

    def open_market_position(
        self,
        symbol,
        side,
        price,
        amount,
        genome_id=None,
        atr_value=None,
        atr_stop_mult=None,
        atr_tp_mult=None,
        signal_source: str = "unknown",
        decision_id: str | None = None,
        regime: str | None = None,
    ):
        if symbol in self.positions:
            return None, None

        order = self.exchange.create_market_order(symbol, side, amount)

        if atr_value and atr_stop_mult and atr_tp_mult:
            stop_dist = atr_value * atr_stop_mult
            tp_dist = atr_value * atr_tp_mult
            if side == "buy":
                stop = price - stop_dist
                tp = price + tp_dist
                trail = price * (1 - self.cfg.trailing_stop_pct)
            else:
                stop = price + stop_dist
                tp = price - tp_dist
                trail = price * (1 + self.cfg.trailing_stop_pct)
        elif side == "buy":
            stop = price * (1 - self.cfg.stop_loss_pct)
            tp = price * (1 + self.cfg.take_profit_pct)
            trail = price * (1 - self.cfg.trailing_stop_pct)
        else:
            stop = price * (1 + self.cfg.stop_loss_pct)
            tp = price * (1 - self.cfg.take_profit_pct)
            trail = price * (1 + self.cfg.trailing_stop_pct)

        pos = MultiSymbolPosition(
            symbol=symbol,
            side=side,
            entry_price=price,
            amount=amount,
            stop_loss=stop,
            take_profit=tp,
            trailing_stop=trail,
            opened_at=datetime.now(timezone.utc).isoformat(),
            exchange_order_id=str(order.get("id", "")),
            genome_id=genome_id,
            signal_source=signal_source,
            decision_id=decision_id,
        )
        self.positions[symbol] = pos

        log_trade(
            ts=datetime.now(timezone.utc).isoformat(),
            symbol=symbol,
            side=side,
            price=price,
            amount=amount,
            mode=self.cfg.mode,
            status=order.get("status", "filled"),
            note="entry_multi_symbol",
            pnl=0.0,
            exchange_order_id=str(order.get("id", "")),
            genome_id=genome_id,
            signal_source=signal_source,
            decision_id=decision_id,
            regime=regime,
        )
        self.snapshot_runtime()
        return pos, order

    def update_trailing_stop(self, pos, price):
        if pos.side == "buy":
            new_stop = price * (1 - self.cfg.trailing_stop_pct)
            if new_stop > pos.trailing_stop:
                pos.trailing_stop = new_stop
        else:
            new_stop = price * (1 + self.cfg.trailing_stop_pct)
            if new_stop < pos.trailing_stop:
                pos.trailing_stop = new_stop

    def _max_position_age_minutes(self) -> int:
        return int(getattr(self.cfg, "max_position_age_minutes", 0) or 0)

    def _position_age_exceeded(self, pos) -> bool:
        limit_minutes = self._max_position_age_minutes()
        if limit_minutes <= 0:
            return False
        try:
            opened_at = datetime.fromisoformat(pos.opened_at)
        except (TypeError, ValueError):
            return False
        if opened_at.tzinfo is None:
            opened_at = opened_at.replace(tzinfo=timezone.utc)
        age_seconds = (datetime.now(timezone.utc) - opened_at.astimezone(timezone.utc)).total_seconds()
        return age_seconds >= (limit_minutes * 60)

    def should_exit(self, pos, price):
        self.update_trailing_stop(pos, price)

        if self._position_age_exceeded(pos):
            return True, "max_age", price

        if pos.side == "buy":
            if price <= pos.stop_loss:
                return True, "stop_loss", pos.stop_loss
            if price >= pos.take_profit:
                return True, "take_profit", pos.take_profit
            if price <= pos.trailing_stop:
                return True, "trailing_stop", pos.trailing_stop
        else:
            if price >= pos.stop_loss:
                return True, "stop_loss", pos.stop_loss
            if price <= pos.take_profit:
                return True, "take_profit", pos.take_profit
            if price >= pos.trailing_stop:
                return True, "trailing_stop", pos.trailing_stop

        return False, None, price

    def close_position(self, symbol, exit_price, reason):
        pos = self.positions[symbol]
        close_side = "sell" if pos.side == "buy" else "buy"
        order = self.exchange.create_market_order(pos.symbol, close_side, pos.amount)
        pnl = (exit_price - pos.entry_price) * pos.amount if pos.side == "buy" else (pos.entry_price - exit_price) * pos.amount

        log_trade(
            ts=datetime.now(timezone.utc).isoformat(),
            symbol=pos.symbol,
            side=close_side,
            price=exit_price,
            amount=pos.amount,
            mode=self.cfg.mode,
            status=order.get("status", "filled"),
            note=f"exit_{reason}",
            pnl=pnl,
            exchange_order_id=str(order.get("id", "")),
            genome_id=pos.genome_id,
            signal_source=pos.signal_source,
            decision_id=pos.decision_id,
        )

        del self.positions[symbol]
        self.snapshot_runtime()
        return order, pnl
