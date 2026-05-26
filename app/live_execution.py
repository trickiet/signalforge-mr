from dataclasses import dataclass
from datetime import datetime, timezone
from app.journal import log_trade


@dataclass
class ManagedPosition:
    symbol: str
    side: str
    entry_price: float
    amount: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    opened_at: str
    exchange_order_id: str = ""


class LiveExecutionEngine:
    def __init__(self, exchange, cfg):
        self.exchange = exchange
        self.cfg = cfg
        self.positions = []

    def open_market_position(self, symbol, side, price, amount):
        order = self.exchange.create_market_order(symbol, side, amount)

        if side == "buy":
            stop = price * (1 - self.cfg.stop_loss_pct)
            tp = price * (1 + self.cfg.take_profit_pct)
            trail = price * (1 - self.cfg.trailing_stop_pct)
        else:
            stop = price * (1 + self.cfg.stop_loss_pct)
            tp = price * (1 - self.cfg.take_profit_pct)
            trail = price * (1 + self.cfg.trailing_stop_pct)

        pos = ManagedPosition(
            symbol=symbol,
            side=side,
            entry_price=price,
            amount=amount,
            stop_loss=stop,
            take_profit=tp,
            trailing_stop=trail,
            opened_at=datetime.now(timezone.utc).isoformat(),
            exchange_order_id=str(order.get("id", "")),
        )
        self.positions.append(pos)

        log_trade(
            ts=datetime.now(timezone.utc).isoformat(),
            symbol=symbol,
            side=side,
            price=price,
            amount=amount,
            mode=self.cfg.mode,
            status=order.get("status", "filled"),
            note="entry",
            pnl=0.0,
            exchange_order_id=str(order.get("id", "")),
        )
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

    def should_exit(self, pos, price):
        self.update_trailing_stop(pos, price)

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

    def close_position(self, pos, exit_price, reason):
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
        )
        self.positions = [p for p in self.positions if p is not pos]
        return order, pnl
