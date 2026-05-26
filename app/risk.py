from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.config import BotConfig


@dataclass
class Position:
    side: str
    entry_price: float
    amount: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    opened_at: datetime


class RiskManager:
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.loss_cooldown_until = None
        self.day_start_balance = cfg.starting_balance
        self.current_balance = cfg.starting_balance

    def size_position(self, price: float, balance: float | None = None) -> float:
        risk_pct = getattr(self.cfg, "risk_pct_per_trade", None)
        if risk_pct:
            bal = balance if balance is not None else self.current_balance
            risk_usdt = bal * risk_pct
            min_r = getattr(self.cfg, "min_risk_usdt", 5.0)
            max_r = getattr(self.cfg, "max_risk_usdt", 500.0)
            risk_usdt = max(min_r, min(max_r, risk_usdt))
        else:
            risk_usdt = self.cfg.quote_risk_per_trade
        return round(risk_usdt / price, 6)

    def can_trade(self) -> bool:
        if self.loss_cooldown_until and datetime.now(timezone.utc) < self.loss_cooldown_until:
            return False
        daily_drawdown = (self.day_start_balance - self.current_balance) / self.day_start_balance
        return daily_drawdown < self.cfg.max_daily_loss_pct

    def register_trade_result(self, pnl: float) -> None:
        self.current_balance += pnl
        if pnl < 0:
            self.loss_cooldown_until = datetime.now(timezone.utc) + timedelta(
                minutes=self.cfg.cooldown_minutes_after_loss
            )
