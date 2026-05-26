from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import os
from pathlib import Path

CONFIG_PATH = Path(os.getenv("SIGNALFORGE_CONFIG", "config.json")).expanduser()


@dataclass
class BotConfig:
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "5m"
    mode: str = "paper"

    quote_risk_per_trade: float = 100.0
    risk_pct_per_trade: float = 0.0   # 0 = disabled, use quote_risk_per_trade
    min_risk_usdt: float = 5.0
    max_risk_usdt: float = 500.0
    max_open_positions: int = 3

    ema_fast: int = 9
    ema_slow: int = 21
    rsi_length: int = 10
    bb_length: int = 14
    bb_stddev: float = 1.6
    min_volume_usd: float = 50000.0

    stop_loss_pct: float = 0.008
    take_profit_pct: float = 0.012
    trailing_stop_pct: float = 0.006

    max_daily_loss_pct: float = 0.03
    cooldown_minutes_after_loss: int = 10
    poll_seconds: int = 5

    enable_telegram: bool = True
    enable_x_signal_filter: bool = False
    x_signal_bias_threshold: float = 0.2
    kill_switch: bool = False
    starting_balance: float = 10000.0

    max_total_risk_pct: float = 0.30
    max_symbol_allocation_pct: float = 0.15
    max_correlated_positions: int = 2
    heartbeat_timeout_seconds: int = 90
    websocket_enabled: bool = True
    min_alpha_score_to_trade: float = 3.0
    session_filter_start_hour: int = 2
    session_filter_end_hour: int = 4
    max_position_age_minutes: int = 720
    instance_name: str = "SF"
    force_strategy_type: str | None = None

    @staticmethod
    def load(path: Path = CONFIG_PATH) -> "BotConfig":
        raw = json.loads(path.read_text())
        allowed = {f.name for f in fields(BotConfig)}
        filtered = {k: v for k, v in raw.items() if k in allowed}
        return BotConfig(**filtered)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(BotConfig)}

    @staticmethod
    def source_path(path: Path = CONFIG_PATH) -> str:
        return str(path.expanduser().resolve())

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.md5(payload.encode()).hexdigest()[:12]
