from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd

from app.backtest_engine import BacktestEngine
from app.config import BotConfig
from app.indicators import enrich
from app.strategy import StrategyEngine
from app.resilient_exchange import ResilientBinanceExchange


@dataclass
class AgentGenome:
    ema_fast: int
    ema_slow: int
    rsi_length: int
    bb_length: int
    bb_stddev: float
    stop_loss_pct: float
    take_profit_pct: float
    trailing_stop_pct: float
    min_volume_usd: float
    long_rsi_cap: float
    short_rsi_floor: float
    # Volume strategy params (defaults preserve backward compatibility)
    obv_ma_length: int = 14
    rvol_threshold: float = 1.5
    vwap_band_mult: float = 1.0
    vol_exhaustion_mult: float = 3.0
    effort_result_ratio: float = 4.0
    strategy_type: str = "ema_rsi_bb"
    # ATR-based stop/TP — overrides fixed pct stops when ATR is available
    atr_length: int = 14
    atr_stop_mult: float = 1.5
    atr_tp_mult: float = 2.5
    # Mean reversion params — used when strategy_type == "mean_reversion"
    rsi_oversold: float = 35.0
    rsi_overbought: float = 65.0
    mr_tp_mult: float = 1.0   # fraction of bb_half_width for TP distance
    mr_sl_mult: float = 1.0   # fraction of bb_half_width for SL distance

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class AdaptiveStrategyEngine(StrategyEngine):
    def __init__(self, cfg: BotConfig, genome: AgentGenome, sentiment_provider=None) -> None:
        super().__init__(cfg, sentiment_provider)
        self.genome = genome

    def evaluate(self, df: pd.DataFrame) -> str:
        if len(df) < 3:
            return "hold"

        row = df.iloc[-1]
        prev = df.iloc[-2]

        trend_up = row["ema_fast"] > row["ema_slow"]
        trend_down = row["ema_fast"] < row["ema_slow"]
        bullish_cross = prev["ema_fast"] <= prev["ema_slow"] and trend_up
        bearish_cross = prev["ema_fast"] >= prev["ema_slow"] and trend_down
        bullish_follow = trend_up and row["close"] > row["ema_fast"] and prev["close"] <= prev["ema_fast"]
        bearish_follow = trend_down and row["close"] < row["ema_fast"] and prev["close"] >= prev["ema_fast"]

        volume_ok = row["notional_volume"] >= self.genome.min_volume_usd
        volatility_ok = pd.notna(row["bb_upper"]) and pd.notna(row["bb_lower"])

        # Full confluence: EMA alignment + RSI zone (not overbought/oversold) + BB midline + volume
        ema_long = trend_up
        ema_short = trend_down
        rsi_zone_long = 40.0 < row["rsi"] < self.genome.long_rsi_cap
        rsi_zone_short = self.genome.short_rsi_floor < row["rsi"] < 60.0
        above_bb_mid = row["close"] > row["bb_mid"]
        below_bb_mid = row["close"] < row["bb_mid"]

        if (bullish_cross or bullish_follow) and ema_long and rsi_zone_long and above_bb_mid and volume_ok and volatility_ok:
            return "buy"
        if (bearish_cross or bearish_follow) and ema_short and rsi_zone_short and below_bb_mid and volume_ok and volatility_ok:
            return "sell"
        return "hold"


class SelfLearningTradingEngine:
    def __init__(self, cfg: BotConfig, symbol: str | None = None, timeframe: str | None = None, candles: int = 2000) -> None:
        self.cfg = cfg
        self.symbol = symbol or cfg.symbol
        self.timeframe = timeframe or cfg.timeframe
        self.candles = candles
        self.exchange = ResilientBinanceExchange(live=False)
        self.market = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=candles)

    def random_genome(self) -> AgentGenome:
        ema_fast = random.choice([5, 7, 9, 12, 15, 18])
        ema_slow = random.choice([21, 26, 34, 50, 55, 72])
        while ema_fast >= ema_slow:
            ema_fast = random.choice([5, 7, 9, 12, 15, 18])
            ema_slow = random.choice([21, 26, 34, 50, 55, 72])

        return AgentGenome(
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            rsi_length=random.choice([7, 8, 10, 12, 14]),
            bb_length=random.choice([10, 14, 20]),
            bb_stddev=random.choice([1.2, 1.4, 1.6, 1.8, 2.0]),
            stop_loss_pct=random.choice([0.004, 0.006, 0.008, 0.01]),
            take_profit_pct=random.choice([0.008, 0.01, 0.012, 0.015, 0.02]),
            trailing_stop_pct=random.choice([0.003, 0.004, 0.006, 0.008]),
            min_volume_usd=random.choice([10_000, 20_000, 50_000, 100_000]),
            long_rsi_cap=random.choice([65.0, 70.0, 75.0, 80.0]),
            short_rsi_floor=random.choice([20.0, 25.0, 30.0, 35.0]),
            obv_ma_length=random.randint(5, 30),
            rvol_threshold=round(random.uniform(1.2, 3.0), 2),
            vwap_band_mult=round(random.uniform(0.5, 2.0), 2),
            vol_exhaustion_mult=round(random.uniform(2.0, 5.0), 2),
            effort_result_ratio=round(random.uniform(2.0, 6.0), 2),
            strategy_type=random.choice(["ema_rsi_bb", "volume"]),
            atr_length=random.choice([7, 10, 14, 21]),
            atr_stop_mult=round(random.uniform(0.8, 3.0), 2),
            atr_tp_mult=round(random.uniform(1.2, 5.0), 2),
            rsi_oversold=random.choice([28.0, 30.0, 32.0, 35.0]),
            rsi_overbought=random.choice([65.0, 68.0, 70.0, 72.0]),
            mr_tp_mult=round(random.uniform(0.7, 1.3), 2),
            mr_sl_mult=round(random.uniform(0.8, 1.5), 2),
        )

    def score(self, trades, final_balance: float, genome: AgentGenome) -> dict:
        if not trades:
            return {
                **genome.to_dict(),
                "trades": 0,
                "score": -9999.0,
                "sharpe": 0.0,
                "return_pct": 0.0,
            }

        df = pd.DataFrame([t.__dict__ for t in trades])
        s = pd.Series(df["pnl"].tolist(), dtype="float64")
        sharpe = 0.0 if len(s) < 2 or float(s.std(ddof=1)) == 0 else float((s.mean() / s.std(ddof=1)) * (len(s) ** 0.5))
        ret = ((final_balance - self.cfg.starting_balance) / self.cfg.starting_balance) * 100
        n_wins = int((s > 0).sum())
        win_rate = n_wins / len(s) if len(s) > 0 else 0.0
        wr_bonus = max(0.0, win_rate - 0.5) * 80.0
        score = (sharpe * 25) + (ret * 1.2) + wr_bonus

        return {
            **genome.to_dict(),
            "trades": int(len(df)),
            "score": round(score, 4),
            "sharpe": round(sharpe, 4),
            "return_pct": round(ret, 4),
        }

    def evaluate(self, genome: AgentGenome) -> dict:
        tmp = self.cfg
        tmp.ema_fast = genome.ema_fast
        tmp.ema_slow = genome.ema_slow
        tmp.rsi_length = genome.rsi_length
        tmp.bb_length = genome.bb_length
        tmp.bb_stddev = genome.bb_stddev
        tmp.stop_loss_pct = genome.stop_loss_pct
        tmp.take_profit_pct = genome.take_profit_pct
        tmp.trailing_stop_pct = genome.trailing_stop_pct
        tmp.min_volume_usd = genome.min_volume_usd

        df = enrich(self.market, tmp.ema_fast, tmp.ema_slow, tmp.rsi_length, tmp.bb_length, tmp.bb_stddev)
        strategy = AdaptiveStrategyEngine(tmp, genome)
        engine = BacktestEngine(df, strategy, tmp)
        trades, final_balance = engine.run()
        return self.score(trades, final_balance, genome)
