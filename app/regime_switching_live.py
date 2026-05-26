from __future__ import annotations

import copy
import dataclasses
import json
import time
from pathlib import Path

import pandas as pd

from app.config import BotConfig
from app.feature_memory import meta_label_ok
from app.genome_id import stable_genome_id
from app.indicators import enrich
from app.regime_utils import add_regime_columns
from app.self_learning_engine import AgentGenome, AdaptiveStrategyEngine
from app.volume_strategy import VolumeStrategy

LEADERBOARD_PATH = Path("data/walk_forward_leaderboard.csv")
ACTIVE_AGENT_PATH = Path("data/active_live_agent.json")

# HTF cache: {symbol: (ema_fast, ema_slow, fetched_at)}
_HTF_CACHE: dict[str, tuple[float, float, float]] = {}
_HTF_CACHE_TTL = 900  # 15 minutes


class RegimeSwitchingLiveEngine:
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self._exchange = None  # lazy-init to avoid circular import at module load

    def _get_exchange(self):
        if self._exchange is None:
            from app.resilient_exchange import ResilientBinanceExchange
            self._exchange = ResilientBinanceExchange(live=False)
        return self._exchange

    def htf_trend_ok(self, symbol: str, side: str) -> bool:
        """Return True only when 1h EMA fast/slow align with the trade direction.
        Cached per symbol for 15 minutes to avoid excess API calls."""
        now = time.time()
        cached = _HTF_CACHE.get(symbol)
        if cached and now - cached[2] < _HTF_CACHE_TTL:
            ema_f, ema_s, _ = cached
        else:
            try:
                df_1h = self._get_exchange().fetch_ohlcv(symbol, "1h", limit=60)
                ema_f = float(df_1h["close"].ewm(span=9, adjust=False).mean().iloc[-1])
                ema_s = float(df_1h["close"].ewm(span=21, adjust=False).mean().iloc[-1])
                _HTF_CACHE[symbol] = (ema_f, ema_s, now)
            except Exception:
                return True  # on fetch error, don't block the trade
        return ema_f > ema_s if side == "buy" else ema_f < ema_s

    def detect_regime(self, df: pd.DataFrame) -> str:
        enriched = add_regime_columns(df)
        if enriched.empty:
            return "unknown"
        return str(enriched.iloc[-1].get("regime", "unknown"))

    def select_agent_for_regime(self, regime: str, symbol: str) -> dict | None:
        if not LEADERBOARD_PATH.exists():
            return None

        board = pd.read_csv(LEADERBOARD_PATH)
        if board.empty:
            return None

        subset = board[(board["symbol"] == symbol) & (board["regime"] == regime)]
        if subset.empty:
            subset = board[(board["symbol"] == symbol) & (board["regime"] == "all")]
        if subset.empty:
            subset = board[board["symbol"] == symbol]
        if subset.empty:
            return None

        subset = subset[subset["avg_score"].fillna(0) > 0]
        if "oos_sharpe" in subset.columns:
            subset = subset[subset["oos_sharpe"].fillna(0) >= 0.1]
        if subset.empty:
            return None

        force_strategy = getattr(self.cfg, "force_strategy_type", None)
        if force_strategy and "strategy_type" in subset.columns:
            filtered = subset[subset["strategy_type"] == force_strategy]
            if not filtered.empty:
                subset = filtered

        best = subset.sort_values(
            by=["avg_score", "oos_sharpe" if "oos_sharpe" in subset.columns else "avg_sharpe", "avg_return_pct"],
            ascending=False,
        ).iloc[0].to_dict()

        # Compute and cache genome_id for OutcomeTracker
        genome = self.build_genome_from_row(best)
        if genome is not None:
            best["genome_id"] = stable_genome_id(genome)

        ACTIVE_AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ACTIVE_AGENT_PATH.write_text(json.dumps(best, indent=2, default=str))
        return best

    def active_genome_id(self) -> str | None:
        """Return the genome_id of the currently active agent."""
        if not ACTIVE_AGENT_PATH.exists():
            return None
        try:
            row = json.loads(ACTIVE_AGENT_PATH.read_text())
            return row.get("genome_id")
        except (json.JSONDecodeError, OSError):
            return None

    def build_genome_from_row(self, row: dict) -> AgentGenome | None:
        required = [
            "ema_fast",
            "ema_slow",
            "rsi_length",
            "bb_length",
            "bb_stddev",
            "stop_loss_pct",
            "take_profit_pct",
            "trailing_stop_pct",
            "min_volume_usd",
            "long_rsi_cap",
            "short_rsi_floor",
        ]
        if not all(k in row for k in required):
            return None

        return AgentGenome(
            ema_fast=int(row["ema_fast"]),
            ema_slow=int(row["ema_slow"]),
            rsi_length=int(row["rsi_length"]),
            bb_length=int(row["bb_length"]),
            bb_stddev=float(row["bb_stddev"]),
            stop_loss_pct=float(row["stop_loss_pct"]),
            take_profit_pct=float(row["take_profit_pct"]),
            trailing_stop_pct=float(row["trailing_stop_pct"]),
            min_volume_usd=float(row["min_volume_usd"]),
            long_rsi_cap=float(row["long_rsi_cap"]),
            short_rsi_floor=float(row["short_rsi_floor"]),
            obv_ma_length=int(row.get("obv_ma_length", 14)),
            rvol_threshold=float(row.get("rvol_threshold", 1.5)),
            vwap_band_mult=float(row.get("vwap_band_mult", 1.0)),
            vol_exhaustion_mult=float(row.get("vol_exhaustion_mult", 3.0)),
            effort_result_ratio=float(row.get("effort_result_ratio", 4.0)),
            strategy_type=str(row.get("strategy_type", "ema_rsi_bb")),
            atr_length=int(row.get("atr_length", 14)),
            atr_stop_mult=float(row.get("atr_stop_mult", 1.5)),
            atr_tp_mult=float(row.get("atr_tp_mult", 2.5)),
            rsi_oversold=float(row.get("rsi_oversold", 35.0)),
            rsi_overbought=float(row.get("rsi_overbought", 65.0)),
            mr_tp_mult=float(row.get("mr_tp_mult", 1.0)),
            mr_sl_mult=float(row.get("mr_sl_mult", 1.0)),
        )

    def evaluate(self, raw_df: pd.DataFrame, symbol: str) -> tuple[str, str, dict | None]:
        regime_df = enrich(
            raw_df.copy(),
            self.cfg.ema_fast,
            self.cfg.ema_slow,
            self.cfg.rsi_length,
            self.cfg.bb_length,
            self.cfg.bb_stddev,
        )
        regime_df = add_regime_columns(regime_df)
        regime = self.detect_regime(regime_df)

        agent_row = self.select_agent_for_regime(regime, symbol)
        if not agent_row:
            return "hold", regime, None

        genome = self.build_genome_from_row(agent_row)
        if genome is None:
            return "hold", regime, agent_row

        vol = 0.0
        if "volatility" in regime_df and regime_df["volatility"].dropna().shape[0]:
            vol = float(regime_df["volatility"].dropna().iloc[-1])

        features = {
            "symbol": symbol,
            "regime": regime,
            "volatility": vol,
        }

        if not meta_label_ok(features):
            return "hold", regime, agent_row

        tmp = copy.copy(self.cfg)
        tmp.ema_fast = genome.ema_fast
        tmp.ema_slow = genome.ema_slow
        tmp.rsi_length = genome.rsi_length
        tmp.bb_length = genome.bb_length
        tmp.bb_stddev = genome.bb_stddev
        tmp.stop_loss_pct = genome.stop_loss_pct
        tmp.take_profit_pct = genome.take_profit_pct
        tmp.trailing_stop_pct = genome.trailing_stop_pct
        tmp.min_volume_usd = genome.min_volume_usd
        tmp.atr_stop_mult = genome.atr_stop_mult
        tmp.atr_tp_mult = genome.atr_tp_mult
        tmp.mr_tp_mult = genome.mr_tp_mult
        tmp.mr_sl_mult = genome.mr_sl_mult
        tmp.strategy_type_hint = genome.strategy_type

        trade_df = enrich(
            raw_df.copy(),
            tmp.ema_fast,
            tmp.ema_slow,
            tmp.rsi_length,
            tmp.bb_length,
            tmp.bb_stddev,
            atr_length=genome.atr_length,
        )
        # Regime guard: stop trend strategies from bleeding in ranging markets and vice versa
        trend_regimes = {"trend_high_vol", "trend_low_vol"}
        range_regimes = {"range_high_vol", "range_low_vol"}
        if genome.strategy_type in ("ema_rsi_bb", "volume") and regime in range_regimes:
            return "hold", regime, agent_row
        if genome.strategy_type == "mean_reversion" and regime in trend_regimes:
            return "hold", regime, agent_row

        if genome.strategy_type == "volume":
            strategy = VolumeStrategy(genome)
            trade_df = strategy.prepare(trade_df)
        elif genome.strategy_type == "mean_reversion":
            from app.mean_reversion import MeanReversionStrategy
            strategy = MeanReversionStrategy(genome)
            trade_df = strategy.prepare(trade_df)
        else:
            strategy = AdaptiveStrategyEngine(tmp, genome)
        signal = strategy.evaluate(trade_df)

        # Embed ATR value + multiples into agent_row so caller can use ATR-based stops
        if "atr" in trade_df.columns and not trade_df["atr"].dropna().empty:
            atr_now = float(trade_df["atr"].dropna().iloc[-1])
            if agent_row is not None:
                agent_row = dict(agent_row)
                agent_row["atr_value"] = atr_now
                agent_row["atr_stop_mult"] = genome.atr_stop_mult
                agent_row["atr_tp_mult"] = genome.atr_tp_mult

        # HTF trend gate: only trade 15m signal when 1h trend agrees
        if signal in ("buy", "sell") and not self.htf_trend_ok(symbol, signal):
            return "hold", regime, agent_row

        return signal, regime, agent_row
