from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from app.decision_id import make_alpha_decision_id
from app.alpha_factory import AlphaFactory
from app.audit import log_event
from app.config import BotConfig
from app.indicators import enrich
from app.journal import init_db
from app.live_promotion_lock import live_mode_allowed
from app.market_scanner import MarketScanner
from app.multi_symbol_live import MultiSymbolLiveExecutionEngine
from app.portfolio_allocator import PortfolioAllocator
from app.portfolio_risk import PortfolioRiskManager
from app.reconciliation import ExchangeReconciler
from app.regime_switching_live import RegimeSwitchingLiveEngine
from app.resilient_exchange import ResilientBinanceExchange
from app.risk import RiskManager
from app.rl_trader import RLTrader
from app.state import RuntimeState
from app.strategy import StrategyEngine
from app.telegram_bot import send_message

CONFIG_PATH = Path("config.json")
WS_CACHE_DIR = Path("data/ws_cache")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("signalforge_multi")


def load_symbols(cfg: BotConfig) -> list[str]:
    raw = json.loads(CONFIG_PATH.read_text())
    symbols = raw.get("symbols")
    if isinstance(symbols, list) and symbols:
        return symbols
    return [cfg.symbol]


def sanitize_symbol(symbol: str) -> str:
    return symbol.replace("/", "").lower()


def load_ws_cache(symbol: str, timeframe: str):
    path = WS_CACHE_DIR / f"{sanitize_symbol(symbol)}_{timeframe}.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


class MultiSymbolTradingBot:
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.symbols = load_symbols(cfg)
        self.config_path = BotConfig.source_path(CONFIG_PATH)
        self.exchange = ResilientBinanceExchange(live=cfg.mode == "live")
        self.risk = RiskManager(cfg)
        self.portfolio_risk = PortfolioRiskManager(cfg)
        self.strategy = StrategyEngine(cfg)
        self.execution = MultiSymbolLiveExecutionEngine(self.exchange, cfg)
        self.regime_live = RegimeSwitchingLiveEngine(cfg)
        self.reconciler = ExchangeReconciler(self.exchange, cfg)
        self.scanner = MarketScanner()
        self.rl = RLTrader()
        self.alpha_factory = AlphaFactory(cfg)
        from app.ensemble_scorer import EnsembleScorer
        self.ensemble = EnsembleScorer()
        self.allocator = PortfolioAllocator(cfg)

    def _record_exit_event(self, symbol: str, pos, reason: str, exit_price: float, pnl: float) -> None:
        state = RuntimeState.load()
        event = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "side": pos.side,
            "reason": reason,
            "exit_price": round(float(exit_price), 6),
            "pnl": round(float(pnl), 4),
            "signal_source": getattr(pos, "signal_source", "unknown"),
            "genome_id": getattr(pos, "genome_id", None),
            "decision_id": getattr(pos, "decision_id", None),
        }
        recent = list(state.get("recent_exit_events", []))
        recent.append(event)
        RuntimeState.update(latest_exit_event=event, recent_exit_events=recent[-10:])

    def _build_trade_context(
        self,
        symbol: str,
        signal: str,
        row: dict,
        regime_name: str,
        agent_row: dict | None,
    ) -> dict:
        if agent_row and agent_row.get("genome_id"):
            return {
                "signal_source": "regime_live",
                "decision_id": str(agent_row["genome_id"]),
                "genome_id": agent_row["genome_id"],
                "regime": regime_name,
                "decision_summary": {
                    "source": "regime_live",
                    "genome_id": agent_row.get("genome_id"),
                    "avg_score": agent_row.get("avg_score"),
                    "oos_sharpe": agent_row.get("oos_sharpe", agent_row.get("avg_sharpe")),
                    "strategy_type": agent_row.get("strategy_type"),
                    "signal": signal,
                    "regime": regime_name,
                },
            }

        decision_id = make_alpha_decision_id(symbol, self.cfg.timeframe, row)
        return {
            "signal_source": "alpha_factory",
            "decision_id": decision_id,
            "genome_id": None,
            "regime": regime_name,
            "decision_summary": {
                "source": "alpha_factory",
                "decision_id": decision_id,
                "ensemble_score": row.get("ensemble_score"),
                "aligned_models_count": row.get("aligned_models_count"),
                "signal": signal,
                "regime": regime_name,
            },
        }

    def sync_runtime_state(self, extra: dict | None = None) -> None:
        payload = {
            "open_positions": [p.__dict__ for p in self.execution.positions.values()],
            "watched_symbols": self.symbols,
            "last_heartbeat": datetime.now(timezone.utc).isoformat(),
            "config_path": self.config_path,
            "config_fingerprint": self.cfg.fingerprint(),
            "config_mode": self.cfg.mode,
            "config_timeframe": self.cfg.timeframe,
        }
        if extra:
            payload.update(extra)
        RuntimeState.update(**payload)

    def _notify(self, msg: str) -> None:
        send_message(f"[{self.cfg.instance_name}] {msg}")

    def can_open_more(self) -> bool:
        return len(self.execution.positions) < self.cfg.max_open_positions

    def get_frame(self, symbol: str):
        if bool(getattr(self.cfg, "websocket_enabled", True)):
            ws_df = load_ws_cache(symbol, self.cfg.timeframe)
            if ws_df is not None and len(ws_df) >= 100:
                return ws_df.tail(300).copy()
        return self.exchange.fetch_ohlcv(symbol, self.cfg.timeframe, limit=300)

    def manage_positions(self, latest_prices: dict[str, float]) -> None:
        for symbol, pos in list(self.execution.positions.items()):
            last_price = latest_prices.get(symbol)
            if last_price is None:
                continue
            should_exit, reason, exit_price = self.execution.should_exit(pos, last_price)
            if should_exit:
                order, pnl = self.execution.close_position(symbol, exit_price, reason)
                self.risk.register_trade_result(pnl)
                self.rl.update(pnl)
                self._record_exit_event(symbol, pos, reason, exit_price, pnl)
                self._notify(
                    f"CLOSE\nsymbol={symbol}\nreason={reason}\nside={pos.side}\nentry={round(pos.entry_price, 6)}\nexit={round(exit_price, 6)}\namount={pos.amount}\npnl={round(pnl, 4)}\norder_id={order.get('id', '')}"
                )

    def step(self) -> None:
        state = RuntimeState.load()
        if self.cfg.kill_switch or state.get("kill_switch"):
            log_event("bot_step_blocked", payload={"reason": "kill_switch"})
            return
        if state.get("is_paused"):
            return

        if self.cfg.mode == "live":
            allowed, report = live_mode_allowed()
            if not allowed:
                RuntimeState.update(last_error=f"Live blocked by promotion lock: {report.get('reasons', [])}")
                log_event("promotion_lock_block_runtime", status="blocked", payload=report)
                return

        if not self.risk.can_trade():
            return

        RuntimeState.update(last_signal="ok")

        scan = self.scanner.scan(self.symbols, timeframe=self.cfg.timeframe, limit=100)
        ranked_symbols = [x["symbol"] for x in scan] if scan else self.symbols

        latest_prices = {}
        latest_frames = {}
        enriched_frames = {}
        alpha_signals = []

        btc_df = None
        if "BTC/USDT" in ranked_symbols:
            try:
                btc_df = self.get_frame("BTC/USDT")
            except Exception:
                btc_df = None

        for symbol in ranked_symbols:
            try:
                raw_df = btc_df.copy() if symbol == "BTC/USDT" and btc_df is not None else self.get_frame(symbol)
            except Exception:
                continue
            latest_frames[symbol] = raw_df.copy()
            base_df = enrich(raw_df.copy(), self.cfg.ema_fast, self.cfg.ema_slow, self.cfg.rsi_length, self.cfg.bb_length, self.cfg.bb_stddev)
            enriched_frames[symbol] = base_df
            latest_prices[symbol] = float(base_df.iloc[-1]["close"])
            alpha_signals.extend(self.alpha_factory.generate(symbol, raw_df.copy(), btc_df=btc_df))

        combined = self.ensemble.combine(alpha_signals)
        candidates = list(combined.values())

        available_equity = self.exchange.estimate_equity_usdt(self.symbols) if self.cfg.mode == "live" else float(self.cfg.starting_balance)
        allocations = self.allocator.allocate(
            candidates,
            available_equity=available_equity,
            open_positions_count=len(self.execution.positions),
            latest_frames=latest_frames,
            open_symbols=list(self.execution.positions.keys()),
        )

        self.sync_runtime_state(
            {
                "scanner_candidates": ranked_symbols,
                "alpha_candidates": allocations,
            }
        )

        self.manage_positions(latest_prices)

        last_signal_map = {}
        last_regime_map = {}
        active_agent_map = {}

        for row in allocations:
            symbol = row["symbol"]
            signal = row["direction"]
            if signal == "hold":
                continue
            if symbol in self.execution.positions:
                continue
            if not self.can_open_more():
                break

            allowed, reason = self.portfolio_risk.allow_entry(symbol, self.execution.positions, latest_frames)
            if not allowed:
                log_event("portfolio_risk_block", status="blocked", payload={"symbol": symbol, "reason": reason})
                continue

            regime_signal, regime_name, agent_row = self.regime_live.evaluate(latest_frames[symbol].copy(), symbol)
            if regime_signal in {"buy", "sell"}:
                signal = regime_signal

            force_strategy = getattr(self.cfg, "force_strategy_type", None)
            if force_strategy and (agent_row is None or agent_row.get("strategy_type") != force_strategy):
                continue

            last_price = latest_prices[symbol]
            quote_risk = float(row.get("allocated_quote_risk", self.cfg.quote_risk_per_trade))
            amount = round(quote_risk / last_price, 6)
            side = "buy" if signal == "buy" else "sell"

            atr_val = float(agent_row["atr_value"]) if agent_row and "atr_value" in agent_row else None
            atr_sml = float(agent_row["atr_stop_mult"]) if agent_row and "atr_stop_mult" in agent_row else None
            atr_tpm = float(agent_row["atr_tp_mult"]) if agent_row and "atr_tp_mult" in agent_row else None
            # Fallback: use live ATR from enriched frame when no genome provides it
            if atr_val is None:
                enr = enriched_frames.get(symbol)
                if enr is not None and not enr.empty and "atr" in enr.columns:
                    _atr = float(enr.iloc[-1].get("atr") or 0)
                    if _atr > 0:
                        atr_val = _atr
                        atr_sml = float(getattr(self.cfg, "atr_stop_mult", 1.5))
                        atr_tpm = float(getattr(self.cfg, "atr_tp_mult", 1.0))
            trade_ctx = self._build_trade_context(symbol, signal, row, regime_name, agent_row)
            pos, order = self.execution.open_market_position(
                symbol,
                side,
                last_price,
                amount,
                genome_id=trade_ctx["genome_id"],
                atr_value=atr_val,
                atr_stop_mult=atr_sml,
                atr_tp_mult=atr_tpm,
                signal_source=trade_ctx["signal_source"],
                decision_id=trade_ctx["decision_id"],
                regime=regime_name,
            )
            if pos is None:
                continue

            last_signal_map[symbol] = signal
            last_regime_map[symbol] = regime_name
            active_agent_map[symbol] = trade_ctx["decision_summary"]

            self._notify(
                f"OPEN\nsymbol={symbol}\nside={side}\nregime={regime_name}\nscore={row.get('ensemble_score')}\nprice={round(last_price, 6)}\namount={amount}\nstop_loss={round(pos.stop_loss, 6)}\ntake_profit={round(pos.take_profit, 6)}\ntrailing_stop={round(pos.trailing_stop, 6)}\norder_id={order.get('id', '')}"
            )

        # Fallback: when alpha produces no actionable signals, evaluate regime_live
        # directly for each unwatched symbol so the bot still trades.
        for symbol in ranked_symbols:
            if symbol in self.execution.positions:
                continue
            if symbol in last_signal_map:
                continue
            if not self.can_open_more():
                break

            allowed, reason = self.portfolio_risk.allow_entry(symbol, self.execution.positions, latest_frames)
            if not allowed:
                continue

            regime_signal, regime_name, agent_row = self.regime_live.evaluate(latest_frames[symbol].copy(), symbol)
            if regime_signal not in ("buy", "sell"):
                continue

            last_price = latest_prices[symbol]
            amount = round(float(self.cfg.quote_risk_per_trade) / last_price, 6)
            side = regime_signal

            atr_val = float(agent_row["atr_value"]) if agent_row and "atr_value" in agent_row else None
            atr_sml = float(agent_row["atr_stop_mult"]) if agent_row and "atr_stop_mult" in agent_row else None
            atr_tpm = float(agent_row["atr_tp_mult"]) if agent_row and "atr_tp_mult" in agent_row else None
            # Fallback: use live ATR from enriched frame when no genome provides it
            if atr_val is None:
                enr = enriched_frames.get(symbol)
                if enr is not None and not enr.empty and "atr" in enr.columns:
                    _atr = float(enr.iloc[-1].get("atr") or 0)
                    if _atr > 0:
                        atr_val = _atr
                        atr_sml = float(getattr(self.cfg, "atr_stop_mult", 1.5))
                        atr_tpm = float(getattr(self.cfg, "atr_tp_mult", 1.0))
            trade_ctx = self._build_trade_context(
                symbol,
                regime_signal,
                {"symbol": symbol, "direction": regime_signal, "regime": regime_name},
                regime_name,
                agent_row,
            )
            pos, order = self.execution.open_market_position(
                symbol,
                side,
                last_price,
                amount,
                genome_id=trade_ctx["genome_id"],
                atr_value=atr_val,
                atr_stop_mult=atr_sml,
                atr_tp_mult=atr_tpm,
                signal_source=trade_ctx["signal_source"],
                decision_id=trade_ctx["decision_id"],
                regime=regime_name,
            )
            if pos is None:
                continue

            last_signal_map[symbol] = regime_signal
            last_regime_map[symbol] = regime_name
            active_agent_map[symbol] = trade_ctx["decision_summary"]

            self._notify(
                f"OPEN\nsymbol={symbol}\nside={side}\nregime={regime_name}\nsource=regime_live\nprice={round(last_price, 6)}\namount={amount}\nstop_loss={round(pos.stop_loss, 6)}\ntake_profit={round(pos.take_profit, 6)}\ntrailing_stop={round(pos.trailing_stop, 6)}\norder_id={order.get('id', '')}"
            )

        self.sync_runtime_state(
            {
                "scanner_candidates": ranked_symbols,
                "alpha_candidates": allocations,
                "last_signal_map": last_signal_map,
                "last_regime_map": last_regime_map,
                "active_agent_map": active_agent_map,
            }
        )

    def run(self) -> None:
        init_db()
        RuntimeState.update(last_error=None)
        self.sync_runtime_state()
        self.reconciler.rebuild_runtime_from_exchange(self.symbols)
        self._notify(f"SignalForge alpha portfolio bot started. symbols={', '.join(self.symbols)}")
        log_event(
            "bot_start",
            payload={
                "symbols": self.symbols,
                "mode": self.cfg.mode,
                "config_path": self.config_path,
                "config_fingerprint": self.cfg.fingerprint(),
            },
        )

        while True:
            try:
                self.step()
            except Exception as exc:
                logger.exception("Loop error: %s", exc)
                RuntimeState.update(last_error=str(exc), last_heartbeat=datetime.now(timezone.utc).isoformat())
                log_event("bot_loop_error", status="error", payload={"error": str(exc)})
                self._notify(f"Bot error: {exc}")
            time.sleep(self.cfg.poll_seconds)


if __name__ == "__main__":
    cfg = BotConfig.load()
    MultiSymbolTradingBot(cfg).run()
