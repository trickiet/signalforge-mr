import logging
import time
from datetime import datetime, timezone

from app.config import BotConfig
from app.exchange import BinanceAdapter
from app.indicators import enrich
from app.journal import init_db
from app.live_execution import LiveExecutionEngine
from app.risk import RiskManager
from app.sentiment import XSentimentProvider
from app.state import RuntimeState
from app.strategy import StrategyEngine
from app.telegram_bot import send_message

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("signalforge")


class TradingBot:
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.exchange = BinanceAdapter(live=cfg.mode == "live")
        self.risk = RiskManager(cfg)
        self.sentiment = XSentimentProvider() if cfg.enable_x_signal_filter else None
        self.strategy = StrategyEngine(cfg, self.sentiment)
        self.execution = LiveExecutionEngine(self.exchange, cfg)

    def sync_runtime_state(self) -> None:
        RuntimeState.update(
            open_positions=[p.__dict__ for p in self.execution.positions],
            last_heartbeat=datetime.now(timezone.utc).isoformat(),
        )

    def manage_live_positions(self, last_price: float) -> None:
        for pos in self.execution.positions[:]:
            should_exit, reason, exit_price = self.execution.should_exit(pos, last_price)
            if should_exit:
                order, pnl = self.execution.close_position(pos, exit_price, reason)
                self.risk.register_trade_result(pnl)
                send_message(
                    f"CLOSE\n"
                    f"symbol={pos.symbol}\n"
                    f"reason={reason}\n"
                    f"side={pos.side}\n"
                    f"entry={round(pos.entry_price, 6)}\n"
                    f"exit={round(exit_price, 6)}\n"
                    f"amount={pos.amount}\n"
                    f"pnl={round(pnl, 4)}\n"
                    f"order_id={order.get('id', '')}"
                )

    def step(self) -> None:
        state = RuntimeState.load()
        if self.cfg.kill_switch or state.get("kill_switch"):
            return
        if state.get("is_paused"):
            return
        if not self.risk.can_trade():
            return

        df = self.exchange.fetch_ohlcv(self.cfg.symbol, self.cfg.timeframe, limit=300)
        df = enrich(df, self.cfg.ema_fast, self.cfg.ema_slow, self.cfg.rsi_length, self.cfg.bb_length, self.cfg.bb_stddev)
        signal = self.strategy.evaluate(df)
        last_price = float(df.iloc[-1]["close"])

        RuntimeState.update(last_signal=signal)
        self.manage_live_positions(last_price)

        if signal == "hold":
            self.sync_runtime_state()
            return

        if len(self.execution.positions) >= self.cfg.max_open_positions:
            self.sync_runtime_state()
            return

        side = "buy" if signal == "buy" else "sell"
        amount = self.risk.size_position(last_price)
        pos, order = self.execution.open_market_position(self.cfg.symbol, side, last_price, amount)
        send_message(
            f"OPEN\n"
            f"symbol={pos.symbol}\n"
            f"side={side}\n"
            f"price={round(last_price, 6)}\n"
            f"amount={amount}\n"
            f"stop_loss={round(pos.stop_loss, 6)}\n"
            f"take_profit={round(pos.take_profit, 6)}\n"
            f"trailing_stop={round(pos.trailing_stop, 6)}\n"
            f"order_id={order.get('id', '')}"
        )
        self.sync_runtime_state()

    def run(self) -> None:
        init_db()
        RuntimeState.update(last_error=None)
        send_message("SignalForge bot started.")
        while True:
            try:
                self.step()
            except Exception as exc:
                logger.exception("Loop error: %s", exc)
                RuntimeState.update(last_error=str(exc), last_heartbeat=datetime.now(timezone.utc).isoformat())
                send_message(f"Bot error: {exc}")
            time.sleep(self.cfg.poll_seconds)


if __name__ == "__main__":
    cfg = BotConfig.load()
    TradingBot(cfg).run()
