from dataclasses import dataclass
import pandas as pd


@dataclass
class Trade:
    entry_time: str
    exit_time: str
    side: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    reason: str


class BacktestEngine:
    def __init__(self, df: pd.DataFrame, strategy, cfg, fee_rate: float = 0.001, slippage: float = 0.001):
        self.df = df
        self.strategy = strategy
        self.cfg = cfg
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.balance = cfg.starting_balance
        self.trades = []
        self.position = None

    def run(self):
        for i in range(100, len(self.df)):
            sample = self.df.iloc[: i + 1]
            candle = self.df.iloc[i]

            if self.position:
                self.manage_position(candle)

            signal = self.strategy.evaluate(sample)
            if signal in {"buy", "sell"} and not self.position:
                self.open_position(signal, candle)

        return self.trades, self.balance

    def open_position(self, side, candle):
        price = candle["close"] * (1 + self.slippage if side == "buy" else 1 - self.slippage)
        size = self.cfg.quote_risk_per_trade / price

        strategy_hint = getattr(self.cfg, "strategy_type_hint", "")
        atr = candle["atr"] if "atr" in candle.index else None
        atr_stop_mult = getattr(self.cfg, "atr_stop_mult", None)
        atr_tp_mult = getattr(self.cfg, "atr_tp_mult", None)
        mr_tp_mult = getattr(self.cfg, "mr_tp_mult", None)
        mr_sl_mult = getattr(self.cfg, "mr_sl_mult", None)

        if strategy_hint == "mean_reversion" and mr_tp_mult and mr_sl_mult:
            # BB-geometry stops: TP at midline, SL at equal distance on the other side
            bb_mid = candle["bb_mid"] if "bb_mid" in candle.index else None
            bb_lower = candle["bb_lower"] if "bb_lower" in candle.index else None
            bb_upper = candle["bb_upper"] if "bb_upper" in candle.index else None
            if bb_mid is not None and bb_lower is not None and not pd.isna(bb_mid) and not pd.isna(bb_lower):
                if side == "buy":
                    half_width = abs(float(bb_mid) - float(bb_lower))
                else:
                    half_width = abs(float(bb_upper) - float(bb_mid))
                tp_dist = half_width * float(mr_tp_mult)
                sl_dist = half_width * float(mr_sl_mult)
                stop = price - sl_dist if side == "buy" else price + sl_dist
                tp = price + tp_dist if side == "buy" else price - tp_dist
            else:
                stop = price * (1 - self.cfg.stop_loss_pct) if side == "buy" else price * (1 + self.cfg.stop_loss_pct)
                tp = price * (1 + self.cfg.take_profit_pct) if side == "buy" else price * (1 - self.cfg.take_profit_pct)
        elif atr is not None and not pd.isna(atr) and atr_stop_mult and atr_tp_mult:
            # ATR-based stops: breathe with volatility
            stop_dist = float(atr) * float(atr_stop_mult)
            tp_dist = float(atr) * float(atr_tp_mult)
            stop = price - stop_dist if side == "buy" else price + stop_dist
            tp = price + tp_dist if side == "buy" else price - tp_dist
        else:
            stop = price * (1 - self.cfg.stop_loss_pct) if side == "buy" else price * (1 + self.cfg.stop_loss_pct)
            tp = price * (1 + self.cfg.take_profit_pct) if side == "buy" else price * (1 - self.cfg.take_profit_pct)

        self.position = {"side": side, "entry": price, "size": size, "stop": stop, "tp": tp, "time": candle["timestamp"]}

    def manage_position(self, candle):
        price = candle["close"]
        pos = self.position
        exit_reason = None

        max_age_minutes = int(getattr(self.cfg, "max_position_age_minutes", 0) or 0)
        if max_age_minutes > 0:
            age = (
                self._to_timestamp(candle["timestamp"])
                - self._to_timestamp(pos["time"])
            ).total_seconds() / 60.0
            if age >= max_age_minutes:
                self.close_position(price, candle, "max_age")
                return

        if pos["side"] == "buy":
            if candle["low"] <= pos["stop"]:
                price = pos["stop"]
                exit_reason = "stop"
            elif candle["high"] >= pos["tp"]:
                price = pos["tp"]
                exit_reason = "take_profit"
        else:
            if candle["high"] >= pos["stop"]:
                price = pos["stop"]
                exit_reason = "stop"
            elif candle["low"] <= pos["tp"]:
                price = pos["tp"]
                exit_reason = "take_profit"

        if exit_reason:
            self.close_position(price, candle, exit_reason)

    def close_position(self, price, candle, reason):
        pos = self.position
        # Apply exit slippage (adverse to direction, same as entry)
        exit_price = price * (1 - self.slippage if pos["side"] == "buy" else 1 + self.slippage)
        pnl = (exit_price - pos["entry"]) * pos["size"] if pos["side"] == "buy" else (pos["entry"] - exit_price) * pos["size"]
        pnl -= abs(pos["entry"] * pos["size"] * self.fee_rate)   # entry fee
        pnl -= abs(exit_price  * pos["size"] * self.fee_rate)    # exit fee (round-trip cost)
        self.balance += pnl
        self.trades.append(Trade(str(pos["time"]), str(candle["timestamp"]), pos["side"], pos["entry"], exit_price, pos["size"], pnl, reason))
        self.position = None

    @staticmethod
    def _to_timestamp(value):
        if isinstance(value, (int, float)):
            return pd.Timestamp(value, unit="ms", tz="UTC").tz_localize(None)
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts
