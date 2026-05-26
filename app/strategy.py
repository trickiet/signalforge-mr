import pandas as pd
from app.config import BotConfig


class StrategyEngine:
    def __init__(self, cfg: BotConfig, sentiment_provider=None) -> None:
        self.cfg = cfg
        self.sentiment_provider = sentiment_provider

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

        volume_ok = row["notional_volume"] >= self.cfg.min_volume_usd
        volatility_ok = pd.notna(row["bb_upper"]) and pd.notna(row["bb_lower"])

        sentiment_bias = 0.0
        if self.cfg.enable_x_signal_filter and self.sentiment_provider is not None:
            sentiment_bias = self.sentiment_provider.fetch_bias()

        long_signal = (bullish_cross or bullish_follow) and volume_ok and volatility_ok and row["rsi"] < 75
        short_signal = (bearish_cross or bearish_follow) and volume_ok and volatility_ok and row["rsi"] > 25

        if long_signal:
            if not self.cfg.enable_x_signal_filter or sentiment_bias >= self.cfg.x_signal_bias_threshold:
                return "buy"

        if short_signal:
            if not self.cfg.enable_x_signal_filter or sentiment_bias <= -self.cfg.x_signal_bias_threshold:
                return "sell"

        return "hold"
