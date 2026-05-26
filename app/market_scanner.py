from __future__ import annotations

from app.resilient_exchange import ResilientBinanceExchange


class MarketScanner:
    def __init__(self) -> None:
        self.exchange = ResilientBinanceExchange(live=False)

    def scan(self, symbols: list[str], timeframe: str = "5m", limit: int = 100) -> list[dict]:
        out = []
        for symbol in symbols:
            try:
                df = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            except Exception:
                continue
            if df.empty or len(df) < 25:
                continue

            vol = float(df["volume"].iloc[-1])
            avg_vol = float(df["volume"].tail(20).mean())
            move = float(abs(df["close"].iloc[-1] / df["close"].iloc[-2] - 1)) if len(df) > 1 else 0.0
            breakout = float(df["close"].iloc[-1] >= df["high"].tail(20).max() * 0.999)
            score = 0.0
            if avg_vol > 0:
                score += vol / avg_vol
            score += move * 100
            score += breakout * 2.0

            out.append(
                {
                    "symbol": symbol,
                    "scanner_score": round(score, 4),
                    "last_volume": vol,
                    "avg_volume": avg_vol,
                    "move_pct": round(move * 100, 4),
                }
            )
        out.sort(key=lambda x: x["scanner_score"], reverse=True)
        return out
