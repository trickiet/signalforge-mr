import os
from typing import Any

import ccxt
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


class BinanceAdapter:
    def __init__(self, live: bool = False) -> None:
        self.public_client = ccxt.binance({"enableRateLimit": True})
        self.live_client = ccxt.binance(
            {
                "apiKey": os.getenv("BINANCE_API_KEY", ""),
                "secret": os.getenv("BINANCE_API_SECRET", ""),
                "enableRateLimit": True,
            }
        )
        self.live = live

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
        rows = self.public_client.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df

    def create_market_order(self, symbol: str, side: str, amount: float) -> dict[str, Any]:
        if not self.live:
            return {
                "id": "paper-order",
                "symbol": symbol,
                "side": side,
                "amount": amount,
                "status": "filled",
            }
        return self.live_client.create_order(symbol, "market", side, amount)
