"""
MeanReversionStrategy — Bollinger Band reversion for range regimes.

Logic:
  BUY  when close <= bb_lower AND rsi < genome.rsi_oversold
  SELL when close >= bb_upper AND rsi > genome.rsi_overbought

Stop/TP are set via BB geometry in BacktestEngine:
  TP = bb_mid (natural reversion target)
  SL = bb_lower - (bb_mid - bb_lower)  for buys  (1:1 R/R by default)

Designed for range_low_vol and range_high_vol regimes.
The regime guard in regime_switching_live.py prevents this from firing in trend regimes.
"""
from __future__ import annotations

import pandas as pd


class MeanReversionStrategy:
    def __init__(self, genome) -> None:
        self.genome = genome

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        # enrich() already adds bb_mid, bb_upper, bb_lower, rsi — nothing more needed
        return df

    def evaluate(self, df: pd.DataFrame) -> str:
        if len(df) < 30:
            return "hold"

        row = df.iloc[-1]

        required = ("bb_upper", "bb_lower", "bb_mid", "rsi", "close", "notional_volume")
        for col in required:
            val = row.get(col)
            if val is None or pd.isna(val):
                return "hold"

        close = float(row["close"])
        rsi = float(row["rsi"])
        bb_upper = float(row["bb_upper"])
        bb_lower = float(row["bb_lower"])
        volume_ok = float(row["notional_volume"]) >= self.genome.min_volume_usd

        if not volume_ok:
            return "hold"

        if close <= bb_lower and rsi < self.genome.rsi_oversold:
            return "buy"
        if close >= bb_upper and rsi > self.genome.rsi_overbought:
            return "sell"
        return "hold"
