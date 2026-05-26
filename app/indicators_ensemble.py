"""
Extended indicator enrichment for the 5-factor ensemble strategy.
Adds EMA-55, ATR, momentum returns, and EMA-200 on top of the base enrich().
"""
import math
import pandas as pd
from app.indicators import enrich


def enrich_ensemble(
    df: pd.DataFrame,
    ema_fast: int = 8,
    ema_slow: int = 21,
    rsi_length: int = 14,
    bb_length: int = 20,
    bb_stddev: float = 2.0,
    atr_length: int = 14,
    atr_percentile_window: int = 100,
) -> pd.DataFrame:
    """
    Runs the base enrich() then adds:
      - ema_55, ema_200           (trend confirmation)
      - atr, atr_pct              (volatility regime gate)
      - mom_1m, mom_3m, mom_6m    (momentum)
      - z_score_50                (mean reversion)
    """
    out = enrich(df, ema_fast, ema_slow, rsi_length, bb_length, bb_stddev)

    # EMA 55 + 200
    out["ema_55"] = out["close"].ewm(span=55, adjust=False).mean()
    out["ema_200"] = out["close"].ewm(span=200, adjust=False).mean()

    # ATR (Wilder)
    high_low = out["high"] - out["low"]
    high_pc = (out["high"] - out["close"].shift(1)).abs()
    low_pc = (out["low"] - out["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    out["atr"] = tr.ewm(span=atr_length, min_periods=atr_length, adjust=False).mean()
    out["atr_pct"] = out["atr"] / out["close"]

    # ATR percentile over rolling window (0–100) — high = choppy/volatile
    out["atr_percentile"] = (
        out["atr_pct"]
        .rolling(atr_percentile_window)
        .rank(pct=True) * 100
    )

    # Momentum: rolling sum of 1-bar returns
    returns = out["close"].pct_change()
    out["mom_1m"] = returns.rolling(21).sum()
    out["mom_3m"] = returns.rolling(63).sum()
    out["mom_6m"] = returns.rolling(126).sum()

    # Mean reversion: z-score vs 50-bar MA
    ma_50 = out["close"].rolling(50).mean()
    std_50 = out["close"].rolling(50).std()
    out["z_score_50"] = (out["close"] - ma_50) / std_50.replace(0, math.nan)

    return out
