from __future__ import annotations

import pandas as pd


def add_regime_columns(df: pd.DataFrame, vol_lookback: int = 20, trend_threshold: float = 0.002) -> pd.DataFrame:
    out = df.copy()
    out["returns"] = out["close"].pct_change()
    out["volatility"] = out["returns"].rolling(vol_lookback).std()
    out["trend_strength"] = ((out["ema_fast"] - out["ema_slow"]) / out["close"]).abs()

    def classify(row):
        if pd.isna(row.get("volatility")) or pd.isna(row.get("trend_strength")):
            return "unknown"
        high_vol = row["volatility"] > out["volatility"].median()
        trending = row["trend_strength"] >= trend_threshold
        if trending and high_vol:
            return "trend_high_vol"
        if trending and not high_vol:
            return "trend_low_vol"
        if not trending and high_vol:
            return "range_high_vol"
        return "range_low_vol"

    out["regime"] = out.apply(classify, axis=1)
    return out
