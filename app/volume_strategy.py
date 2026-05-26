from __future__ import annotations

import pandas as pd
import numpy as np


class VolumeStrategy:
    """
    Signal strategy based on OBV trend, relative volume, VWAP, and volume spread analysis.

    Usage:
        vs = VolumeStrategy(genome)
        df = vs.prepare(df)          # adds indicator columns — call once before BacktestEngine
        signal = vs.evaluate(df)     # reads pre-computed columns from last row
    """

    def __init__(self, genome) -> None:
        self.genome = genome

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all volume indicator columns to df. Returns a new DataFrame.
        df must have columns: timestamp (ms epoch int), open, high, low, close, volume.
        """
        df = df.copy()

        # OBV — direction of each bar (+1 up, -1 down, 0 flat)
        direction = np.sign(df["close"].diff()).fillna(0)
        df["obv"] = (df["volume"] * direction).cumsum()
        df["obv_ma"] = df["obv"].ewm(span=self.genome.obv_ma_length, adjust=False).mean()

        # Relative volume vs rolling 20-bar mean (clip denominator to avoid div/0)
        df["rvol"] = df["volume"] / df["volume"].rolling(20).mean().clip(lower=1.0)

        # VWAP — resets per calendar day, computed from timestamp column (ms epoch)
        typical = (df["high"] + df["low"] + df["close"]) / 3
        dates = pd.to_datetime(df["timestamp"], unit="ms").dt.date
        df["vwap"] = np.nan
        for _date, group_idx in df.groupby(dates).groups.items():
            grp = df.loc[group_idx]
            typ_grp = typical.loc[group_idx]
            cum_tv = (typ_grp * grp["volume"]).cumsum()
            cum_v = grp["volume"].cumsum().clip(lower=1.0)
            df.loc[group_idx, "vwap"] = (cum_tv / cum_v).values

        # VSA effort (volume × range) vs result (|close - open|)
        effort = df["volume"] * (df["high"] - df["low"])
        result = (df["close"] - df["open"]).abs().clip(lower=1e-9)
        df["effort_result"] = effort / result

        # Climax bar detection — produce NaN on early bars so the NaN guard in evaluate() fires
        vol_avg = df["volume"].rolling(20).mean()
        df["vol_spike"] = np.where(
            vol_avg.isna(),
            np.nan,
            df["volume"] > (self.genome.vol_exhaustion_mult * vol_avg),
        )
        df["candle_pos"] = (df["close"] - df["low"]) / (
            (df["high"] - df["low"]).clip(lower=1e-9)
        )

        return df

    def evaluate(self, df: pd.DataFrame) -> str:
        """
        Read pre-computed indicator columns from the last row of df.
        Returns 'buy', 'sell', or 'hold'.
        df must have been processed by prepare() first.
        """
        if len(df) < 20:
            return "hold"

        row = df.iloc[-1]

        # Guard: return hold if required indicators are NaN (early bars)
        required = ("obv", "obv_ma", "vwap", "rvol", "effort_result", "vol_spike", "candle_pos")
        if any(pd.isna(row[c]) for c in required):
            return "hold"

        obv_bullish = row["obv"] > row["obv_ma"]
        obv_bearish = row["obv"] < row["obv_ma"]

        rvol_ok = bool(row["rvol"] > self.genome.rvol_threshold)

        above_vwap = row["close"] > row["vwap"]
        below_vwap = row["close"] < row["vwap"]

        # Absorption: high effort, low result = someone is eating the move
        not_absorbing = row["effort_result"] < self.genome.effort_result_ratio

        vol_spike = bool(row["vol_spike"])
        candle_pos = float(row["candle_pos"])

        # Climax sell: massive volume, close near bottom of range → capitulation → buy
        climax_sell = vol_spike and candle_pos < 0.25
        # Climax buy: massive volume, close near top of range → exhaustion → sell
        climax_buy = vol_spike and candle_pos > 0.75

        long_signal = (obv_bullish and rvol_ok and above_vwap and not_absorbing) or climax_sell
        short_signal = (obv_bearish and rvol_ok and below_vwap and not_absorbing) or climax_buy

        if long_signal:
            return "buy"
        if short_signal:
            return "sell"
        return "hold"
