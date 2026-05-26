import math
import pandas as pd


def enrich(df: pd.DataFrame, ema_fast: int, ema_slow: int, rsi_length: int, bb_length: int, bb_stddev: float, atr_length: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=ema_fast, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=ema_slow, adjust=False).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(rsi_length).mean()
    loss = -delta.clip(upper=0).rolling(rsi_length).mean()
    rs = gain / loss.replace(0, math.nan)
    out["rsi"] = 100 - (100 / (1 + rs))

    ma = out["close"].rolling(bb_length).mean()
    std = out["close"].rolling(bb_length).std()
    out["bb_mid"] = ma
    out["bb_upper"] = ma + bb_stddev * std
    out["bb_lower"] = ma - bb_stddev * std
    out["notional_volume"] = out["close"] * out["volume"]

    # ATR — True Range uses high/low/prev_close; EWM smoothed
    if "high" in out.columns and "low" in out.columns:
        hl = out["high"] - out["low"]
        hc = (out["high"] - out["close"].shift()).abs()
        lc = (out["low"] - out["close"].shift()).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        out["atr"] = tr.ewm(span=atr_length, adjust=False).mean()
    else:
        out["atr"] = math.nan

    return out
