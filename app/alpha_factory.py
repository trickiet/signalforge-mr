from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from app.indicators import enrich
from app.regime_utils import add_regime_columns


@dataclass
class AlphaSignal:
    symbol: str
    model: str
    score: float
    direction: str
    regime: str
    features: dict


# Regime compatibility map
# trend_high_vol / trend_low_vol → trend strategies OK, mean-reversion blocked
# range_low_vol                  → mean-reversion OK, trend strategies blocked
# range_high_vol / unknown       → everything blocked (whipsaw / no data)
_TREND_REGIMES   = {"trend_high_vol", "trend_low_vol"}
_SAFE_MR_REGIMES = {"range_low_vol"}
_BLOCKED_REGIMES = {"range_high_vol", "unknown"}


class AlphaFactory:
    def __init__(self, cfg) -> None:
        self.cfg = cfg

    # ── Regime gate ────────────────────────────────────────────────────────────

    def _regime_allows(self, regime: str, strategy_type: str) -> bool:
        """Return True when the current regime permits this strategy type.

        strategy_type:
          "trend"         – breakout / momentum / trend-following
          "mean_reversion" – fade / range strategies
          "any"           – universal (reversal, volume surprise, sweep)
                            still blocked in dangerous regimes
        """
        if regime in _BLOCKED_REGIMES:
            return False
        if strategy_type == "trend" and regime not in _TREND_REGIMES:
            return False
        if strategy_type == "mean_reversion" and regime not in _SAFE_MR_REGIMES:
            return False
        return True

    # ── Feature engineering ────────────────────────────────────────────────────

    def build_features(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        out = enrich(
            df.copy(),
            self.cfg.ema_fast,
            self.cfg.ema_slow,
            self.cfg.rsi_length,
            self.cfg.bb_length,
            self.cfg.bb_stddev,
        )
        out = add_regime_columns(out)
        out["ret_1"] = out["close"].pct_change(1)
        out["ret_3"] = out["close"].pct_change(3)
        out["ret_5"] = out["close"].pct_change(5)
        out["ret_10"] = out["close"].pct_change(10)
        out["ret_20"] = out["close"].pct_change(20)
        out["ema_gap"] = (out["ema_fast"] - out["ema_slow"]) / out["close"]
        out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / out["close"]
        out["bb_pos"] = (out["close"] - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"])
        out["volatility_20"] = out["close"].pct_change().rolling(20).std()
        out["volume_ma_20"] = out["volume"].rolling(20).mean()
        out["volume_z"] = (out["volume"] - out["volume_ma_20"]) / out["volume"].rolling(20).std()
        out["hl_range"] = (out["high"] - out["low"]) / out["close"]
        out["candle_body"] = (out["close"] - out["open"]) / out["close"]
        out["dist_from_ema_fast"] = (out["close"] - out["ema_fast"]) / out["close"]
        out["dist_from_ema_slow"] = (out["close"] - out["ema_slow"]) / out["close"]
        out["symbol"] = symbol
        return out

    def _signal(self, symbol: str, model: str, score: float, direction: str, row: pd.Series) -> AlphaSignal:
        return AlphaSignal(
            symbol=symbol,
            model=model,
            score=round(float(max(score, 0.0)), 4),
            direction=direction,
            regime=str(row.get("regime", "unknown")),
            features=row.to_dict(),
        )

    def _hold(self, symbol: str, model: str, row: pd.Series) -> AlphaSignal:
        return self._signal(symbol, model, 0.0, "hold", row)

    # ── Sub-strategies ─────────────────────────────────────────────────────────

    def breakout_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "trend"):
            return self._hold(symbol, "breakout_alpha", row)
        prev20_high = float(df["high"].tail(21).iloc[:-1].max())
        prev20_low  = float(df["low"].tail(21).iloc[:-1].min())
        close_ = float(row["close"])
        volz   = float(row.get("volume_z", 0) or 0)
        ret5   = float(row.get("ret_5", 0) or 0)
        if close_ > prev20_high and volz > 2.0 and ret5 > 0.005:
            return self._signal(symbol, "breakout_alpha", volz * 0.8 + ret5 * 120, "buy", row)
        if close_ < prev20_low and volz > 2.0 and abs(ret5) > 0.005:
            return self._signal(symbol, "breakout_alpha", volz * 0.8 + abs(ret5) * 120, "sell", row)
        return self._hold(symbol, "breakout_alpha", row)

    def mean_reversion_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "mean_reversion"):
            return self._hold(symbol, "mean_reversion_alpha", row)
        bb_pos = float(row.get("bb_pos", 0.5) or 0.5)
        rsi    = float(row.get("rsi", 50) or 50)
        if bb_pos < 0.25 and rsi < 38:
            return self._signal(symbol, "mean_reversion_alpha",
                                (0.25 - bb_pos) * 20 + (38 - rsi) * 0.12, "buy", row)
        if bb_pos > 0.75 and rsi > 62:
            return self._signal(symbol, "mean_reversion_alpha",
                                (bb_pos - 0.75) * 20 + (rsi - 62) * 0.12, "sell", row)
        return self._hold(symbol, "mean_reversion_alpha", row)

    def trend_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "trend"):
            return self._hold(symbol, "trend_alpha", row)
        ema_gap = float(row.get("ema_gap", 0) or 0)
        ret5    = float(row.get("ret_5", 0) or 0)
        if ema_gap > 0.001 and ret5 > 0.003:
            return self._signal(symbol, "trend_alpha", abs(ema_gap) * 110 + ret5 * 110, "buy", row)
        if ema_gap < -0.001 and ret5 < -0.003:
            return self._signal(symbol, "trend_alpha", abs(ema_gap) * 110 + abs(ret5) * 110, "sell", row)
        return self._hold(symbol, "trend_alpha", row)

    def pullback_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "trend"):
            return self._hold(symbol, "pullback_alpha", row)
        trend_up   = float(row["ema_fast"]) > float(row["ema_slow"])
        trend_down = float(row["ema_fast"]) < float(row["ema_slow"])
        dist    = float(row.get("dist_from_ema_fast", 0) or 0)
        rsi     = float(row.get("rsi", 50) or 50)
        ema_gap = float(row.get("ema_gap", 0) or 0)
        if trend_up and ema_gap > 0.001 and dist < -0.002 and 35 < rsi < 55:
            return self._signal(symbol, "pullback_alpha",
                                abs(dist) * 250 + max(0.0, (55 - rsi) * 0.04), "buy", row)
        if trend_down and ema_gap < -0.001 and dist > 0.002 and 45 < rsi < 65:
            return self._signal(symbol, "pullback_alpha",
                                abs(dist) * 250 + max(0.0, (rsi - 45) * 0.04), "sell", row)
        return self._hold(symbol, "pullback_alpha", row)

    def volatility_expansion_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        # Allowed in trending + high-vol ranging (expansion is regime-agnostic when vol spikes)
        if regime in _BLOCKED_REGIMES or regime == "range_low_vol":
            return self._hold(symbol, "volatility_expansion_alpha", row)
        width = float(row.get("bb_width", 0) or 0)
        ret1  = float(row.get("ret_1", 0) or 0)
        volz  = float(row.get("volume_z", 0) or 0)
        if volz > 2.5 and ret1 > 0.004 and width > 0:
            return self._signal(symbol, "volatility_expansion_alpha",
                                volz * 0.7 + ret1 * 180 + width * 90, "buy", row)
        if volz > 2.5 and ret1 < -0.004 and width > 0:
            return self._signal(symbol, "volatility_expansion_alpha",
                                volz * 0.7 + abs(ret1) * 180 + width * 90, "sell", row)
        return self._hold(symbol, "volatility_expansion_alpha", row)

    def volume_surprise_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "any"):
            return self._hold(symbol, "volume_surprise_alpha", row)
        volz = float(row.get("volume_z", 0) or 0)
        body = float(row.get("candle_body", 0) or 0)
        if volz > 3.0 and body > 0.004:
            return self._signal(symbol, "volume_surprise_alpha", volz * 0.6 + body * 220, "buy", row)
        if volz > 3.0 and body < -0.004:
            return self._signal(symbol, "volume_surprise_alpha", volz * 0.6 + abs(body) * 220, "sell", row)
        return self._hold(symbol, "volume_surprise_alpha", row)

    def range_fade_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        bb_pos = float(row.get("bb_pos", 0.5) or 0.5)
        rsi    = float(row.get("rsi", 50) or 50)
        if "range" in regime and regime not in _BLOCKED_REGIMES:
            if bb_pos < 0.20 and rsi < 40:
                return self._signal(symbol, "range_fade_alpha",
                                    (0.20 - bb_pos) * 15 + (40 - rsi) * 0.08, "buy", row)
            if bb_pos > 0.80 and rsi > 60:
                return self._signal(symbol, "range_fade_alpha",
                                    (bb_pos - 0.80) * 15 + (rsi - 60) * 0.08, "sell", row)
        return self._hold(symbol, "range_fade_alpha", row)

    def relative_strength_alpha(self, symbol: str, df: pd.DataFrame, btc_df: pd.DataFrame | None) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "trend"):
            return self._hold(symbol, "relative_strength_alpha", row)
        if btc_df is None or btc_df.empty or len(df) < 11 or len(btc_df) < 11:
            return self._hold(symbol, "relative_strength_alpha", row)
        asset_ret = float(df["close"].iloc[-1] / df["close"].iloc[-11] - 1)
        btc_ret   = float(btc_df["close"].iloc[-1] / btc_df["close"].iloc[-11] - 1)
        rel = asset_ret - btc_ret
        if rel > 0.02:
            return self._signal(symbol, "relative_strength_alpha", rel * 120, "buy", row)
        if rel < -0.02:
            return self._signal(symbol, "relative_strength_alpha", abs(rel) * 120, "sell", row)
        return self._hold(symbol, "relative_strength_alpha", row)

    def reversal_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        if len(df) < 3:
            return self._hold(symbol, "reversal_alpha", df.iloc[-1])
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "any"):
            return self._hold(symbol, "reversal_alpha", row)
        prev      = df.iloc[-2]
        body      = float(row.get("candle_body", 0) or 0)
        prev_body = float(prev.get("candle_body", 0) or 0)
        rsi       = float(row.get("rsi", 50) or 50)
        if prev_body < -0.003 and body > 0.003 and rsi < 42:
            return self._signal(symbol, "reversal_alpha",
                                abs(prev_body) * 120 + body * 120, "buy", row)
        if prev_body > 0.003 and body < -0.003 and rsi > 58:
            return self._signal(symbol, "reversal_alpha",
                                abs(prev_body) * 120 + abs(body) * 120, "sell", row)
        return self._hold(symbol, "reversal_alpha", row)

    def momentum_burst_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "trend"):
            return self._hold(symbol, "momentum_burst_alpha", row)
        r3  = float(row.get("ret_3", 0) or 0)
        r10 = float(row.get("ret_10", 0) or 0)
        if r3 > 0.003 and r10 > 0.005:
            return self._signal(symbol, "momentum_burst_alpha", r3 * 160 + r10 * 80, "buy", row)
        if r3 < -0.003 and r10 < -0.005:
            return self._signal(symbol, "momentum_burst_alpha", abs(r3) * 160 + abs(r10) * 80, "sell", row)
        return self._hold(symbol, "momentum_burst_alpha", row)

    def opening_impulse_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "trend"):
            return self._hold(symbol, "opening_impulse_alpha", row)
        body      = float(row.get("candle_body", 0) or 0)
        range_pct = float(row.get("hl_range", 0) or 0)
        volz      = float(row.get("volume_z", 0) or 0)
        if body > 0.005 and range_pct > 0.007 and volz > 2.0:
            return self._signal(symbol, "opening_impulse_alpha",
                                body * 200 + range_pct * 120 + volz * 0.3, "buy", row)
        if body < -0.005 and range_pct > 0.007 and volz > 2.0:
            return self._signal(symbol, "opening_impulse_alpha",
                                abs(body) * 200 + range_pct * 120 + volz * 0.3, "sell", row)
        return self._hold(symbol, "opening_impulse_alpha", row)

    def liquidity_sweep_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        if len(df) < 25:
            return self._hold(symbol, "liquidity_sweep_alpha", df.iloc[-1])
        row    = df.iloc[-1]
        regime = str(row.get("regime", "unknown"))
        if not self._regime_allows(regime, "any"):
            return self._hold(symbol, "liquidity_sweep_alpha", row)
        high20 = float(df["high"].tail(21).iloc[:-1].max())
        low20  = float(df["low"].tail(21).iloc[:-1].min())
        close_ = float(row["close"])
        low_   = float(row["low"])
        high_  = float(row["high"])
        body   = float(row.get("candle_body", 0) or 0)
        if low_ < low20 and close_ > low20 and body > 0.004:
            return self._signal(symbol, "liquidity_sweep_alpha", abs(body) * 200, "buy", row)
        if high_ > high20 and close_ < high20 and body < -0.004:
            return self._signal(symbol, "liquidity_sweep_alpha", abs(body) * 200, "sell", row)
        return self._hold(symbol, "liquidity_sweep_alpha", row)

    def regime_bias_alpha(self, symbol: str, df: pd.DataFrame) -> AlphaSignal:
        row     = df.iloc[-1]
        regime  = str(row.get("regime", "unknown"))
        ema_gap = float(row.get("ema_gap", 0) or 0)
        if regime == "trend_high_vol" and ema_gap > 0.004:
            return self._signal(symbol, "regime_bias_alpha", abs(ema_gap) * 90, "buy", row)
        if regime == "trend_high_vol" and ema_gap < -0.004:
            return self._signal(symbol, "regime_bias_alpha", abs(ema_gap) * 90, "sell", row)
        if regime == "range_low_vol":
            bb_pos = float(row.get("bb_pos", 0.5) or 0.5)
            if bb_pos < 0.1:
                return self._signal(symbol, "regime_bias_alpha", (0.1 - bb_pos) * 10, "buy", row)
            if bb_pos > 0.9:
                return self._signal(symbol, "regime_bias_alpha", (bb_pos - 0.9) * 10, "sell", row)
        return self._hold(symbol, "regime_bias_alpha", row)

    def generate(self, symbol: str, df: pd.DataFrame, btc_df: pd.DataFrame | None = None) -> list[AlphaSignal]:
        f = self.build_features(symbol, df)
        if len(f) < 30:
            return []
        return [
            self.breakout_alpha(symbol, f),
            self.mean_reversion_alpha(symbol, f),
            self.trend_alpha(symbol, f),
            self.pullback_alpha(symbol, f),
            self.volatility_expansion_alpha(symbol, f),
            self.volume_surprise_alpha(symbol, f),
            self.range_fade_alpha(symbol, f),
            self.relative_strength_alpha(symbol, f, btc_df),
            self.reversal_alpha(symbol, f),
            self.momentum_burst_alpha(symbol, f),
            self.opening_impulse_alpha(symbol, f),
            self.liquidity_sweep_alpha(symbol, f),
            self.regime_bias_alpha(symbol, f),
        ]
