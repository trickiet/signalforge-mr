"""
5-Factor Ensemble Strategy
==========================
Combines five sub-signals using weighted scoring, with an ATR volatility
gate that blocks new entries during choppy/high-volatility regimes.

Sub-signals and weights (mirrors virattt/ai-hedge-fund technicals.py):
  trend        25%  — EMA 8/21/55 stack alignment
  momentum     25%  — 1m/3m/6m return quintile
  mean_rev     20%  — 50-bar z-score vs Bollinger bands
  stat_arb     15%  — return distribution skew
  volatility   15%  — ATR expansion/contraction signal

Volatility gate (key fix vs baseline):
  If atr_percentile > ATR_GATE_PCT, no new entries are opened.
  This suppresses the over-trading burst seen in choppy Feb 2026 markets.

Drop-in replacement for StrategyEngine — same .evaluate(df) interface.
"""
import math
import pandas as pd


# ── Weights ────────────────────────────────────────────────────────────────
WEIGHTS = {
    "trend":     0.25,
    "momentum":  0.25,
    "mean_rev":  0.20,
    "stat_arb":  0.15,
    "volatility":0.15,
}

# Signal thresholds
BUY_THRESHOLD  =  0.35   # weighted score > +0.35 → buy
SELL_THRESHOLD = -0.35   # weighted score < -0.35 → sell
ATR_GATE_PCT   =  75     # suppress entries when ATR percentile above this


class EnsembleStrategy:
    """
    Drop-in replacement for StrategyEngine.
    Expects df already enriched by indicators_ensemble.enrich_ensemble().
    """

    def __init__(self, cfg=None):
        self.cfg = cfg

    def evaluate(self, df: pd.DataFrame) -> str:
        if len(df) < 200:
            return "hold"

        row  = df.iloc[-1]
        prev = df.iloc[-2]

        # ── Volatility gate ──────────────────────────────────────────────
        atr_pct = row.get("atr_percentile", 0)
        if pd.isna(atr_pct) or atr_pct > ATR_GATE_PCT:
            return "hold"   # choppy regime — stand aside

        scores = {}

        # ── 1. Trend signal ──────────────────────────────────────────────
        # EMA stack: 8 > 21 > 55 = full bull; reverse = full bear
        ema8  = row.get("ema_fast")
        ema21 = row.get("ema_slow")
        ema55 = row.get("ema_55")
        trend_score = 0.0
        if not any(pd.isna(v) for v in [ema8, ema21, ema55]):
            if ema8 > ema21:   trend_score += 0.5
            if ema21 > ema55:  trend_score += 0.5
            if ema8 < ema21:   trend_score -= 0.5
            if ema21 < ema55:  trend_score -= 0.5
        # Require price above/below ema_200 for confirmation
        ema200 = row.get("ema_200")
        close  = row.get("close")
        if not pd.isna(ema200):
            if close > ema200: trend_score = max(trend_score,  0.0)
            else:              trend_score = min(trend_score,  0.0)
        scores["trend"] = max(-1.0, min(1.0, trend_score))

        # ── 2. Momentum signal ───────────────────────────────────────────
        # All three timeframes agree → strong signal; mixed → muted
        mom1 = row.get("mom_1m", math.nan)
        mom3 = row.get("mom_3m", math.nan)
        mom6 = row.get("mom_6m", math.nan)
        mom_score = 0.0
        valid = 0
        for m in [mom1, mom3, mom6]:
            if not pd.isna(m):
                mom_score += (1.0 if m > 0 else -1.0)
                valid += 1
        scores["momentum"] = (mom_score / valid) if valid else 0.0

        # ── 3. Mean reversion signal ─────────────────────────────────────
        z = row.get("z_score_50", math.nan)
        bb_upper = row.get("bb_upper", math.nan)
        bb_lower = row.get("bb_lower", math.nan)
        mr_score = 0.0
        if not pd.isna(z):
            # Price stretched too far → expect reversion
            if z > 2.0:   mr_score = -1.0   # overbought, lean short
            elif z > 1.0: mr_score = -0.5
            elif z < -2.0: mr_score =  1.0  # oversold, lean long
            elif z < -1.0: mr_score =  0.5
        # Reinforce with BB position
        if not any(pd.isna(v) for v in [close, bb_upper, bb_lower]):
            bb_range = bb_upper - bb_lower
            if bb_range > 0:
                bb_pos = (close - bb_lower) / bb_range  # 0=lower band, 1=upper band
                if bb_pos > 0.95:  mr_score -= 0.3
                elif bb_pos < 0.05: mr_score += 0.3
        scores["mean_rev"] = max(-1.0, min(1.0, mr_score))

        # ── 4. Stat arb signal ───────────────────────────────────────────
        # Return skew over recent 30 bars: positive skew = bullish tail risk
        returns = df["close"].pct_change().dropna()
        sa_score = 0.0
        if len(returns) >= 30:
            recent = returns.iloc[-30:]
            mean_r = recent.mean()
            std_r  = recent.std()
            if std_r > 0:
                skew = ((recent - mean_r) ** 3).mean() / (std_r ** 3)
                sa_score = max(-1.0, min(1.0, skew * 0.5))
        scores["stat_arb"] = sa_score

        # ── 5. Volatility regime signal ──────────────────────────────────
        # ATR contracting from high = momentum building → follow trend
        # ATR expanding rapidly = regime change, reduce confidence
        atr_now  = row.get("atr_pct", math.nan)
        atr_prev = prev.get("atr_pct", math.nan) if len(df) > 1 else math.nan
        vol_score = 0.0
        if not any(pd.isna(v) for v in [atr_now, atr_prev]) and atr_prev > 0:
            atr_change = (atr_now - atr_prev) / atr_prev
            if atr_change < -0.05:   vol_score =  0.5   # ATR contracting, momentum building
            elif atr_change > 0.10:  vol_score = -0.5   # ATR spiking, avoid
        scores["volatility"] = vol_score

        # ── Weighted combination ─────────────────────────────────────────
        final_score = sum(scores[k] * WEIGHTS[k] for k in WEIGHTS)

        if final_score > BUY_THRESHOLD:
            return "buy"
        elif final_score < SELL_THRESHOLD:
            return "sell"
        return "hold"
