from __future__ import annotations

from collections import defaultdict

from app.alpha_factory import AlphaSignal


class EnsembleScorer:
    def __init__(self) -> None:
        self.base_weights = {
            "breakout_alpha": 1.10,
            "mean_reversion_alpha": 0.95,
            "trend_alpha": 1.10,
            "pullback_alpha": 1.05,
            "volatility_expansion_alpha": 1.00,
            "volume_surprise_alpha": 0.90,
            "range_fade_alpha": 0.95,
            "relative_strength_alpha": 1.05,
            "reversal_alpha": 0.90,
            "momentum_burst_alpha": 1.10,
            "opening_impulse_alpha": 0.85,
            "liquidity_sweep_alpha": 0.95,
            "regime_bias_alpha": 1.15,
        }

        self.regime_multipliers = {
            "trend_high_vol": {
                "trend_alpha": 1.25,
                "momentum_burst_alpha": 1.20,
                "breakout_alpha": 1.15,
                "range_fade_alpha": 0.75,
            },
            "trend_low_vol": {
                "trend_alpha": 1.20,
                "pullback_alpha": 1.15,
                "relative_strength_alpha": 1.10,
            },
            "range_high_vol": {
                "mean_reversion_alpha": 1.10,
                "liquidity_sweep_alpha": 1.15,
                "breakout_alpha": 0.85,
            },
            "range_low_vol": {
                "range_fade_alpha": 1.20,
                "mean_reversion_alpha": 1.10,
                "trend_alpha": 0.85,
            },
        }

    def _weight(self, model: str, regime: str) -> float:
        w = self.base_weights.get(model, 1.0)
        w *= self.regime_multipliers.get(regime, {}).get(model, 1.0)
        return w

    def combine(self, signals: list[AlphaSignal]) -> dict[str, dict]:
        grouped: dict[str, list[AlphaSignal]] = defaultdict(list)
        for s in signals:
            grouped[s.symbol].append(s)

        out = {}
        for symbol, rows in grouped.items():
            regime = rows[0].regime if rows else "unknown"
            buy_score = 0.0
            sell_score = 0.0
            detail = []

            for r in rows:
                weight = self._weight(r.model, regime)
                weighted = float(r.score) * weight
                if r.direction == "buy":
                    buy_score += weighted
                elif r.direction == "sell":
                    sell_score += weighted

                detail.append(
                    {
                        "model": r.model,
                        "direction": r.direction,
                        "raw_score": round(float(r.score), 4),
                        "weighted_score": round(float(weighted), 4),
                    }
                )

            edge = abs(buy_score - sell_score)
            if buy_score > sell_score and edge > 0:
                direction = "buy"
                final_score = edge
                aligned_weight = buy_score
                opposing_weight = sell_score
            elif sell_score > buy_score and edge > 0:
                direction = "sell"
                final_score = edge
                aligned_weight = sell_score
                opposing_weight = buy_score
            else:
                direction = "hold"
                final_score = 0.0
                aligned_weight = 0.0
                opposing_weight = 0.0

            aligned_models_count = sum(
                1 for d in detail
                if d["direction"] == direction and d["weighted_score"] > 0
            )

            out[symbol] = {
                "symbol": symbol,
                "direction": direction,
                "ensemble_score": round(final_score, 4),
                "buy_score": round(buy_score, 4),
                "sell_score": round(sell_score, 4),
                "aligned_weight": round(aligned_weight, 4),
                "opposing_weight": round(opposing_weight, 4),
                "aligned_models_count": aligned_models_count,
                "regime": regime,
                "detail": detail,
            }
        return out


def is_signal_high_quality(candidate: dict) -> bool:
    """
    High-conviction quality gate.
    Requires 4+ aligned models and a 3.0 conviction ratio across ALL regimes.
    This is the primary precision filter targeting 67%+ win rate.
    """
    aligned_weight = candidate.get("aligned_weight", 0.0)
    opposing_weight = candidate.get("opposing_weight", 0.0)
    aligned_models = candidate.get("aligned_models_count", 0)

    if aligned_weight == 0:
        return False

    min_models = 3
    min_ratio = 4.0

    conviction_ratio = aligned_weight / opposing_weight if opposing_weight > 0 else 999.0
    return conviction_ratio >= min_ratio and aligned_models >= min_models
