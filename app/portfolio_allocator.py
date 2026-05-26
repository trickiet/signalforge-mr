from __future__ import annotations

import math
import pandas as pd


class PortfolioAllocator:
    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def _corr_penalty(self, symbol: str, open_symbols: list[str], frames: dict[str, pd.DataFrame], threshold: float = 0.8) -> float:
        if symbol not in frames or not open_symbols:
            return 1.0
        s1 = frames[symbol]["close"].pct_change().dropna()
        correlated = 0
        for other in open_symbols:
            if other == symbol or other not in frames:
                continue
            s2 = frames[other]["close"].pct_change().dropna()
            joined = pd.concat([s1, s2], axis=1).dropna()
            if len(joined) < 20:
                continue
            corr = joined.iloc[:, 0].corr(joined.iloc[:, 1])
            if pd.notna(corr) and abs(float(corr)) >= threshold:
                correlated += 1
        return max(0.45, 1.0 - correlated * 0.18)

    def _vol_penalty(self, df: pd.DataFrame) -> float:
        if "close" not in df or len(df) < 20:
            return 1.0
        vol = float(df["close"].pct_change().tail(20).std() or 0.0)
        if vol <= 0:
            return 1.0
        return max(0.55, min(1.15, 0.012 / vol))

    def allocate(
        self,
        candidates: list[dict],
        available_equity: float,
        open_positions_count: int,
        latest_frames: dict[str, pd.DataFrame] | None = None,
        open_symbols: list[str] | None = None,
    ) -> list[dict]:
        latest_frames = latest_frames or {}
        open_symbols = open_symbols or []

        max_positions = max(1, int(getattr(self.cfg, "max_open_positions", 5)))
        remaining_slots = max(0, max_positions - open_positions_count)
        if remaining_slots == 0:
            return []

        base_quote = float(getattr(self.cfg, "quote_risk_per_trade", 100))
        max_total_risk_pct = float(getattr(self.cfg, "max_total_risk_pct", 0.30))
        max_total_quote = available_equity * max_total_risk_pct
        remaining_quote = max_total_quote - (open_positions_count * base_quote)
        if remaining_quote <= 0:
            return []

        from app.ensemble_scorer import is_signal_high_quality

        min_score = float(getattr(self.cfg, "min_alpha_score_to_trade", 0.35))
        max_score = float(getattr(self.cfg, "max_alpha_score_to_trade", float("inf")))
        filtered = [
            c for c in candidates
            if (
                c.get("direction") in {"buy", "sell"}
                and min_score <= float(c.get("ensemble_score", 0)) <= max_score
                and is_signal_high_quality(c)
            )
        ]
        filtered.sort(key=lambda x: float(x.get("ensemble_score", 0)), reverse=True)
        filtered = filtered[:remaining_slots]

        if not filtered:
            return []

        weighted_candidates = []
        total_strength = 0.0
        for c in filtered:
            symbol = c["symbol"]
            strength = float(c["ensemble_score"])
            corr_penalty = self._corr_penalty(symbol, open_symbols, latest_frames)
            vol_penalty = self._vol_penalty(latest_frames.get(symbol, pd.DataFrame())) if symbol in latest_frames else 1.0
            adjusted_strength = max(0.0001, strength * corr_penalty * vol_penalty)
            x = c.copy()
            x["corr_penalty"] = round(corr_penalty, 4)
            x["vol_penalty"] = round(vol_penalty, 4)
            x["adjusted_strength"] = round(adjusted_strength, 4)
            weighted_candidates.append(x)
            total_strength += adjusted_strength

        allocations = []
        for c in weighted_candidates:
            frac = max(0.0001, c["adjusted_strength"]) / max(total_strength, 0.0001)
            allocated_quote = min(base_quote * 1.5, max(base_quote * 0.5, remaining_quote * frac))
            x = c.copy()
            x["allocated_quote_risk"] = round(allocated_quote, 4)
            allocations.append(x)

        return allocations
