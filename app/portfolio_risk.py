from __future__ import annotations

import pandas as pd


class PortfolioRiskManager:
    def __init__(self, cfg):
        self.cfg = cfg

    def _current_portfolio_risk_pct(self, open_positions_count: int) -> float:
        quote_risk = float(getattr(self.cfg, "quote_risk_per_trade", 0))
        starting_balance = float(getattr(self.cfg, "starting_balance", 1) or 1)
        return (open_positions_count * quote_risk) / starting_balance

    def _estimate_symbol_allocation_pct(self) -> float:
        quote_risk = float(getattr(self.cfg, "quote_risk_per_trade", 0))
        starting_balance = float(getattr(self.cfg, "starting_balance", 1) or 1)
        return quote_risk / starting_balance

    def _correlated_count(self, symbol: str, latest_frames: dict[str, pd.DataFrame], open_symbols: list[str], threshold: float = 0.8) -> int:
        if symbol not in latest_frames:
            return 0
        s1 = latest_frames[symbol]["close"].pct_change().dropna()
        count = 0
        for other in open_symbols:
            if other == symbol or other not in latest_frames:
                continue
            s2 = latest_frames[other]["close"].pct_change().dropna()
            joined = pd.concat([s1, s2], axis=1).dropna()
            if len(joined) < 20:
                continue
            corr = joined.iloc[:, 0].corr(joined.iloc[:, 1])
            if pd.notna(corr) and abs(float(corr)) >= threshold:
                count += 1
        return count

    def allow_entry(self, symbol: str, open_positions: dict, latest_frames: dict[str, pd.DataFrame]) -> tuple[bool, str]:
        max_total_risk_pct = float(getattr(self.cfg, "max_total_risk_pct", 0.30))
        max_symbol_allocation_pct = float(getattr(self.cfg, "max_symbol_allocation_pct", 0.15))
        max_correlated_positions = int(getattr(self.cfg, "max_correlated_positions", 2))

        total_risk = self._current_portfolio_risk_pct(len(open_positions))
        if total_risk + self._estimate_symbol_allocation_pct() > max_total_risk_pct:
            return False, "max_total_account_risk"

        if self._estimate_symbol_allocation_pct() > max_symbol_allocation_pct:
            return False, "max_symbol_allocation"

        correlated = self._correlated_count(symbol, latest_frames, list(open_positions.keys()))
        if correlated >= max_correlated_positions:
            return False, "max_correlated_exposure"

        return True, "ok"
