"""
OutcomeTracker — daemon thread that reads closed trades from journal and
blends live Sharpe contributions into leaderboard fitness scores.

Started by launcher.py as a daemon thread inside the bot process.
"""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

LEADERBOARD_PATH = Path("data/walk_forward_leaderboard.csv")
POLL_INTERVAL_SECONDS = 300  # 5 minutes


class OutcomeTracker:
    def __init__(
        self,
        leaderboard_path: Path = LEADERBOARD_PATH,
        poll_interval: float = POLL_INTERVAL_SECONDS,
    ) -> None:
        self.leaderboard_path = leaderboard_path
        self.poll_interval = poll_interval
        self._last_poll_ts: float = 0.0
        self._live_fitness: dict[str, float] = {}  # genome_id → EWMA live sharpe

    def run(self) -> None:
        """Daemon loop — call in a daemon thread."""
        log.info("OutcomeTracker started (poll every %.0fs)", self.poll_interval)
        while True:
            try:
                self._tick()
            except Exception as exc:
                log.error("OutcomeTracker error: %s", exc)
            time.sleep(self.poll_interval)

    def _tick(self) -> None:
        from app.journal import get_closed_since
        trades = get_closed_since(self._last_poll_ts)
        if not trades:
            return
        self._last_poll_ts = time.time()
        self._process_trades(trades)

    def _process_trades(self, trades: list[dict]) -> None:
        """Group trades by genome_id, compute live Sharpe, blend into leaderboard."""
        by_genome: dict[str, list[float]] = defaultdict(list)
        for t in trades:
            gid = t.get("genome_id")
            if gid:
                by_genome[gid].append(float(t.get("pnl", 0.0)))

        if not self.leaderboard_path.exists():
            return

        try:
            board = pd.read_csv(self.leaderboard_path)
        except Exception as exc:
            log.error("Could not read leaderboard: %s", exc)
            return

        if board.empty or "genome_id" not in board.columns:
            return

        changed = False
        for gid, pnl_list in by_genome.items():
            if len(pnl_list) < 3:
                continue  # insufficient sample for Sharpe

            s = pd.Series(pnl_list)
            if s.std(ddof=1) == 0:
                continue
            live_sharpe = float(s.mean() / s.std(ddof=1) * (len(s) ** 0.5))

            # EWMA: blend into running live fitness
            prior = self._live_fitness.get(gid, 0.0)
            self._live_fitness[gid] = 0.7 * prior + 0.3 * live_sharpe

            # Find matching rows in leaderboard
            mask = board["genome_id"] == gid
            if not mask.any():
                continue

            backtest_scores = board.loc[mask, "avg_score"].values
            blended = 0.7 * backtest_scores + 0.3 * (self._live_fitness[gid] * 35)
            board.loc[mask, "avg_score"] = np.round(blended, 4)
            changed = True
            log.info(
                "genome %s: live_sharpe=%.3f blended_score=%s",
                gid, live_sharpe, blended.tolist(),
            )

        if not changed:
            return

        tmp = self.leaderboard_path.with_suffix(".csv.tmp")
        try:
            board.to_csv(tmp, index=False)
            os.replace(tmp, self.leaderboard_path)
        except Exception as exc:
            log.error("OutcomeTracker leaderboard write failed: %s", exc)
