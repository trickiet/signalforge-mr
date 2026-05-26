"""
EvolutionLab — nightly genetic algorithm that evolves AgentGenome parameter sets.

Run directly:
    python -m app.evolution_lab

Writes top performers to data/walk_forward_leaderboard.csv.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import multiprocessing
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from app.audit import log_event
from app.genome_id import stable_genome_id
from app.self_learning_engine import AgentGenome

logging.basicConfig(level=logging.INFO, format="%(asctime)s [EvolutionLab] %(message)s")
log = logging.getLogger(__name__)

LEADERBOARD_PATH = Path("data/walk_forward_leaderboard.csv")
CONFIG_PATH = Path("config.json")

# ──────────────────────────────────────────────
# Genome param ranges (used for mutation clamping)
# ──────────────────────────────────────────────
PARAM_RANGES: dict[str, tuple] = {
    "ema_fast":           (5, 18, int),
    "ema_slow":           (15, 72, int),
    "rsi_length":         (10, 18, int),          # narrowed: 7-21 too wide, invites overfit
    "bb_length":          (10, 30, int),
    "bb_stddev":          (1.5, 2.5, float),      # narrowed: extreme stddev values overfit quiet periods
    "stop_loss_pct":      (0.004, 0.05, float),
    "take_profit_pct":    (0.015, 0.08, float),   # min raised: 0.8% TP caused inverted R:R
    "trailing_stop_pct":  (0.03, 0.20, float),    # narrowed: near-zero trailing acts like no trailing (noise)
    "min_volume_usd":     (10_000.0, 500_000.0, float),
    "long_rsi_cap":       (55.0, 80.0, float),
    "short_rsi_floor":    (20.0, 45.0, float),
    "obv_ma_length":      (8, 20, int),           # narrowed: extreme lengths dilute OBV signal
    "rvol_threshold":     (1.2, 3.0, float),
    "vwap_band_mult":     (0.5, 2.0, float),
    "vol_exhaustion_mult": (2.0, 5.0, float),
    "effort_result_ratio": (2.0, 6.0, float),
    "atr_length":          (7, 21, int),
    "atr_stop_mult":       (0.8, 2.0, float),     # narrowed: <0.8 stops too tight, >2.0 wrecks R:R
    "atr_tp_mult":         (1.5, 5.0, float),
    "rsi_oversold":        (20.0, 45.0, float),
    "rsi_overbought":      (55.0, 80.0, float),
    "mr_tp_mult":          (0.8, 3.0, float),
    "mr_sl_mult":          (0.3, 1.2, float),
}
STRATEGY_TYPES = ["ema_rsi_bb", "volume", "mean_reversion"]


def init_population(size: int = 60) -> list[AgentGenome]:
    """Seed population: 1/3 each of ema_rsi_bb, volume, mean_reversion."""
    pop = []
    third = size // 3
    for i in range(size):
        if i < third:
            st = "ema_rsi_bb"
        elif i < third * 2:
            st = "volume"
        else:
            st = "mean_reversion"
        pop.append(_random_genome(strategy_type=st))
    return pop


def _random_genome(strategy_type: str | None = None) -> AgentGenome:
    st = strategy_type or random.choice(STRATEGY_TYPES)
    ema_fast = random.randint(5, 18)
    ema_slow = random.randint(15, 72)
    while ema_fast >= ema_slow:
        ema_fast = random.randint(5, 18)
        ema_slow = random.randint(15, 72)
    return AgentGenome(
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        rsi_length=random.randint(10, 18),
        bb_length=random.randint(10, 30),
        bb_stddev=round(random.uniform(1.5, 2.5), 2),
        stop_loss_pct=round(random.uniform(0.004, 0.05), 4),
        take_profit_pct=round(random.uniform(0.015, 0.08), 4),
        trailing_stop_pct=round(random.uniform(0.03, 0.20), 4),
        min_volume_usd=round(random.uniform(10_000, 500_000), 0),
        long_rsi_cap=round(random.uniform(55.0, 80.0), 1),
        short_rsi_floor=round(random.uniform(20.0, 45.0), 1),
        obv_ma_length=random.randint(8, 20),
        rvol_threshold=round(random.uniform(1.2, 3.0), 2),
        vwap_band_mult=round(random.uniform(0.5, 2.0), 2),
        vol_exhaustion_mult=round(random.uniform(2.0, 5.0), 2),
        effort_result_ratio=round(random.uniform(2.0, 6.0), 2),
        strategy_type=st,
        atr_length=random.choice([7, 10, 14, 21]),
        atr_stop_mult=round(random.uniform(0.8, 2.0), 2),
        atr_tp_mult=round(random.uniform(1.5, 5.0), 2),
        rsi_oversold=round(random.uniform(20.0, 45.0), 1),
        rsi_overbought=round(random.uniform(55.0, 80.0), 1),
        mr_sl_mult=(mr_sl := round(random.uniform(0.3, 1.2), 2)),
        mr_tp_mult=round(random.uniform(mr_sl * 1.5, max(mr_sl * 3.0, 0.9)), 2),  # R:R >= 1.5 at init
    )


def tournament_select(
    population: list[tuple[AgentGenome, float]], k: int = 4
) -> tuple[AgentGenome, float]:
    """Pick k random contestants; return the one with highest fitness."""
    contestants = random.sample(population, min(k, len(population)))
    return max(contestants, key=lambda x: x[1])


def crossover(
    parent_a: tuple[AgentGenome, float],
    parent_b: tuple[AgentGenome, float],
) -> AgentGenome:
    """Uniform crossover. strategy_type inherits from higher-fitness parent."""
    ga, fa = parent_a
    gb, fb = parent_b
    higher = ga if fa >= fb else gb
    da = dataclasses.asdict(ga)
    db = dataclasses.asdict(gb)
    child_params = {}
    for field in PARAM_RANGES:
        child_params[field] = da[field] if random.random() < 0.5 else db[field]
    child_params["strategy_type"] = higher.strategy_type
    # Enforce ema constraint that may be violated by mixing parents
    if child_params["ema_fast"] >= child_params["ema_slow"]:
        child_params["ema_fast"] = max(5, min(18, child_params["ema_slow"] - random.randint(3, 10)))
    return AgentGenome(**child_params)


def mutate(genome: AgentGenome, mutation_rate: float = 0.15) -> AgentGenome:
    """
    Gaussian mutation per numerical param (p=mutation_rate each).
    strategy_type flips with p=0.10.
    ema_fast < ema_slow constraint enforced after mutation.
    """
    d = dataclasses.asdict(genome)
    for field, (lo, hi, typ) in PARAM_RANGES.items():
        if random.random() < mutation_rate:
            sigma = (hi - lo) * 0.15
            val = d[field] + random.gauss(0, sigma)
            val = max(lo, min(hi, val))
            d[field] = typ(round(val, 4) if typ is float else round(val))
    # Enforce ema constraint
    if d["ema_fast"] >= d["ema_slow"]:
        d["ema_fast"] = max(5, d["ema_slow"] - random.randint(3, 10))
        d["ema_fast"] = max(5, min(18, d["ema_fast"]))
    # strategy_type mutation
    if random.random() < 0.10:
        d["strategy_type"] = random.choice(STRATEGY_TYPES)
    return AgentGenome(**d)


# ──────────────────────────────────────────────
# Parallel evaluation worker (module-level for pickling)
# ──────────────────────────────────────────────
def _eval_genome(args: tuple) -> dict:
    """
    Evaluate one genome on all symbols' in-sample data.
    Returns {'genome': AgentGenome, 'fitness': float, 'results': list[dict]}.
    Optional 5th/6th arg: min_regime_trades, min_all_trades (for OOS with shorter window).
    """
    genome, ohlcv_by_symbol, cfg_dict, insample_bars = args[:4]
    min_regime_trades: int = args[4] if len(args) > 4 else 10
    min_all_trades: int = args[5] if len(args) > 5 else 3

    import types as _types
    import pandas as _pd
    import numpy as _np
    from app.backtest_engine import BacktestEngine
    from app.indicators import enrich
    from app.regime_utils import add_regime_columns
    from app.self_learning_engine import AdaptiveStrategyEngine
    from app.volume_strategy import VolumeStrategy

    cfg = _types.SimpleNamespace(**cfg_dict)
    all_scores: list[float] = []
    per_symbol_regime_results: list[dict] = []

    for symbol, df_full in ohlcv_by_symbol.items():
        df_in = df_full.iloc[:insample_bars].copy()
        if len(df_in) < 200:
            continue

        df_enriched = enrich(
            df_in,
            genome.ema_fast,
            genome.ema_slow,
            genome.rsi_length,
            genome.bb_length,
            genome.bb_stddev,
        )

        try:
            regime_df = add_regime_columns(df_enriched.copy())
        except Exception:
            regime_df = _pd.DataFrame()

        # Overlay genome's evolved risk params onto cfg for the backtest
        genome_cfg = _types.SimpleNamespace(**{**cfg_dict, **{
            "ema_fast": genome.ema_fast,
            "ema_slow": genome.ema_slow,
            "rsi_length": genome.rsi_length,
            "bb_length": genome.bb_length,
            "bb_stddev": genome.bb_stddev,
            "stop_loss_pct": genome.stop_loss_pct,
            "take_profit_pct": genome.take_profit_pct,
            "trailing_stop_pct": genome.trailing_stop_pct,
            "atr_stop_mult": genome.atr_stop_mult,
            "atr_tp_mult": genome.atr_tp_mult,
            "mr_tp_mult": genome.mr_tp_mult,
            "mr_sl_mult": genome.mr_sl_mult,
            "strategy_type_hint": genome.strategy_type,
        }})

        if genome.strategy_type == "volume":
            strategy = VolumeStrategy(genome)
            df_enriched = strategy.prepare(df_enriched)
        elif genome.strategy_type == "mean_reversion":
            from app.mean_reversion import MeanReversionStrategy as _MR
            strategy = _MR(genome)
            df_enriched = strategy.prepare(df_enriched)
        else:
            strategy = AdaptiveStrategyEngine(genome_cfg, genome)

        try:
            engine = BacktestEngine(df_enriched, strategy, genome_cfg)
            trades, final_balance = engine.run()
        except Exception:
            continue

        if not trades:
            continue

        # Build regime lookup: entry_time str → regime str
        regime_lookup: dict[str, str] = {}
        if not regime_df.empty and "regime" in regime_df.columns and "timestamp" in regime_df.columns:
            for _, rrow in regime_df.iterrows():
                regime_lookup[str(rrow["timestamp"])] = str(rrow.get("regime", "all"))

        trades_by_regime: dict[str, list] = defaultdict(list)
        for t in trades:
            r = regime_lookup.get(str(t.entry_time), "all")
            trades_by_regime[r].append(t)
        trades_by_regime["all"] = list(trades)

        for regime, regime_trades in trades_by_regime.items():
            min_count = min_regime_trades if regime != "all" else min_all_trades
            if len(regime_trades) < min_count:
                continue
            pnl_s = _pd.Series([t.pnl for t in regime_trades])
            std = float(pnl_s.std(ddof=1)) if len(pnl_s) >= 2 else 0.0
            if std < 1e-8:
                # std ≈ 0 means all trades had identical PnL (e.g. all stopped out at the same
                # fixed amount). This is a real edge case with fixed-pct stop/TP params.
                # Use win_rate as a weak proxy rather than discarding the genome entirely.
                # A genome that wins 100% of the time deserves a small positive Sharpe signal;
                # one that loses 100% of the time deserves a small negative one.
                n_wins = sum(1 for p in pnl_s if p > 0)
                win_rate = n_wins / len(pnl_s) if len(pnl_s) > 0 else 0.0
                sharpe = (win_rate - 0.5) * 2.0  # maps [0,1] WR → [-1, +1]
            else:
                # Cap raised to 50 — mean_reversion in quiet markets can produce
                # Sharpe >> 10 legitimately; 10 made all good genomes look identical.
                sharpe = float(_np.clip(pnl_s.mean() / std * (len(pnl_s) ** 0.5), -50.0, 50.0))
            ret = (float(pnl_s.sum()) / float(cfg.starting_balance)) * 100
            n_wins = sum(1 for p in pnl_s if p > 0)
            win_rate = n_wins / len(pnl_s) if len(pnl_s) > 0 else 0.0
            wr_bonus = max(0.0, win_rate - 0.5) * 80.0

            # Drawdown penalty: multiplier that shrinks score for high-DD genomes.
            # A genome with 10% max DD is penalised 10%; 30% DD → 30% penalty; floor at 0.5×.
            running = 0.0
            peak = 0.0
            max_dd = 0.0
            for t in regime_trades:
                running += t.pnl
                if running > peak:
                    peak = running
                dd = (peak - running) / max(abs(peak), 1e-8)
                if dd > max_dd:
                    max_dd = dd
            dd_penalty = max(0.5, 1.0 - max_dd)

            score = (25.0 * sharpe + 1.2 * ret + wr_bonus) * dd_penalty
            per_symbol_regime_results.append(
                {"symbol": symbol, "regime": regime, "score": score, "sharpe": sharpe, "return_pct": ret}
            )
            all_scores.append(score)

    fitness = float(_np.mean(all_scores)) if all_scores else 0.0
    return {"genome": genome, "fitness": fitness, "results": per_symbol_regime_results}


# ──────────────────────────────────────────────
# Leaderboard I/O
# ──────────────────────────────────────────────
def _genome_id(genome: AgentGenome) -> str:
    return stable_genome_id(genome)


def _load_leaderboard() -> pd.DataFrame:
    if LEADERBOARD_PATH.exists():
        try:
            return pd.read_csv(LEADERBOARD_PATH)
        except Exception:
            pass
    return pd.DataFrame()


def _write_leaderboard(df: pd.DataFrame) -> None:
    tmp = LEADERBOARD_PATH.with_suffix(".csv.tmp")
    LEADERBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp, index=False)
    os.replace(tmp, LEADERBOARD_PATH)


LEADERBOARD_SCHEMA_VERSION = 2  # Increment when metric logic changes; gates reject v<2 rows.


def _archive_leaderboard() -> None:
    """Archive leaderboard only if it contains no current-schema rows.
    If it already has v2 rows, _update_leaderboard will accumulate on top of them.
    """
    if not LEADERBOARD_PATH.exists():
        return
    try:
        df = pd.read_csv(LEADERBOARD_PATH)
        if "metric_schema_version" in df.columns:
            current = df[df["metric_schema_version"] == LEADERBOARD_SCHEMA_VERSION]
            if not current.empty:
                return  # has current-schema rows — keep them, let _update_leaderboard accumulate
    except Exception:
        pass
    import time as _time
    ts = _time.strftime("%Y%m%d_%H%M%S")
    archive = LEADERBOARD_PATH.parent / f"leaderboard_legacy_{ts}.csv"
    LEADERBOARD_PATH.rename(archive)
    log.info("Leaderboard archived (all-legacy rows) → %s", archive)


def _load_leaderboard() -> pd.DataFrame:
    """Load leaderboard, filtering out rows from older metric schemas."""
    if not LEADERBOARD_PATH.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(LEADERBOARD_PATH)
        if df.empty:
            return df
        # Only keep rows generated under the current metric schema.
        if "metric_schema_version" in df.columns:
            df = df[df["metric_schema_version"] == LEADERBOARD_SCHEMA_VERSION]
        else:
            # No schema column → all rows are legacy; treat as empty.
            return pd.DataFrame()
        return df.reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _update_leaderboard(eval_results: list[dict], avg_oos: dict[str, float]) -> None:
    """
    Promote genomes that pass rolling OOS Sharpe >= 0.1.
    avg_oos: {genome_id: avg_sharpe_across_folds} — pre-computed by _eval_rolling_oos().
    Keeps top 3 per (symbol, regime) slot.
    Enforces 40% hard diversity cap per strategy_type.
    Only rows tagged metric_schema_version=2 (current) are kept/compared.
    """
    if avg_oos:
        top_oos = sorted(avg_oos.values(), reverse=True)[:5]
        log.info("Rolling OOS Sharpe — top 5 avg: %s", [round(v, 3) for v in top_oos])
    else:
        log.warning("Rolling OOS eval returned no results for any genome — all had 0 trades")

    new_rows = []
    for ev in eval_results:
        genome = ev["genome"]
        oos_s = avg_oos.get(_genome_id(genome), 0.0)
        if oos_s < 0.1:  # 10-day OOS windows rarely sustain higher Sharpe.
            continue
        # Require minimum 1.5x R:R — prevents negative-expectancy genomes from entering.
        # Mean_reversion uses mr_tp_mult/mr_sl_mult; other strategies use atr_tp_mult/atr_stop_mult.
        if genome.strategy_type == "mean_reversion":
            rr = genome.mr_tp_mult / max(genome.mr_sl_mult, 0.001)
        else:
            rr = genome.atr_tp_mult / max(genome.atr_stop_mult, 0.001)
        if rr < 1.5:
            continue
        for r in ev["results"]:
            row = dataclasses.asdict(genome)
            row.update(
                symbol=r["symbol"],
                regime=r["regime"],
                avg_score=round(r["score"], 4),
                avg_sharpe=round(oos_s, 4),
                in_sample_sharpe=round(r["sharpe"], 4),
                oos_sharpe=round(oos_s, 4),
                avg_return_pct=round(r["return_pct"], 4),
                genome_id=_genome_id(genome),
                metric_schema_version=LEADERBOARD_SCHEMA_VERSION,
            )
            new_rows.append(row)

    if not new_rows:
        log.warning("No genomes passed OOS Sharpe threshold — leaderboard unchanged.")
        return

    new_df = pd.DataFrame(new_rows)
    # _load_leaderboard() already filters to schema_version == current
    existing = _load_leaderboard()
    combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df

    # Keep top 3 per (symbol, regime) slot by avg_score
    combined = (
        combined.sort_values("avg_score", ascending=False)
        .groupby(["symbol", "regime"], group_keys=False)
        .head(3)
        .reset_index(drop=True)
    )

    # Hard diversity cap: no strategy_type may hold more than 40% of leaderboard.
    # Computed as a fixed fraction, not dependent on current row count (prevents
    # inflated n_total from old rows making the cap permissive).
    max_per_type = max(int(len(combined) * 0.40), len(STRATEGY_TYPES))
    combined = (
        combined.sort_values("avg_score", ascending=False)
        .groupby("strategy_type", group_keys=False)
        .head(max_per_type)
        .sort_values("avg_score", ascending=False)
        .reset_index(drop=True)
    )

    _write_leaderboard(combined)
    log.info(
        "Leaderboard updated: %d rows across %d (symbol, regime) slots.",
        len(combined),
        combined.groupby(["symbol", "regime"]).ngroups,
    )


# ──────────────────────────────────────────────
# Main GA loop
# ──────────────────────────────────────────────
def _eval_rolling_oos(
    population: list[AgentGenome],
    ohlcv_by_symbol: dict,
    cfg_dict: dict,
    insample_bars: int,
    fold_bars: int,
    n_folds: int,
    workers: int,
) -> dict[str, float]:
    """
    Evaluate each genome across n_folds non-overlapping OOS windows starting at insample_bars.
    Returns {genome_id: avg_oos_sharpe} over folds that produced trades.
    Requires ≥2 folds with trades before averaging — prevents lucky single-fold flukes.
    """
    fold_sharpes_by_gid: dict[str, list[float]] = {}

    for fold_idx in range(n_folds):
        fold_start = insample_bars + fold_idx * fold_bars
        fold_end = fold_start + fold_bars
        oos_slice = {
            sym: df.iloc[fold_start:fold_end].reset_index(drop=True)
            for sym, df in ohlcv_by_symbol.items()
            if len(df) >= fold_end
        }
        if not oos_slice:
            log.warning("Rolling OOS fold %d/%d: insufficient data — skipping", fold_idx + 1, n_folds)
            continue

        # min_regime_trades=3 for OOS: 10-day windows rarely produce 10 per-regime trades.
        # min_all_trades=3 so the "all" bucket (used below) only needs 3 trades to score.
        fold_args = [(g, oos_slice, cfg_dict, fold_bars, 3, 3) for g in population]
        with multiprocessing.Pool(workers) as pool:
            fold_results = pool.map(_eval_genome, fold_args)

        fold_sharpes: dict[str, float] = {}
        for r in fold_results:
            gid = _genome_id(r["genome"])
            # Use only the "all" regime for OOS fold Sharpe — it's the aggregate of all
            # per-regime trades, avoids double-counting, and is always populated when
            # min_all_trades is met. Per-regime buckets in 10-day OOS windows rarely
            # accumulate enough trades to be statistically meaningful.
            item_sharpes = [
                item["sharpe"] for item in r.get("results", [])
                if item.get("sharpe") is not None and item.get("regime") == "all"
            ]
            if item_sharpes:
                fold_sharpes[gid] = float(np.mean(item_sharpes))

        top5 = sorted(fold_sharpes.values(), reverse=True)[:5]
        log.info(
            "OOS fold %d/%d: %d genomes traded — top 5 Sharpe: %s",
            fold_idx + 1, n_folds, len(fold_sharpes), [round(v, 3) for v in top5],
        )
        for gid, sharpe in fold_sharpes.items():
            fold_sharpes_by_gid.setdefault(gid, []).append(sharpe)

    avg_oos: dict[str, float] = {
        gid: float(np.mean(sharpes))
        for gid, sharpes in fold_sharpes_by_gid.items()
        if len(sharpes) >= 2  # must trade in ≥2 folds — no single-fold flukes
    }
    log.info(
        "Rolling OOS complete: %d genomes traded in >=2 folds; avg Sharpe >=0.1: %d",
        len(avg_oos),
        sum(1 for v in avg_oos.values() if v >= 0.1),
    )

    # Diagnostic: log per-fold breakdown for top 10 genomes by avg OOS Sharpe.
    # Shows exactly which fold killed which genome — actionable for tuning.
    if avg_oos:
        top10_gids = sorted(avg_oos, key=avg_oos.__getitem__, reverse=True)[:10]
        log.info("--- OOS per-fold breakdown (top 10 genomes) ---")
        for rank, gid in enumerate(top10_gids, 1):
            folds = fold_sharpes_by_gid.get(gid, [])
            fold_str = "  ".join(f"f{i+1}={v:+.3f}" for i, v in enumerate(folds))
            log.info(
                "  #%d avg=%+.3f  %s  gid=%s",
                rank, avg_oos[gid], fold_str, gid[:12],
            )
        log.info("--- end OOS breakdown ---")

    return avg_oos


def run(
    symbols: list[str],
    cfg_dict: dict,
    population_size: int = 60,
    generations: int = 15,
    insample_days: int = 30,   # 30-day IS keeps GA fast; rolling OOS catches overfit
    n_oos_folds: int = 4,      # non-overlapping OOS validation folds
    oos_fold_days: int = 10,   # days per fold — 4 × 10 = 40 OOS days total
    workers: int | None = None,
) -> None:
    from app.resilient_exchange import ResilientBinanceExchange

    # Archive any existing leaderboard rows from old metric schemas before this run.
    # The updated leaderboard is rebuilt only from genomes evaluated under the
    # current economics (exit fees, correct slippage, drawdown penalty, Sharpe cap=50).
    _archive_leaderboard()

    workers = workers or min(8, multiprocessing.cpu_count())
    bars_per_day = 96  # 15m timeframe
    total_days = insample_days + n_oos_folds * oos_fold_days
    total_bars = total_days * bars_per_day
    insample_bars = insample_days * bars_per_day
    fold_bars = oos_fold_days * bars_per_day

    log.info(
        "Fetching %d days OHLCV for %d symbols (IS=%d days, %d OOS folds × %d days)...",
        total_days, len(symbols), insample_days, n_oos_folds, oos_fold_days,
    )
    exchange = ResilientBinanceExchange(live=False)
    ohlcv_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            df = exchange.fetch_ohlcv(sym, "15m", limit=total_bars)
            if isinstance(df, pd.DataFrame) and len(df) >= insample_bars:
                ohlcv_by_symbol[sym] = df
                log.info("  %s: %d bars", sym, len(df))
        except Exception as exc:
            log.warning("  Skipping %s: %s", sym, exc)

    if not ohlcv_by_symbol:
        log.error("No symbol data available — aborting.")
        return

    population = init_population(population_size)
    log.info("Starting GA: %d genomes, %d generations, %d workers", population_size, generations, workers)

    for gen in range(1, generations + 1):
        t0 = time.time()
        args = [(g, ohlcv_by_symbol, cfg_dict, insample_bars) for g in population]

        with multiprocessing.Pool(workers) as pool:
            eval_results = pool.map(_eval_genome, args)

        ranked: list[tuple[AgentGenome, float]] = sorted(
            [(r["genome"], r["fitness"]) for r in eval_results],
            key=lambda x: x[1],
            reverse=True,
        )
        best_f = ranked[0][1]
        mean_f = float(np.mean([f for _, f in ranked]))
        worst_f = ranked[-1][1]
        log.info(
            "Gen %d/%d — best=%.2f mean=%.2f worst=%.2f (%.1fs)",
            gen, generations, best_f, mean_f, worst_f, time.time() - t0,
        )
        log_event("evolution_lab_generation", status="ok", payload={"gen": gen, "best": best_f, "mean": mean_f})

        # Elitism: top 5 survive
        elites = [g for g, _ in ranked[:5]]

        # Offspring: 50 via crossover + mutation
        offspring = []
        for _ in range(50):
            pa = tournament_select(ranked, k=4)
            pb = tournament_select(ranked, k=4)
            child = crossover(pa, pb)
            child = mutate(child)
            offspring.append(child)

        # Diversity: 5 random new genomes
        randoms = [_random_genome() for _ in range(5)]

        population = elites + offspring + randoms

    # ── Final in-sample evaluation of evolved population ──
    # eval_results from the loop holds generation N-1 parents; re-evaluate
    # the assembled generation N population so leaderboard uses current genomes.
    log.info("Running final in-sample evaluation on evolved population...")
    final_args = [(g, ohlcv_by_symbol, cfg_dict, insample_bars) for g in population]
    with multiprocessing.Pool(workers) as pool:
        eval_results = pool.map(_eval_genome, final_args)

    # ── Rolling walk-forward OOS evaluation ──
    log.info("Running rolling OOS evaluation (%d folds × %d days) on %d genomes...", n_oos_folds, oos_fold_days, len(population))
    avg_oos = _eval_rolling_oos(population, ohlcv_by_symbol, cfg_dict, insample_bars, fold_bars, n_oos_folds, workers)

    _update_leaderboard(eval_results, avg_oos)
    log.info("EvolutionLab run complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvolutionLab GA")
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--population", type=int, default=60)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    cfg_raw = json.loads(CONFIG_PATH.read_text())
    symbols = cfg_raw.get("symbols", [cfg_raw.get("symbol", "BTC/USDT")])
    cfg_dict = {
        "starting_balance": cfg_raw.get("starting_balance", 10_000.0),
        "quote_risk_per_trade": cfg_raw.get("quote_risk_per_trade", 150.0),
        "stop_loss_pct": cfg_raw.get("stop_loss_pct", 0.02),
        "take_profit_pct": cfg_raw.get("take_profit_pct", 0.04),
        "trailing_stop_pct": cfg_raw.get("trailing_stop_pct", 0.15),
        "ema_fast": cfg_raw.get("ema_fast", 9),
        "ema_slow": cfg_raw.get("ema_slow", 21),
        "rsi_length": cfg_raw.get("rsi_length", 14),
        "bb_length": cfg_raw.get("bb_length", 20),
        "bb_stddev": cfg_raw.get("bb_stddev", 2.0),
        "min_volume_usd": cfg_raw.get("min_volume_usd", 100_000.0),
        "mode": cfg_raw.get("mode", "paper"),
    }
    run(
        symbols=symbols,
        cfg_dict=cfg_dict,
        generations=args.generations,
        population_size=args.population,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
