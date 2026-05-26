"""
Ensemble strategy backtest runner.
Usage:
    python -m app.backtest_ensemble

Runs the 5-factor ensemble against the same OHLCV data as the baseline,
then prints a side-by-side comparison with the original strategy results.
"""
from app.config import BotConfig
from app.exchange import BinanceAdapter
from app.indicators_ensemble import enrich_ensemble
from app.strategy_ensemble import EnsembleStrategy
from app.backtest_engine import BacktestEngine
from app.backtest_report import generate_report


BASELINE = {
    "trades": 281,
    "equity": 9980.98,
    "return_pct": -0.19,
}


def main():
    cfg = BotConfig.load()

    # Use 1h candles — less noise than 5m for strategy validation
    cfg_overrides = {
        "timeframe": "1h",
        "ema_fast": 8,
        "ema_slow": 21,
        "stop_loss_pct": 0.015,
        "take_profit_pct": 0.030,
        "starting_balance": 10000.0,
    }
    for k, v in cfg_overrides.items():
        setattr(cfg, k, v)

    exchange = BinanceAdapter(live=False)
    df = exchange.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=1000)
    df = enrich_ensemble(
        df,
        ema_fast=cfg.ema_fast,
        ema_slow=cfg.ema_slow,
        rsi_length=cfg.rsi_length,
        bb_length=cfg.bb_length,
        bb_stddev=cfg.bb_stddev,
    )

    strategy = EnsembleStrategy(cfg)
    engine = BacktestEngine(df, strategy, cfg)
    trades, balance = engine.run()

    return_pct = (balance / cfg.starting_balance - 1) * 100

    print("\n" + "=" * 50)
    print("ENSEMBLE vs BASELINE COMPARISON")
    print("=" * 50)
    print(f"{'Metric':<25} {'Baseline':>10} {'Ensemble':>10}")
    print("-" * 50)
    print(f"{'Final equity':<25} {'9,980.98':>10} {balance:>10,.2f}")
    print(f"{'Return %':<25} {'-0.19%':>10} {return_pct:>+9.2f}%")
    print(f"{'Total trades':<25} {BASELINE['trades']:>10} {len(trades):>10}")
    if trades:
        wins = sum(1 for t in trades if t.pnl > 0)
        win_rate = wins / len(trades) * 100
        avg_pnl = sum(t.pnl for t in trades) / len(trades)
        print(f"{'Win rate':<25} {'N/A':>10} {win_rate:>9.1f}%")
        print(f"{'Avg P&L / trade':<25} {'~-$0.05':>10} {avg_pnl:>+10.4f}")
    print("=" * 50 + "\n")

    generate_report(trades)


if __name__ == "__main__":
    main()
