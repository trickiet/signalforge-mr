from app.config import BotConfig
from app.exchange import BinanceAdapter
from app.indicators import enrich
from app.strategy import StrategyEngine
from app.backtest_engine import BacktestEngine
from app.backtest_report import generate_report


def main():
    cfg = BotConfig.load()
    exchange = BinanceAdapter(live=False)
    df = exchange.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=1000)
    df = enrich(df, cfg.ema_fast, cfg.ema_slow, cfg.rsi_length, cfg.bb_length, cfg.bb_stddev)
    strategy = StrategyEngine(cfg)
    engine = BacktestEngine(df, strategy, cfg)
    trades, balance = engine.run()
    print("Final Balance:", round(balance, 2))
    generate_report(trades)


if __name__ == "__main__":
    main()
