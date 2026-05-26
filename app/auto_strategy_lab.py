from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.backtest_engine import BacktestEngine
from app.config import BotConfig
from app.exchange import BinanceAdapter
from app.indicators import enrich
from app.strategy import StrategyEngine


CONFIG_PATH = Path("config.json")


def load_config():
    return json.loads(CONFIG_PATH.read_text())


def save_config(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def calc_sharpe(pnls):
    if len(pnls) < 2:
        return 0
    s = pd.Series(pnls)
    if s.std() == 0:
        return 0
    return (s.mean() / s.std()) * (len(s) ** 0.5)


class AutoStrategyLab:

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self.exchange = BinanceAdapter(live=False)
        self.market = self.exchange.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=1500)

    def run(self, combos):

        results = []

        for params in combos:

            cfg = self.cfg
            for k, v in params.items():
                setattr(cfg, k, v)

            df = enrich(
                self.market,
                cfg.ema_fast,
                cfg.ema_slow,
                cfg.rsi_length,
                cfg.bb_length,
                cfg.bb_stddev,
            )

            strategy = StrategyEngine(cfg)
            engine = BacktestEngine(df, strategy, cfg)

            trades, final_balance = engine.run()

            pnls = [t.pnl for t in trades] if trades else []

            results.append(
                {
                    **params,
                    "trades": len(trades),
                    "sharpe": calc_sharpe(pnls),
                    "return_pct": ((final_balance - cfg.starting_balance) / cfg.starting_balance) * 100,
                }
            )

        df = pd.DataFrame(results)

        df = df.sort_values(
            by=["sharpe", "return_pct"],
            ascending=False,
        )

        return df


st.set_page_config(page_title="Auto Strategy Lab", layout="wide")

st.title("🧠 Auto Strategy Lab")

cfg_dict = load_config()
cfg = BotConfig.load()

symbol = st.text_input("Symbol", cfg_dict["symbol"])
timeframe = st.selectbox("Timeframe", ["1m", "3m", "5m", "15m"], index=2)

ema_fast = st.text_input("EMA fast values", "7,9,12")
ema_slow = st.text_input("EMA slow values", "21,26,34")

rsi_vals = st.text_input("RSI values", "8,10,12")

bb_vals = st.text_input("BB stddev values", "1.4,1.6,2")

run = st.button("Run Optimization")


def parse_ints(x):
    return [int(i.strip()) for i in x.split(",")]


def parse_floats(x):
    return [float(i.strip()) for i in x.split(",")]


if run:

    cfg_dict["symbol"] = symbol
    cfg_dict["timeframe"] = timeframe

    save_config(cfg_dict)

    cfg = BotConfig.load()

    lab = AutoStrategyLab(cfg)

    combos = []

    for ef, es, rsi, bb in itertools.product(
        parse_ints(ema_fast),
        parse_ints(ema_slow),
        parse_ints(rsi_vals),
        parse_floats(bb_vals),
    ):

        if ef >= es:
            continue

        combos.append(
            {
                "ema_fast": ef,
                "ema_slow": es,
                "rsi_length": rsi,
                "bb_stddev": bb,
            }
        )

    st.write("Testing", len(combos), "strategies")

    results = lab.run(combos)

    st.dataframe(results.head(20))

    best = results.iloc[0].to_dict()

    st.subheader("Best strategy")

    st.json(best)

    if st.button("Apply best config"):

        cfg_dict.update(best)

        save_config(cfg_dict)

        st.success("Best strategy applied to config.json")
