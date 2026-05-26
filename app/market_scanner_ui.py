from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.market_scanner import MarketScanner

CONFIG_PATH = Path("config.json")

st.set_page_config(page_title="SignalForge Market Scanner", layout="wide")
st.title("SignalForge Market Scanner")

cfg = json.loads(CONFIG_PATH.read_text())
symbols_csv = st.text_input("Symbols to scan", value=",".join(cfg.get("symbols", [cfg.get("symbol", "BTC/USDT")])))
timeframe = st.selectbox("Timeframe", ["1m", "3m", "5m", "15m", "30m", "1h"], index=2)

if st.button("Run scan", type="primary"):
    symbols = [x.strip() for x in symbols_csv.split(",") if x.strip()]
    scanner = MarketScanner()
    rows = scanner.scan(symbols, timeframe=timeframe, limit=100)
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No scanner results")
    else:
        st.dataframe(df, use_container_width=True)
