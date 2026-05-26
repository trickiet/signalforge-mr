import pandas as pd


def generate_report(trades):
    if not trades:
        print("No trades generated")
        return

    df = pd.DataFrame([t.__dict__ for t in trades])
    wins = df[df.pnl > 0]
    losses = df[df.pnl <= 0]

    print("Total Trades:", len(df))
    print("Wins:", len(wins))
    print("Losses:", len(losses))
    print("Win Rate:", round(len(wins) / len(df) * 100, 2), "%")
    print("Total PnL:", round(df.pnl.sum(), 2))
    print("Avg Win:", round(wins.pnl.mean(), 2))
    print("Avg Loss:", round(losses.pnl.mean(), 2))
    print("Profit Factor:", round(abs(wins.pnl.sum() / losses.pnl.sum()), 2) if len(losses) else 0)

    df.to_csv("backtest_trades.csv", index=False)
