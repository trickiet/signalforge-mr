from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPORT_DIR = Path("data/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    wf = pd.read_csv("data/walk_forward_leaderboard.csv") if Path("data/walk_forward_leaderboard.csv").exists() else pd.DataFrame()
    promo = json.loads(Path("data/promotion_report.json").read_text()) if Path("data/promotion_report.json").exists() else {}
    auto = pd.read_csv("data/auto_strategy_lab_results.csv") if Path("data/auto_strategy_lab_results.csv").exists() else pd.DataFrame()

    html = [
        "<html><head><title>SignalForge Research Report</title></head><body>",
        "<h1>SignalForge Research Report</h1>",
        "<h2>Promotion Report</h2>",
        f"<pre>{json.dumps(promo, indent=2)}</pre>",
        "<h2>Walk-Forward Leaderboard</h2>",
        wf.head(50).to_html(index=False) if not wf.empty else "<p>No data</p>",
        "<h2>Auto Strategy Lab</h2>",
        auto.head(50).to_html(index=False) if not auto.empty else "<p>No data</p>",
        "</body></html>",
    ]
    out = REPORT_DIR / "latest_research_report.html"
    out.write_text("\n".join(html))
    print(out)


if __name__ == "__main__":
    main()
