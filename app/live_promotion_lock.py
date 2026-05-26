from __future__ import annotations

import json
from pathlib import Path

PROMOTION_PATH = Path("data/promotion_report.json")


def load_promotion() -> dict:
    if not PROMOTION_PATH.exists():
        return {"eligible": False, "reasons": ["No promotion report found"], "best": {}}
    return json.loads(PROMOTION_PATH.read_text())


def live_mode_allowed() -> tuple[bool, dict]:
    report = load_promotion()
    return bool(report.get("eligible", False)), report
