from __future__ import annotations

import hashlib
import json


def sanitize_symbol(symbol: str) -> str:
    return symbol.replace("/", "").lower()


def make_alpha_decision_id(symbol: str, timeframe: str, row: dict) -> str:
    detail = row.get("detail", [])
    payload = {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": row.get("direction"),
        "regime": row.get("regime"),
        "ensemble_score": round(float(row.get("ensemble_score", 0.0)), 4),
        "detail": [
            (
                item.get("model"),
                item.get("direction"),
                round(float(item.get("weighted_score", 0.0)), 4),
            )
            for item in detail
        ],
    }
    digest = hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]
    return f"alpha_{sanitize_symbol(symbol)}_{digest}"
