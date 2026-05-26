from __future__ import annotations

import json
from pathlib import Path

MEMORY_PATH = Path("data/feature_memory.json")
MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_memory() -> dict:
    if not MEMORY_PATH.exists():
        return {"good": [], "bad": []}
    return json.loads(MEMORY_PATH.read_text())


def save_memory(memory: dict) -> None:
    MEMORY_PATH.write_text(json.dumps(memory, indent=2))


def remember(features: dict, pnl: float) -> None:
    memory = load_memory()
    bucket = "good" if pnl > 0 else "bad"
    memory[bucket].append(features)
    memory[bucket] = memory[bucket][-500:]
    save_memory(memory)


def meta_label_ok(features: dict) -> bool:
    memory = load_memory()
    bad = memory.get("bad", [])[-50:]
    if not bad:
        return True
    same_regime_bad = [x for x in bad if x.get("regime") == features.get("regime")]
    if len(same_regime_bad) >= 10 and features.get("volatility", 0) > 0:
        return False
    return True
