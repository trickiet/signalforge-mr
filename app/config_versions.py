from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

CONFIG_PATH = Path("config.json")
VERSIONS_DIR = Path("data/config_versions")
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)


def snapshot_config(reason: str = "manual") -> Path:
    cfg = json.loads(CONFIG_PATH.read_text())
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = VERSIONS_DIR / f"{ts}_{reason}.json"
    path.write_text(json.dumps(cfg, indent=2))
    return path


def rollback_to(path_str: str) -> dict:
    path = Path(path_str)
    cfg = json.loads(path.read_text())
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    return cfg
