from __future__ import annotations

import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

from app.audit import log_event
from app.telegram_bot import send_message

RUNTIME_PATH = Path("data/runtime_state.json")
CONFIG_PATH = Path("config.json")


def port_open(port: int) -> bool:
    s = socket.socket()
    s.settimeout(0.5)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except Exception:
        return False
    finally:
        s.close()


def _read_json(path: Path, default: dict, retries: int = 3, delay: float = 0.3) -> dict:
    """Read a JSON file with retry logic to handle mid-write race conditions."""
    for attempt in range(retries):
        try:
            if not path.exists():
                return default
            text = path.read_text().strip()
            if not text:
                time.sleep(delay)
                continue
            return json.loads(text)
        except (json.JSONDecodeError, OSError):
            if attempt < retries - 1:
                time.sleep(delay)
    return default


def load_runtime() -> dict:
    return _read_json(RUNTIME_PATH, default={})


def load_config() -> dict:
    return _read_json(CONFIG_PATH, default={})


def main() -> None:
    last_alerts = {}
    while True:
        try:
            cfg = load_config()
            runtime = load_runtime()
        except Exception as e:
            print(f"[health_monitor] config/runtime load failed: {e} — skipping cycle")
            time.sleep(20)
            continue

        now = datetime.now(timezone.utc)
        hb = runtime.get("last_heartbeat")
        timeout = int(cfg.get("heartbeat_timeout_seconds", 90))
        ports = cfg.get("healthcheck_ports", [8502, 8503, 8504, 8505, 8506])

        if hb:
            try:
                age = (now - datetime.fromisoformat(hb)).total_seconds()
                if age > timeout and last_alerts.get("heartbeat") != hb:
                    msg = f"SignalForge heartbeat stale: age={int(age)}s"
                    send_message(msg)
                    log_event("health_heartbeat_stale", status="error", payload={"age_seconds": age})
                    last_alerts["heartbeat"] = hb
            except Exception:
                pass

        for port in ports:
            ok = port_open(int(port))
            key = f"port_{port}"
            if not ok and last_alerts.get(key) != "down":
                send_message(f"SignalForge dashboard/service down on port {port}")
                log_event("health_port_down", status="error", payload={"port": port})
                last_alerts[key] = "down"
            if ok:
                last_alerts[key] = "up"

        if runtime.get("last_error"):
            err = runtime["last_error"]
            if last_alerts.get("last_error") != err:
                send_message(f"SignalForge runtime error: {err}")
                log_event("health_runtime_error", status="error", payload={"error": err})
                last_alerts["last_error"] = err

        time.sleep(20)


if __name__ == "__main__":
    main()
