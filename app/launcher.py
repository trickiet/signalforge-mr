from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.audit import log_event
from app.config import BotConfig
from app.live_promotion_lock import live_mode_allowed

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"


def _schedule_evolution_lab(base_dir: Path) -> None:
    """Fire EvolutionLab at 00:00 UTC daily. Reschedules itself after each run."""
    now = datetime.now(timezone.utc)
    next_midnight = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    delay = (next_midnight - now).total_seconds()

    def _run_and_reschedule() -> None:
        print("[launcher] starting EvolutionLab nightly run...")
        proc = subprocess.Popen(
            [sys.executable, "-m", "app.evolution_lab"],
            cwd=base_dir,
        )
        proc.wait()
        print(f"[launcher] EvolutionLab finished (exit code {proc.returncode})")

        print("[launcher] running promotion checker...")
        checker = subprocess.Popen(
            [sys.executable, "-m", "app.promotion_checker"],
            cwd=base_dir,
        )
        checker.wait()
        print(f"[launcher] promotion checker finished (exit code {checker.returncode})")

        _schedule_evolution_lab(base_dir)  # reschedule for tomorrow

    t = threading.Timer(delay, _run_and_reschedule)
    t.daemon = True
    t.start()
    next_str = next_midnight.strftime("%Y-%m-%d %H:%M UTC")
    print(f"[launcher] EvolutionLab scheduled for {next_str} ({delay / 3600:.1f}h from now)")


def start_process(name: str, cmd: list[str]) -> subprocess.Popen:
    print(f"[launcher] starting {name}: {' '.join(cmd)}")
    return subprocess.Popen(cmd, cwd=BASE_DIR)


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text())
    bot_cfg = BotConfig.load(CONFIG_PATH)
    if cfg.get("mode") == "live":
        ok, report = live_mode_allowed()
        if not ok:
            print(f"[launcher] live mode blocked by promotion lock: {report.get('reasons', [])}")
            log_event("promotion_lock_block_launcher", status="blocked", payload=report)
            raise SystemExit(1)

    log_event(
        "launcher_config_loaded",
        payload={
            "config_path": BotConfig.source_path(CONFIG_PATH),
            "config_fingerprint": bot_cfg.fingerprint(),
            "mode": bot_cfg.mode,
            "timeframe": bot_cfg.timeframe,
            "symbols": cfg.get("symbols", [cfg.get("symbol")]),
        },
    )

    processes = []
    try:
        if bool(cfg.get("websocket_enabled", True)):
            processes.append(("ws_feed", start_process("ws_feed", [sys.executable, "-u", "-m", "app.ws_feed"])))
            time.sleep(1)

        processes.append(("bot", start_process("bot", [sys.executable, "-u", "-m", "app.multi_symbol_main"])))
        time.sleep(1)

        processes.append(("health_monitor", start_process("health_monitor", [sys.executable, "-m", "app.run_health_monitor"])))
        time.sleep(1)

        processes.append(("settings_ui", start_process("settings_ui", [sys.executable, "-m", "app.run_settings_ui"])))
        time.sleep(1)

        processes.append(("live_dashboard", start_process("live_dashboard", [sys.executable, "-m", "app.run_live_dashboard"])))
        time.sleep(1)

        processes.append(("market_scanner", start_process("market_scanner", [sys.executable, "-m", "app.run_market_scanner_ui"])))
        time.sleep(1)

        processes.append(("stats_api", start_process("stats_api", [sys.executable, "-m", "app.stats_api"])))

        # Start OutcomeTracker daemon thread
        from app.outcome_tracker import OutcomeTracker
        tracker = OutcomeTracker()
        ot_thread = threading.Thread(target=tracker.run, daemon=True, name="OutcomeTracker")
        ot_thread.start()
        print("[launcher] OutcomeTracker started")

        # Schedule nightly EvolutionLab
        _schedule_evolution_lab(BASE_DIR)

        print("")
        print("[launcher] all services started")
        print("[launcher] settings UI:      http://127.0.0.1:8502")
        print("[launcher] live dashboard:   http://127.0.0.1:8503")
        print("[launcher] market scanner:   http://127.0.0.1:8507")
        print(f"[launcher] config path:      {BotConfig.source_path(CONFIG_PATH)}")
        print(f"[launcher] config fingerprint: {bot_cfg.fingerprint()}")
        print("[launcher] press Ctrl+C to stop everything")
        print("")

        bot_restarts = 0
        MAX_BOT_RESTARTS = 10
        BOT_RESTART_DELAY = 15  # seconds; multiplied by restart count, capped at 300s

        while True:
            for i, (name, proc) in enumerate(processes):
                code = proc.poll()
                if code is not None:
                    if name == "bot":
                        if bot_restarts >= MAX_BOT_RESTARTS:
                            raise RuntimeError(f"bot restarted {MAX_BOT_RESTARTS} times — giving up")
                        bot_restarts += 1
                        delay = min(BOT_RESTART_DELAY * bot_restarts, 300)
                        print(f"[launcher] bot exited (code {code}), restarting in {delay}s (attempt {bot_restarts})")
                        log_event("bot_restart", payload={"code": code, "attempt": bot_restarts})
                        time.sleep(delay)
                        new_proc = start_process("bot", [sys.executable, "-u", "-m", "app.multi_symbol_main"])
                        processes[i] = ("bot", new_proc)
                    else:
                        raise RuntimeError(f"{name} exited unexpectedly with code {code}")
            time.sleep(2)

    except KeyboardInterrupt:
        print("\n[launcher] stopping all services...")
    except Exception as exc:
        print(f"\n[launcher] error: {exc}")
        log_event("launcher_error", status="error", payload={"error": str(exc)})
    finally:
        for name, proc in processes:
            if proc.poll() is None:
                print(f"[launcher] terminating {name}")
                proc.terminate()
        time.sleep(2)
        for name, proc in processes:
            if proc.poll() is None:
                print(f"[launcher] killing {name}")
                proc.kill()
        print("[launcher] done")


if __name__ == "__main__":
    main()
