from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

RUNTIME_PATH = Path("data/runtime_state.json")
CONFIG_PATH = Path("config.json")
TRADES_DB_PATH = Path("data/trades.db")
PROMOTION_PATH = Path("data/promotion_report.json")


def _load_runtime() -> dict:
    if not RUNTIME_PATH.exists():
        return {}
    return json.loads(RUNTIME_PATH.read_text())


def _save_runtime(state: dict) -> None:
    RUNTIME_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_PATH.write_text(json.dumps(state, indent=2))


def _load_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    return json.loads(CONFIG_PATH.read_text())


def _save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def _load_promotion() -> dict:
    if not PROMOTION_PATH.exists():
        return {"eligible": False, "reasons": ["No promotion report found"], "best": {}}
    return json.loads(PROMOTION_PATH.read_text())


def _load_trade_stats() -> dict:
    if not TRADES_DB_PATH.exists():
        return {"count": 0, "pnl": 0.0}
    conn = sqlite3.connect(TRADES_DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*), COALESCE(SUM(pnl), 0) FROM trades")
    count, pnl = cur.fetchone()
    conn.close()
    return {"count": int(count or 0), "pnl": float(pnl or 0.0)}


def send_message(text: str) -> None:
    cfg = _load_config()
    if not bool(cfg.get("enable_telegram", False)):
        return
    if not TOKEN or not CHAT_ID:
        return
    try:
        import telebot
        bot = telebot.TeleBot(TOKEN)
        bot.send_message(CHAT_ID, text)
    except Exception:
        return


def _authorized(message) -> bool:
    if not CHAT_ID:
        return True
    try:
        return str(message.chat.id) == str(CHAT_ID)
    except Exception:
        return False


def _reject_if_unauthorized(bot, message) -> bool:
    if _authorized(message):
        return False
    try:
        bot.reply_to(message, "Unauthorized chat.")
    except Exception:
        pass
    return True


def run_command_bot() -> None:
    cfg = _load_config()
    if not bool(cfg.get("enable_telegram", False)):
        print("[telegram] disabled in config.json")
        return
    if not TOKEN:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN in .env")

    import telebot
    bot = telebot.TeleBot(TOKEN)

    @bot.message_handler(commands=["start", "help"])
    def help_handler(message):
        if _reject_if_unauthorized(bot, message):
            return
        help_text = (
            "SignalForge commands:\n"
            "/status\n/pause\n/resume\n/kill\n/unkill\n/positions\n/heartbeat\n"
            "/equity\n/pnl\n/mode_paper\n/mode_live\n/watched\n/promotion\n/report"
        )
        bot.reply_to(message, help_text)

    @bot.message_handler(commands=["status"])
    def status_handler(message):
        if _reject_if_unauthorized(bot, message):
            return
        runtime = _load_runtime()
        cfg = _load_config()
        stats = _load_trade_stats()
        text = (
            f"mode={cfg.get('mode', 'n/a')}\n"
            f"symbol={cfg.get('symbol', 'n/a')}\n"
            f"symbols={cfg.get('symbols', [cfg.get('symbol', 'n/a')])}\n"
            f"paused={runtime.get('is_paused', False)}\n"
            f"kill_switch={runtime.get('kill_switch', False)}\n"
            f"open_positions={len(runtime.get('open_positions', []))}\n"
            f"trade_count={stats['count']}\n"
            f"logged_pnl={round(stats['pnl'], 4)}"
        )
        bot.reply_to(message, text)

    bot.infinity_polling(timeout=30, long_polling_timeout=30)
