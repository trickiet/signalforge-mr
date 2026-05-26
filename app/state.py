import json
from pathlib import Path

STATE_PATH = Path("data/runtime_state.json")
STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

DEFAULT_STATE = {
    "is_paused": False,
    "kill_switch": False,
    "last_signal": None,
    "last_error": None,
    "open_positions": [],
    "last_heartbeat": None,
}


class RuntimeState:
    @staticmethod
    def load():
        if not STATE_PATH.exists():
            RuntimeState.save(DEFAULT_STATE)
            return DEFAULT_STATE.copy()
        return json.loads(STATE_PATH.read_text())

    @staticmethod
    def save(state):
        STATE_PATH.write_text(json.dumps(state, indent=2))

    @staticmethod
    def update(**kwargs):
        state = RuntimeState.load()
        state.update(kwargs)
        RuntimeState.save(state)
        return state
