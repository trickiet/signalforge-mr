from __future__ import annotations

import random


class RLTrader:
    def __init__(self) -> None:
        self.last_reward = 0.0

    def choose_action(self, state: dict) -> str:
        actions = ["buy", "sell", "hold"]
        return random.choice(actions)

    def update(self, reward: float):
        self.last_reward = reward
        return reward
