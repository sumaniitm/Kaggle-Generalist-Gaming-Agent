"""Phase 1, agent 1: a random baseline.

Each turn it picks one of three things at random:
  - hold a random key until the next turn (most turns)
  - click a random point on the screen
  - skip (let whatever is held keep going)

It is deliberately dumb. Its job is to be the number every later agent must beat,
and to show the shape every agent shares: per-game reset, reading last_action,
holding keys with `sequence`, and logging the choice in Action.meta.

Run it:
    GGA_HEADLESS=1 python -m gga.runner --game off_line --agent path/to/random_agent.py --minutes 1
"""
from __future__ import annotations

import random

from gga.protocol import Action

# A broad set of keys that browser games commonly use. Agent 2 narrows this
# down to the keys the game's own description mentions.
KEYS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter",
        "w", "a", "s", "d", "z", "x", "Shift"]

P_SKIP = 0.10    # share of turns that change nothing
P_CLICK = 0.20   # share of turns that click; the rest hold a key


class Agent:
    def __init__(self) -> None:
        # A fixed seed makes the sequence of choices repeat between runs. Scores can
        # still vary slightly, because reply timing varies.
        self.rng = random.Random(0)
        self.last_elapsed = float("inf")
        self.game = 0
        self.turn = 0

    def step(self, obs, tools) -> Action:
        # 1. A new game starts when the game clock jumps back near 0.
        if obs.elapsed_s < self.last_elapsed:
            self.game += 1
            self.turn = 0
            print(f"game {self.game}: {obs.info.get('title', 'hidden game')}")
            print(f"  controls: {obs.info.get('controls')}")
        self.last_elapsed = obs.elapsed_s
        self.turn += 1

        # 2. Read the verdict on the previous reply. A refused reply changed nothing.
        last = obs.last_action or {}
        if last and not last.get("ok", True):
            print(f"  turn {self.turn}: refused {last.get('tool')}: {last.get('error')}")

        # 3. Choose.
        r = self.rng.random()
        if r < P_SKIP:
            return Action("skip", meta={"choice": "skip"})

        if r < P_SKIP + P_CLICK:
            # Image pixels are click coordinates: stay inside width x height.
            x = self.rng.randrange(obs.info["width"])
            y = self.rng.randrange(obs.info["height"])
            return Action("click", {"x": x, "y": y}, meta={"choice": f"click {x},{y}"})

        # Hold one key until the next reply. duration_ms 0 on the last (only) step
        # keeps it held; the next reply other than skip replaces it.
        key = self.rng.choice(KEYS)
        return Action("sequence", {"steps": [{"keys": [key], "duration_ms": 0}]},
                      meta={"choice": f"hold {key}"})