"""Phase 1, agent 2: random, but only over the inputs the game's own text mentions.

At the start of each game it reads obs.info["controls"] and obs.info["description"],
works out which keys the game uses (and whether it uses the mouse), and from then on
plays randomly over that smaller menu. It tests one hypothesis: does knowing which
keys matter beat pressing anything at all (random_agent.py)?

Run it:
    GGA_HEADLESS=1 python -m gga.runner --game off_line --agent ../my_agents/keys_agent.py --minutes 2
The keys it found for each game are printed to agent.log.
"""
from __future__ import annotations

import random
import re

from gga.protocol import Action, normalize_key, valid_key

# Phrases that name several keys at once, or a key under an everyday name.
PHRASES = {
    "arrow": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
    "wasd": ["w", "a", "s", "d"],
    "space": ["Space"],
    "enter": ["Enter"],
    "shift": ["Shift"],
    "ctrl": ["Control"],
    "control": ["Control"],
    "escape": ["Escape"],
    "esc": ["Escape"],
    "tab": ["Tab"],
}
MOUSE_WORDS = ("mouse", "click", "tap", "drag", "cursor", "aim")
FALLBACK_KEYS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space"]   # if the text names nothing

# A lone letter or digit counts as a key only in a key-like context, so the word "a"
# in ordinary text is not mistaken for the A key:
#   'z' or "z"            quoted
#   z key / z to jump      followed by "key" or "to"
#   press z / keys z, x    after "press" or "key(s)", including lists like "keys z, x and c"
SINGLE_KEY_PATTERNS = [
    r"['\"]([a-z0-9])['\"]",
    r"\b([a-z0-9])\s+(?:key|to)\b",
    r"\b(?:press|hit|keys?)[:\s]+((?:[a-z0-9](?:\s*(?:,|/|or|and)\s*)?)+)\b",
]
# Everyday phrases where a direction word is not a key.
NOT_DIRECTIONS = r"\b(?:pick|power|speed|level|give|set|line|show|turn)[\s-]+(?:up|down)\b"

P_SKIP = 0.10    # share of turns that change nothing
P_PAIR = 0.20    # share of key turns that hold two keys at once (move and act together)
P_CLICK = 0.30   # share of turns that click, when the game mentions the mouse


def keys_from_text(text: str) -> tuple[list[str], bool]:
    """The keys a game's text mentions, and whether it mentions the mouse."""
    low = text.lower()
    found: list[str] = []
    for phrase, keys in PHRASES.items():
        # Whole words only: "returns" is not Enter and "controls" is not Control. "arrow"
        # may be plural ("arrows").
        if re.search(rf"\b{phrase}s?\b" if phrase == "arrow" else rf"\b{phrase}\b", low):
            found += keys
    plain = re.sub(NOT_DIRECTIONS, " ", low)                    # "pick up" is not the up arrow
    for direction in ("left", "right", "up", "down"):          # "move left and right"
        if re.search(rf"\b{direction}\b", plain) and "arrow" not in low and "wasd" not in low:
            found.append(normalize_key(direction))             # "left" -> "ArrowLeft"
    for pattern in SINGLE_KEY_PATTERNS:
        for match in re.findall(pattern, low):
            found += re.findall(r"\b[a-z0-9]\b", match) or [match]
    keys = []
    for key in found:                                          # the harness's own names, no repeats
        key = normalize_key(key)
        if valid_key(key) and key not in keys:
            keys.append(key)
    uses_mouse = any(word in low for word in MOUSE_WORDS)
    return keys, uses_mouse


class Agent:
    def __init__(self) -> None:
        self.rng = random.Random(0)
        self.last_elapsed = float("inf")
        self.keys: list[str] = FALLBACK_KEYS
        self.uses_mouse = True
        self.turn = 0

    def new_game(self, obs) -> None:
        """Rebuild the menu of inputs from this game's text."""
        text = f"{obs.info.get('controls', '')}\n{obs.info.get('description', '')}"
        keys, uses_mouse = keys_from_text(text)
        self.keys = keys or FALLBACK_KEYS
        # Nothing named at all: allow clicks too, since we cannot tell.
        self.uses_mouse = uses_mouse or not keys
        print(f"game: {obs.info.get('title', 'hidden game')}")
        print(f"  controls: {obs.info.get('controls')!r}")
        print(f"  keys: {self.keys}{' (fallback)' if not keys else ''} | mouse: {self.uses_mouse}")

    def step(self, obs, tools) -> Action:
        if obs.elapsed_s < self.last_elapsed:            # a new game has started
            self.new_game(obs)
            self.turn = 0
        self.last_elapsed = obs.elapsed_s
        self.turn += 1

        last = obs.last_action or {}
        if last and not last.get("ok", True):
            print(f"  turn {self.turn}: refused {last.get('tool')}: {last.get('error')}")

        r = self.rng.random()
        if r < P_SKIP:
            return Action("skip", meta={"choice": "skip"})

        if self.uses_mouse and r < P_SKIP + P_CLICK:
            x = self.rng.randrange(obs.info["width"])
            y = self.rng.randrange(obs.info["height"])
            return Action("click", {"x": x, "y": y}, meta={"choice": f"click {x},{y}"})

        if len(self.keys) >= 2 and self.rng.random() < P_PAIR:
            held = self.rng.sample(self.keys, 2)
        else:
            held = [self.rng.choice(self.keys)]
        return Action("sequence", {"steps": [{"keys": held, "duration_ms": 0}]},
                      meta={"choice": "hold " + " + ".join(held)})