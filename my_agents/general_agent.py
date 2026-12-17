"""Phase 2: a general agent for games it has never seen.

It knows nothing about any particular game. Each game it reads the controls text, then
moves between four modes:

  PLAY     random play over the keys that matter (and the mouse, if the text mentions
           it). If the screen has been quiet for 2 s, it runs a TEST.
  TEST     one experiment: press a play key, then rest, and compare the screen change
           while the key ran with the change while resting. If the key made a
           difference, the game is running (Blarglike is quiet but alive): back to PLAY.
           If not, the agent is stuck on a menu or end screen: UNSTICK.
  UNSTICK  tries ways out one at a time, each as an experiment, until the screen changes
           a lot: whatever worked before in this game, then the start and restart keys
           the controls text names, then Space, Enter and R, then every button it can
           see, then clicks on a 3 x 3 grid. It remembers what worked.
  PROBE    once per game, after the first way in: tries each candidate key and keeps
           the ones that change the screen, adding them to the keys the text names.

An experiment is: the action, then one or two rest turns (all keys released), then a
decision once perception.py has credited the screen changes to them.

Run it on each sample game:
    GGA_HEADLESS=1 python -m gga.runner --game blarglike --agent ../my_agents/general_agent.py --minutes 2
    python ../my_agents/perception.py runs/<run>/blarglike        # how it spent its turns
Needs perception.py and keys_agent.py in the same folder.
"""
from __future__ import annotations

import random
import re
import statistics
from collections import deque

from gga.protocol import Action, normalize_key, valid_key
from keys_agent import keys_from_text
from perception import Perception, find_buttons

# Thresholds, in share of pixels changed in a 0.2 s window (see perception.py for the data).
ACTIVE = 0.025            # above this somewhere in the last 2 s: the game is clearly running
EFFECT_MIN = 0.003        # an action "does something" if its window beats resting by this much
UNSTUCK_MIN = 0.03        # leaving a menu or end screen beats resting by at least this much
QUIET_TURNS = 10          # how far back "the last 2 s" goes (turns of 200 ms)
ALIVE_TURNS = 5           # while unsticking, this much recent activity (1 s) means the game is running again
COOLDOWN_TURNS = 25       # after a passed test, play 5 s before testing again

PROBE_EXTRAS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter",
                "w", "a", "s", "d", "z", "x"]
NEVER_IN_PLAY = {"r", "Escape", "Tab", "Backspace", "F5"}   # could restart, pause or leave the game
RESTART_KEYS = ["Space", "Enter", "r"]
MAX_PROBES = 14
P_SKIP, P_MOUSE, P_PAIR = 0.10, 0.40, 0.20

# Phrases that name a key for starting or restarting: "press R to restart", "Press 'R' to
# play again", "press space to start", "press any key to begin".
START_PATTERNS = [
    r"press\s+(?:the\s+)?['\"]?([a-z0-9]+)['\"]?(?:\s+key)?\s+to\s+(?:re)?(?:start|play|begin|continue|retry)",
]
ANY_KEY = r"press\s+any\s+key"

# Optional: hand a known game to a specialist agent, e.g. {"off_line": "off_line_agent"}.
# Leave it empty while measuring how general this agent is.
SPECIALISTS: dict[str, str] = {}


def start_keys_from_text(text: str) -> list[str]:
    """Keys the text says start or restart the game, in the order it names them."""
    low = text.lower()
    keys: list[str] = []
    if re.search(ANY_KEY, low):
        keys.append("Space")
    for pattern in START_PATTERNS:
        for word in re.findall(pattern, low):
            key = normalize_key(word)
            if valid_key(key) and key not in keys:
                keys.append(key)
    return keys


def hold(keys: list[str], frames: int) -> Action:
    """Hold keys for a number of frames, then let go."""
    return Action("sequence", {"steps": [{"keys": keys, "duration_frames": frames},
                                         {"keys": [], "duration_frames": 0}]})


REST = Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]})   # release everything


class Agent:
    def __init__(self) -> None:
        self.rng = random.Random(0)
        self.perception = Perception()
        self.last_elapsed = float("inf")
        self.specialist = None
        self.counter = 0
        self.new_game_state()

    # --- per-game state -------------------------------------------------------------

    def new_game_state(self, obs=None) -> None:
        self.perception.reset()
        self.mode = "PLAY"
        self.cooldown = 0
        self.queue: deque = deque()             # (label, action) turns still to send for an experiment
        self.experiment: dict | None = None     # the experiment waiting for its measurements
        self.candidates: list[tuple[str, Action]] = []
        self.successes: list[tuple[str, Action]] = []
        self.probes: list[str] = []
        self.probe_effects: dict[str, float] = {}
        self.probed = False
        self.last_tried: str | None = None
        self.tried_actions: dict[str, Action] = {}
        self.notes: dict = {}
        text = ""
        if obs is not None:
            text = f"{obs.info.get('controls') or ''}\n{obs.info.get('description') or ''}"
        text_keys, self.uses_mouse = keys_from_text(text)
        self.text_keys = [k for k in text_keys if k not in NEVER_IN_PLAY]
        self.start_keys = start_keys_from_text(text)
        self.hold_mouse = "hold" in text.lower() and self.uses_mouse
        self.play_keys = self.text_keys or ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space"]
        if obs is not None:
            print(f"game: {obs.info.get('title', 'hidden game')}")
            print(f"  text keys {self.text_keys} | start keys {self.start_keys} | mouse {self.uses_mouse}")

    # --- the turn -------------------------------------------------------------------

    def step(self, obs, tools) -> Action:
        if obs.elapsed_s < self.last_elapsed:                # a new game
            self.new_game_state(obs)
            name = SPECIALISTS.get(obs.info.get("game_id", ""))
            self.specialist = __import__(name).Agent() if name else None
        self.last_elapsed = obs.elapsed_s
        if self.specialist is not None:
            return self.specialist.step(obs, tools)

        self.perception.observe(obs)
        self.notes = {}
        label, action = self.decide(obs)
        self.perception.sent(label)
        action.meta = {"mode": self.mode, "activity": round(self.perception.activity(QUIET_TURNS), 4),
                       **({"label": label} if label else {}), **self.notes}
        return action

    def decide(self, obs) -> tuple[str | None, Action]:
        # 1. Turns already scheduled by an experiment.
        if self.queue:
            return self.queue.popleft()
        # 2. An experiment waiting for its measurements: rest until they arrive, then act on them.
        if self.experiment is not None:
            values = [self.perception.effect(label) for label in self.experiment["labels"]]
            if any(v is None for v in values):
                return None, REST
            self.finish(self.experiment, values, obs)
            self.experiment = None
        # 3. The current mode.
        if self.mode == "PLAY":
            if self.cooldown > 0:
                self.cooldown -= 1
            elif len(self.perception.recent) >= QUIET_TURNS and self.perception.activity(QUIET_TURNS) < ACTIVE:
                self.mode = "TEST"
                return self.start("test", self.play_keys[0], hold([self.play_keys[0]], 4), rests=1)
            return None, self.play_action(obs)
        if self.mode == "UNSTICK":
            if self.perception.activity(ALIVE_TURNS) >= ACTIVE:
                # The game is running again: a way out can take effect after its experiment
                # ended (a fade, a loading screen). Credit the last thing tried.
                self.unstuck(self.last_tried or "the game itself", None, obs)
                return None, self.play_action(obs)
            if not self.candidates:
                self.candidates = self.unstick_candidates(obs)
            name, action = self.candidates.pop(0)
            self.last_tried = name
            self.tried_actions[name] = action
            return self.start("unstick", name, action, rests=2)
        if self.mode == "PROBE":
            if self.probes:
                key = self.probes.pop(0)
                return self.start("probe", key, hold([key], 4), rests=1)
            self.finish_probe()
        return None, self.play_action(obs)

    # --- experiments ----------------------------------------------------------------

    def start(self, kind: str, name: str, action: Action, rests: int) -> tuple[str, Action]:
        """Schedule an experiment: the action now, then `rests` rest turns."""
        self.counter += 1
        labels = [f"{kind}:{name}#{self.counter}"] + [f"rest#{self.counter}.{i}" for i in range(rests)]
        recent = list(self.perception.recent)[-8:]
        baseline = statistics.median(recent) if recent else 0.0
        self.experiment = {"kind": kind, "name": name, "action": action, "labels": labels, "baseline": baseline}
        for label in labels[1:]:
            self.queue.append((label, REST))
        return labels[0], action

    def finish(self, experiment: dict, values: list[float], obs) -> None:
        kind, name, baseline = experiment["kind"], experiment["name"], experiment["baseline"]
        if kind == "test":
            gain = values[0] - baseline
            self.notes["test"] = {"key": name, "gain": round(gain, 4)}
            if gain >= EFFECT_MIN:
                self.mode, self.cooldown = "PLAY", COOLDOWN_TURNS        # quiet, but alive
            else:
                self.mode, self.candidates = "UNSTICK", []
        elif kind == "unstick":
            gain = max(values) - baseline                                # a screen change can take a moment
            if gain >= UNSTUCK_MIN:
                self.unstuck(name, experiment["action"], obs, gain)
        elif kind == "probe":
            self.probe_effects[name] = values[0] - baseline

    def unstuck(self, name: str, action: Action | None, obs, gain: float | None = None) -> None:
        """A way out worked: remember it for next time, then probe (once per game) or play."""
        how = f"gain {gain:.3f}" if gain is not None else "the screen came alive afterwards"
        print(f"  unstuck at {obs.elapsed_s:.1f} s by {name} ({how})")
        self.notes["unstuck_by"] = name
        if action is None:                                           # credit the last candidate tried
            action = self.tried_actions.get(name)
        if action is not None:
            self.successes = [s for s in self.successes if s[0] != name]
            self.successes.insert(0, (name, action))
        self.candidates, self.last_tried = [], None
        if not self.probed:
            self.mode, self.probed = "PROBE", True
            self.probes = self.probe_list()
        else:
            self.mode, self.cooldown = "PLAY", COOLDOWN_TURNS

    def probe_list(self) -> list[str]:
        keys = list(self.text_keys)
        keys += [k for k in PROBE_EXTRAS if k not in keys]
        return [k for k in keys if k not in NEVER_IN_PLAY][:MAX_PROBES]

    def finish_probe(self) -> None:
        found = [k for k, gain in self.probe_effects.items() if gain >= EFFECT_MIN]
        self.play_keys = list(dict.fromkeys(self.text_keys + found)) or self.play_keys
        print(f"  probe: {', '.join(f'{k} {g:+.3f}' for k, g in self.probe_effects.items())}")
        print(f"  play keys: {self.play_keys}")
        self.notes["play_keys"] = self.play_keys
        self.mode, self.cooldown = "PLAY", COOLDOWN_TURNS

    def unstick_candidates(self, obs) -> list[tuple[str, Action]]:
        """Ways out of a menu or end screen, most likely first."""
        candidates = list(self.successes)
        for key in self.start_keys + RESTART_KEYS:
            candidates.append((f"key {key}", Action("press_key", {"key": key})))
        for x, y in find_buttons(obs.image):
            candidates.append((f"button {x},{y}", Action("click", {"x": x, "y": y})))
        w, h = obs.info["width"], obs.info["height"]
        for fy in (0.5, 0.25, 0.75):
            for fx in (0.5, 0.25, 0.75):
                x, y = int(fx * (w - 1)), int(fy * (h - 1))
                candidates.append((f"click {x},{y}", Action("click", {"x": x, "y": y})))
        seen, unique = set(), []
        for name, action in candidates:                              # the first of each name
            if name not in seen:
                seen.add(name)
                unique.append((name, action))
        return unique

    # --- playing --------------------------------------------------------------------

    def play_action(self, obs) -> Action:
        r = self.rng.random()
        if r < P_SKIP:
            return Action("skip")
        w, h = obs.info["width"], obs.info["height"]
        if self.uses_mouse and r < P_SKIP + P_MOUSE:
            # Somewhere in the middle 80% of the screen: edges often scroll or hold menus.
            x = int(w * self.rng.uniform(0.1, 0.9))
            y = int(h * self.rng.uniform(0.1, 0.9))
            if self.hold_mouse:
                frames = self.rng.randint(4, 12)
                return Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": x, "y": y,
                                                      "duration_frames": frames},
                                                     {"keys": [], "duration_frames": 0}]})
            return Action("click", {"x": x, "y": y})
        if len(self.play_keys) >= 2 and self.rng.random() < P_PAIR:
            keys = self.rng.sample(self.play_keys, 2)
        else:
            keys = [self.rng.choice(self.play_keys)]
        return hold(keys, self.rng.randint(2, 8))