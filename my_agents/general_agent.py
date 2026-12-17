"""Phase 2: a general agent for games it has never seen.

It knows nothing about any particular game. Each game it reads the controls text, then
moves between four modes:

  PLAY     random play over the keys that matter, and the mouse if the text mentions it:
           most clicks go where the screen has been changing, and some use the right button
           if the text mentions right-clicking. If the screen has been quiet for 2 s, it
           runs a TEST.
  TEST     an experiment: press a play key, then rest, and compare the screen change
           while the key ran with the change while resting. If the key made a
           difference, the game is running (Blarglike is quiet but alive): back to PLAY.
           If not, it tries a second key (the first may have bumped a wall), and only
           then decides it is stuck on a menu or end screen: UNSTICK.
  UNSTICK  tries ways out one at a time, each as an experiment, until the screen changes
           a lot: whatever worked before in this game, then the start and restart keys
           the controls text names, then Space, Enter and R, then every button it can
           see, then clicks on a 3 x 3 grid. It remembers what worked. It counts as out
           as soon as the screen looks clearly different from the stuck one, however
           slowly or quietly that happens (version 2: in the first runs, Off Line,
           Blarglike and Cavebots all started but the agent never noticed). A way out
           that leads straight back to being stuck is tried after everything else next time.
  PROBE    once per game, as soon as the game is confirmed live (a TEST passed or the
           screen is busy): tries each candidate key and keeps the ones that change the
           screen, adding them to the keys the text names.

An experiment is: the action, then one or two rest turns (all keys released), then a
decision once perception.py has credited the screen changes to them. The rest turn is
the control: an action counts only by how much more it changed the screen than resting.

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
EFFECT_MIN = 0.0015       # an action "does something" if its window beats resting by this much ...
EFFECT_SHARE = 0.5        # ... and by half the resting change, so drifting backgrounds need a clear signal
UNSTUCK_MIN = 0.03        # leaving a menu or end screen beats resting by at least this much
QUIET_TURNS = 10          # how far back "the last 2 s" goes (turns of 200 ms)
ALIVE_TURNS = 5           # while unsticking, this much recent activity (1 s) means the game is running again
LEFT_SCREEN = 0.08        # while unsticking, a screen this different from the stuck one means we got out
LEFT_TURNS = 2            # ... for this many turns in a row (not a one-frame flash)
TEST_KEYS = 2             # keys to try before deciding the agent is stuck (one may bump a wall)
RESTUCK_S = 5.0           # stuck again this soon after a way out: that way out led nowhere useful
SNAPSHOT_TURNS = 20       # refresh the stuck-screen snapshot every 4 s
BUSY_TURNS = 4            # busy windows in the last 2 s that confirm a live game (one burst is not enough)
COOLDOWN_TURNS = 25       # after a passed test, play 5 s before testing again

PROBE_EXTRAS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter",
                "w", "a", "s", "d", "z", "x"]
NEVER_IN_PLAY = {"r", "Escape", "Tab", "Backspace", "F5"}   # could restart, pause or leave the game ...
UNBLOCKABLE = {"r"}       # ... but a letter the text gives a play job ("Q W E R to build") is allowed
LEAVE_WORDS = r"(?:re)?start|reset|retry|again|restart|pause|quit|exit|menu"
RESTART_KEYS = ["Space", "Enter", "r"]
MAX_PROBES = 14
P_SKIP, P_MOUSE, P_PAIR = 0.10, 0.40, 0.20
P_HOT = 0.7               # share of clicks aimed where the screen has been changing (bots, enemies, the player)
P_RIGHT = 0.5             # share of clicks made with the right button, when the text mentions it

# "left-click", "right mouse button", "RMB": mouse buttons, not the arrow keys "left" and "right".
MOUSE_BUTTON_PHRASES = r"\b(?:left|right|middle)[\s-]?(?:click|mouse(?:\s+button)?|button)s?\b|\b[lmr]mb\b"
RIGHT_CLICK = r"\bright[\s-]?(?:click|mouse|button)|\brmb\b"
# A run of single letters named together: "Q W E R to build", "1/2/3 for weapons", "z, x or c keys".
LETTER_RUN = r"(?<![a-z0-9'])((?:[a-z0-9]\s*(?:,|/|\s|or|and)\s*){1,7}[a-z0-9])\s+(?:keys?\b|to\b|for\b|:)"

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


def blocked_keys(text: str, text_keys: list[str], start_keys: list[str]) -> set[str]:
    """Keys never pressed during play. R restarts Blarglike, so it is blocked by default; but
    when the text names R for something else ("Q W E R to build") and never for restarting,
    pausing or leaving, it is a play key."""
    low = text.lower()
    blocked = set(NEVER_IN_PLAY)
    for key in UNBLOCKABLE:
        if key not in text_keys or key in start_keys:
            continue
        near = rf"\b{key}\b[^.;\n]{{0,25}}\b(?:{LEAVE_WORDS})|(?:{LEAVE_WORDS})\w*[^.;\n]{{0,25}}\b{key}\b"
        if not re.search(near, low):
            blocked.discard(key)
    return blocked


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
        self.turn = 0
        self.new_game_state()

    # --- per-game state -------------------------------------------------------------

    def new_game_state(self, obs=None) -> None:
        self.perception.reset()
        self.mode = "PLAY"
        self.cooldown = 0
        self.queue: deque = deque()             # (label, action) turns still to send for an experiment
        self.experiment: dict | None = None     # the experiment waiting for its measurements
        self.candidates: list[tuple[str, Action]] = []
        self.unstick_rounds = 0           # rounds of candidates tried in this stuck spell
        self.mode_before_test = "PLAY"    # where the current TEST was entered from
        self.successes: list[tuple[str, Action]] = []
        self.demoted: set[str] = set()          # ways out that led straight back to being stuck
        self.probes: list[str] = []
        self.probe_effects: dict[str, float] = {}
        self.probe_floors: dict[str, float] = {}
        self.probed = False
        self.last_tried: str | None = None
        self.tried_actions: dict[str, Action] = {}
        self.stuck_snapshot = None              # the stuck screen, refreshed every SNAPSHOT_TURNS
        self.snapshot_turn = 0
        self.left_count = 0
        self.test_queue: list[str] = []
        self.last_way_out: tuple[str, float] | None = None   # (name, game time) of the latest way out
        self.last_way_out_before: str | None = None
        self.notes: dict = {}
        text = ""
        if obs is not None:
            text = f"{obs.info.get('controls') or ''}\n{obs.info.get('description') or ''}"
        # Read mouse-button words as the mouse, so "right-click" doesn't add the right arrow.
        key_text = re.sub(MOUSE_BUTTON_PHRASES, " mouse ", text.lower())
        text_keys, self.uses_mouse = keys_from_text(key_text)
        for run in re.findall(LETTER_RUN, key_text):
            for letter in re.findall(r"\b[a-z0-9]\b", run):
                key = normalize_key(letter)
                if valid_key(key) and key not in text_keys:
                    text_keys.append(key)
        self.start_keys = start_keys_from_text(text)
        self.blocked = blocked_keys(text, text_keys, self.start_keys)
        self.text_keys = [k for k in text_keys if k not in self.blocked]
        self.right_click = bool(re.search(RIGHT_CLICK, text.lower()))
        self.uses_mouse = self.uses_mouse or self.right_click
        self.hold_mouse = "hold" in text.lower() and self.uses_mouse
        self.play_keys = self.text_keys or ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space"]
        if obs is not None:
            print(f"game: {obs.info.get('title', 'hidden game')}")
            print(f"  text keys {self.text_keys} | start keys {self.start_keys} | mouse {self.uses_mouse}"
                  f"{' (right button too)' if self.right_click else ''}")

    # --- the turn -------------------------------------------------------------------

    def step(self, obs, tools) -> Action:
        if obs.elapsed_s < self.last_elapsed:                # a new game
            self.new_game_state(obs)
            name = SPECIALISTS.get(obs.info.get("game_id", ""))
            self.specialist = __import__(name).Agent() if name else None
        self.last_elapsed = obs.elapsed_s
        if self.specialist is not None:
            return self.specialist.step(obs, tools)

        self.turn += 1
        self.perception.observe(obs)
        self.notes = {}
        label, action = self.decide(obs)
        self.perception.sent(label)
        action.meta = {"mode": self.mode, "activity": round(self.perception.activity(QUIET_TURNS), 4),
                       **({"label": label} if label else {}), **self.notes}
        return action

    def decide(self, obs) -> tuple[str | None, Action]:
        # 0. While unsticking: if the screen no longer looks like the stuck one, we got out,
        #    even if the change came too late or too quietly for the experiment to see it.
        if self.mode == "UNSTICK" and self.stuck_snapshot is not None:
            difference = self.perception.differs_from(self.stuck_snapshot)
            self.left_count = self.left_count + 1 if difference >= LEFT_SCREEN else 0
            if self.left_count >= LEFT_TURNS:
                self.queue.clear()
                self.experiment = None
                self.unstuck(self.last_tried or "the game itself", None, obs,
                             how=f"screen {difference:.0%} different")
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
            if not self.probed and self.perception.busy_turns(QUIET_TURNS, ACTIVE) >= BUSY_TURNS:
                self.start_probe()                                   # busy for a while: the game is live
            elif self.cooldown > 0:
                self.cooldown -= 1
            elif len(self.perception.recent) >= QUIET_TURNS and self.perception.activity(QUIET_TURNS) < ACTIVE:
                self.mode, self.mode_before_test = "TEST", "PLAY"
                self.test_queue = self.play_keys[:TEST_KEYS]
            else:
                return None, self.play_action(obs)
        if self.mode == "TEST":
            key = self.test_queue.pop(0)
            return self.start("test", key, hold([key], 4), rests=2)
        if self.mode == "UNSTICK":
            if self.perception.activity(ALIVE_TURNS) >= ACTIVE:
                # The game is running again: a way out can take effect after its experiment
                # ended (a fade, a loading screen). Credit the last thing tried.
                self.unstuck(self.last_tried or "the game itself", None, obs)
                return None, self.play_action(obs)
            if not self.candidates:
                if self.unstick_rounds > 0 and self.play_keys:
                    # A whole round failed. Maybe this is quiet play we mistook for a menu:
                    # test the play keys again before another round.
                    self.mode, self.mode_before_test = "TEST", "UNSTICK"
                    self.test_queue = self.play_keys[:TEST_KEYS]
                    key = self.test_queue.pop(0)
                    return self.start("test", key, hold([key], 4), rests=2)
                self.candidates = self.unstick_candidates(obs)
                self.unstick_rounds += 1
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
        if kind == "unstick" and (self.stuck_snapshot is None or self.turn - self.snapshot_turn >= SNAPSHOT_TURNS):
            # Compare against the stuck screen as it was up to 4 s ago: recent enough that a
            # drifting background can't add up to a "different screen", old enough that a
            # slow fade or intro still shows as one.
            self.stuck_snapshot, self.snapshot_turn, self.left_count = self.perception.current, self.turn, 0
        for label in labels[1:]:
            self.queue.append((label, REST))
        return labels[0], action

    def finish(self, experiment: dict, values: list[float], obs) -> None:
        kind, name, baseline = experiment["kind"], experiment["name"], experiment["baseline"]
        if kind == "test":
            rest = max(values[1:])                                   # the busier of its own rest turns
            gain = values[0] - rest
            self.notes["test"] = {"key": name, "gain": round(gain, 4)}
            if gain >= max(EFFECT_MIN, EFFECT_SHARE * rest):
                self.mode, self.cooldown, self.test_queue = "PLAY", COOLDOWN_TURNS, []   # quiet, but alive
                if not self.probed:
                    self.start_probe()                               # alive and responsive: probe now
            elif not self.test_queue:
                self.enter_unstick(obs)
        elif kind == "unstick":
            gain = max(values) - baseline                                # a screen change can take a moment
            if gain >= UNSTUCK_MIN:
                self.unstuck(name, experiment["action"], obs, gain)
        elif kind == "probe":
            rest = values[1]
            self.probe_effects[name] = values[0] - rest
            self.probe_floors[name] = max(EFFECT_MIN, EFFECT_SHARE * rest)

    def enter_unstick(self, obs) -> None:
        """Stuck. If the last way out only led back here, try it last from now on."""
        self.mode, self.candidates = "UNSTICK", []
        if self.mode_before_test != "UNSTICK":
            self.unstick_rounds = 0                                  # a fresh stuck spell
        if self.last_way_out and obs.elapsed_s - self.last_way_out[1] < RESTUCK_S:
            name = self.last_way_out[0]
            self.demoted.add(name)
            print(f"  stuck again {obs.elapsed_s - self.last_way_out[1]:.1f} s after {name}: trying it last")
        if self.mode_before_test == "UNSTICK":
            self.candidates = self.unstick_candidates(obs)           # the re-test failed: next round
            self.unstick_rounds += 1

    def unstuck(self, name: str, action: Action | None, obs, gain: float | None = None,
                how: str | None = None) -> None:
        """A way out worked: remember it for next time, then probe (once per game) or play."""
        how = how or (f"gain {gain:.3f}" if gain is not None else "the screen came alive afterwards")
        print(f"  unstuck at {obs.elapsed_s:.1f} s by {name} ({how})")
        self.last_way_out_before = self.last_way_out[0] if self.last_way_out else None
        self.last_way_out = (name, obs.elapsed_s)
        self.stuck_snapshot, self.left_count = None, 0
        self.notes["unstuck_by"] = name
        if action is None:                                           # credit the last candidate tried
            action = self.tried_actions.get(name)
        if action is not None:
            self.successes = [s for s in self.successes if s[0] != name]
            self.successes.insert(0, (name, action))
        if name != self.last_way_out_before:
            self.demoted.discard(name)                               # it worked on a different screen
        self.candidates, self.last_tried = [], None
        # Back to playing. Don't probe yet: a way out can lead to another menu (R in Blarglike
        # returns to the title screen). PLAY probes once the game is confirmed live.
        self.mode, self.cooldown = "PLAY", 0

    def start_probe(self) -> None:
        self.mode, self.probed = "PROBE", True
        self.probes = self.probe_list()

    def probe_list(self) -> list[str]:
        keys = list(self.text_keys)
        keys += [k for k in PROBE_EXTRAS if k not in keys]
        return [k for k in keys if k not in self.blocked][:MAX_PROBES]

    def finish_probe(self) -> None:
        found = [k for k, gain in self.probe_effects.items() if gain >= self.probe_floors.get(k, EFFECT_MIN)]
        self.play_keys = list(dict.fromkeys(self.text_keys + found)) or self.play_keys
        print(f"  probe: {', '.join(f'{k} {g:+.3f}' for k, g in self.probe_effects.items())}")
        print(f"  play keys: {self.play_keys}")
        self.notes["play_keys"] = self.play_keys
        self.mode, self.cooldown = "PLAY", COOLDOWN_TURNS

    def unstick_candidates(self, obs) -> list[tuple[str, Action]]:
        """Ways out of a menu or end screen, most likely first. Buttons come top first (find_buttons
        sorts them), so a title menu's PLAY is tried before SETTINGS or CREDITS. Ways out that led
        straight back to being stuck go to the very end: on another screen the same spot can be
        a different button (Cavebots' OK on Defeat is CREDITS on the title menu)."""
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
        later = [c for c in candidates if c[0] in self.demoted]
        candidates = [c for c in candidates if c[0] not in self.demoted] + later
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
            # Mostly where the screen has been changing (the player, bots, enemies): clicks on
            # empty scenery rarely do anything. Otherwise somewhere in the middle 80%.
            spot = self.perception.hotspot(self.rng) if self.rng.random() < P_HOT else None
            fx, fy = spot or (self.rng.uniform(0.1, 0.9), self.rng.uniform(0.1, 0.9))
            x, y = min(w - 1, int(w * fx)), min(h - 1, int(h * fy))
            self.perception.clicked(fx, fy)
            self.notes["click"] = "hot" if spot else "anywhere"
            if self.hold_mouse:
                frames = self.rng.randint(4, 12)
                return Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": x, "y": y,
                                                      "duration_frames": frames},
                                                     {"keys": [], "duration_frames": 0}]})
            if self.right_click and self.rng.random() < P_RIGHT:
                return Action("click", {"x": x, "y": y, "button": "right"})
            return Action("click", {"x": x, "y": y})
        if len(self.play_keys) >= 2 and self.rng.random() < P_PAIR:
            keys = self.rng.sample(self.play_keys, 2)
        else:
            keys = [self.rng.choice(self.play_keys)]
        return hold(keys, self.rng.randint(2, 8))