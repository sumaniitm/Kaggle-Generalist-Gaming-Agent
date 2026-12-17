"""Agent 3 (version 3): a hand-written policy for the sample game `off_line`.

What the game is, as measured from three recordings:
  - The line is vertical and never moves: it stays at the centre column (x about 255).
  - The player is a 32 x 32 square near the bottom. It is blue while on the line and
    purple while off it. Its coloured part shrinks from the top as health drops.
  - Health drains only while off the line, does not recover on the line, and runs
    out after about 2.5 s off it in total. Blue squares restore it.
  - Holding an arrow moves the player about 12 px per game frame (about 240 px/s).
  - Orange and blue squares fall straight down at about 225 px/s.
  - The score is one point per 1/6 s on the line (see score_reader_off_line.py).

The policy, every turn, first rule that applies:
  1. Title screen                                  -> press Space.
  2. An orange square is falling towards the player -> step sideways just far enough.
  3. Health is low and a blue square will land near the line -> move under it.
  4. Otherwise                                      -> steer onto the line.

What changed from version 1, and why:
  - Latency compensation. A reply takes effect one grid point after the observation
    it answers, and the next observation is drawn before that reply has moved the
    player. Version 1 saw "not moved yet", tapped again, and doubled every move: the
    player swung about 50 px either side of the line and lost health on each swing.
    Version 2 remembers the move it has sent but cannot see yet (pending_dx) and
    steers from where the player WILL be.
  - Taps last at most one grid window (4 frames, 48 px), because the next reply
    replaces whatever is left of the running tap.
  - Rule 3 is new: collect blue squares when health is low (Suman's idea).

Version 3, after watching version 2 (every life ended the same way, at 8.1 s):
  - Don't return to the line while a square is still falling onto it. Version 2 only
    checked whether the player's current spot was safe, so it stepped back under the
    square it had just dodged. Now it waits beside the line until the line is clear.
  - Ignore orange fragments (patches under MIN_SQUARE_AREA): the pieces of a square that
    already landed were being dodged as if they were new squares.

On any other game (hidden games carry no game_id) it hands over to keys_agent.py.
Needs score_reader_off_line.py and keys_agent.py in the same folder.

Run it:
    GGA_HEADLESS=1 python -m gga.runner --game off_line --agent ../my_agents/off_line_agent.py --minutes 2
    python ../my_agents/score_reader_off_line.py runs/<run>/off_line
"""
from __future__ import annotations

import cv2
import numpy as np

from gga.protocol import Action
from keys_agent import Agent as KeysAgent
from score_reader_off_line import classify, find_game_area

GAME_ID = "off_line"

PLAYER_ON = (30, 144, 254)      # the player's colour on the line (blue); pickups share it
PLAYER_OFF = (106, 89, 205)     # the player's colour off the line (purple)
ORANGE = (240, 160, 0)          # the squares to avoid
PLAYER_SIZE = 32                # px, a square

PX_PER_FRAME = 12               # player speed while an arrow is held
FRAMES_PER_TURN = 4             # one grid window: the next reply replaces the rest of a tap
FALL_PX_PER_S = 225             # how fast squares fall
DEADBAND_PX = 4                 # close enough: do not move
DANGER_PX = 160                 # react to an orange square this far above the player (about 0.7 s away)
CLEARANCE_PX = 6                # gap to leave between the player and a passing square
MIN_SQUARE_AREA = 120           # smaller orange patches are fragments of a square that already landed
HEAL_BELOW = 0.75               # go for blue squares only when health is below this share
SEEK_RANGE_PX = 64              # only blue squares landing this close to the line are worth the detour
TOP_HUD_PX = 60                 # the score digits (also blue) live above this height


def _components(game: np.ndarray, colour: tuple[int, int, int], tol: int = 45):
    """Bounding boxes (x0, y0, x1, y1, area) of the patches of one colour."""
    mask = (np.abs(game - np.array(colour, dtype=np.int16)).max(axis=2) < tol).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(x, y, x + w, y + h, area) for x, y, w, h, area in stats[1:count]]


def find_player(game: np.ndarray):
    """The player's box (x0, y0, x1, y1) in game-area pixels, or None.
    Told apart from pickups (about 14 px wide) and the line (4 px wide) by its width."""
    best = None
    for colour in (PLAYER_ON, PLAYER_OFF):
        for x0, y0, x1, y1, area in _components(game, colour):
            if 26 <= x1 - x0 <= 40 and area >= 100 and (best is None or area > best[4]):
                best = (x0, y0, x1, y1, area)
    return None if best is None else best[:4]


def threats(game: np.ndarray, player) -> list[tuple[int, int]]:
    """Horizontal extents (x0, x1) of orange squares that will hit the player if it stays put:
    above it (or level with it), within DANGER_PX, and overlapping its column."""
    px0, py0, px1, py1 = player
    found = []
    for ox0, oy0, ox1, oy1, area in _components(game, ORANGE, tol=40):
        if area < MIN_SQUARE_AREA:
            continue                                         # a fragment from a square that already hit
        coming = oy1 > py0 - DANGER_PX and oy0 < py1          # falling into the player's rows
        in_column = ox0 - CLEARANCE_PX < px1 and ox1 + CLEARANCE_PX > px0
        if coming and in_column:
            found.append((ox0, ox1))
    return found


def reachable_pickup(game: np.ndarray, player, line_cx: float) -> float | None:
    """The x of the blue square the player can get under first, if one lands near the line."""
    px0, py0, px1, py1 = player
    cx = (px0 + px1) / 2
    best = None
    for bx0, by0, bx1, by1, area in _components(game, PLAYER_ON):
        if not (8 <= bx1 - bx0 <= 22 and 40 <= area <= 400 and by0 > TOP_HUD_PX and by1 < py0):
            continue                                         # not a falling pickup above the player
        bx = (bx0 + bx1) / 2
        if abs(bx - line_cx) > SEEK_RANGE_PX:
            continue                                         # too long a detour off the line
        time_to_land = (py0 - by1) / FALL_PX_PER_S
        time_to_reach = abs(bx - cx) / (PX_PER_FRAME * 20)
        if time_to_reach <= time_to_land and (best is None or time_to_land < best[0]):
            best = (time_to_land, bx)
    return None if best is None else best[1]


def dodge_target(danger: list[tuple[int, int]], player_cx: float, width: int) -> float:
    """The nearest player centre that clears every threatening square."""
    left = min(x0 for x0, _ in danger) - CLEARANCE_PX - PLAYER_SIZE / 2
    right = max(x1 for _, x1 in danger) + CLEARANCE_PX + PLAYER_SIZE / 2
    options = [t for t in (left, right) if PLAYER_SIZE / 2 <= t <= width - PLAYER_SIZE / 2]
    if not options:
        return player_cx                                     # boxed in: stay
    return min(options, key=lambda t: abs(t - player_cx))


def tap_frames(error_px: float) -> int:
    """Signed number of frames to hold an arrow (+ right, - left) to close error_px; 0 if close enough.
    At most one grid window: the next reply replaces whatever is left of a longer tap."""
    if abs(error_px) <= DEADBAND_PX:
        return 0
    frames = int(min(FRAMES_PER_TURN, max(1, round(abs(error_px) / PX_PER_FRAME))))
    return frames if error_px > 0 else -frames


class Agent:
    def __init__(self) -> None:
        self.fallback = KeysAgent()     # for every game other than off_line
        self.area = None                # the game area within obs.image
        self.last_elapsed = float("inf")
        self.pending_dx = 0.0           # movement already sent but not yet visible on screen
        self.turn = 0

    def step(self, obs, tools) -> Action:
        if obs.info.get("game_id") != GAME_ID:
            return self.fallback.step(obs, tools)

        if obs.elapsed_s < self.last_elapsed:                # a new game: start fresh
            self.area, self.turn, self.pending_dx = None, 0, 0.0
            print(f"off_line: {obs.info.get('controls')!r}")
        self.last_elapsed = obs.elapsed_s
        self.turn += 1

        last = obs.last_action or {}
        if last and not last.get("ok", True):
            print(f"  turn {self.turn}: refused {last.get('tool')}: {last.get('error')}")
            self.pending_dx = 0.0                            # a refused reply moved nothing

        rgb = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        if self.area is None:
            self.area = find_game_area(rgb)
        state, line_x = classify(rgb, self.area)

        # 1. Title screen: start again straight away.
        if state == "menu":
            self.pending_dx = 0.0
            return Action("press_key", {"key": "Space"}, meta={"state": "menu", "do": "Space"})
        if state == "other" or self.area is None:
            self.pending_dx = 0.0
            return Action("skip", meta={"state": state})

        x0, y0, x1, y1 = self.area
        game = rgb[y0:y1, x0:x1].astype(np.int16)
        player = find_player(game)
        if player is None:                                   # e.g. the death animation
            self.pending_dx = 0.0
            return Action("skip", meta={"state": state, "player": None})

        seen_cx = (player[0] + player[2]) / 2
        player_cx = seen_cx + self.pending_dx                # where it will be once the last tap has run
        shifted = (player[0] + self.pending_dx, player[1], player[2] + self.pending_dx, player[3])
        health = (player[3] - player[1]) / PLAYER_SIZE       # the coloured part shrinks with health
        line_cx = (line_x - x0) if line_x is not None else game.shape[1] / 2

        # 2. Dodge, 3. heal, or 4. go back to the line -- but only once the line is safe.
        danger = threats(game, shifted)
        half = PLAYER_SIZE / 2
        on_line_box = (line_cx - half, shifted[1], line_cx + half, shifted[3])
        line_danger = threats(game, on_line_box)             # squares that would hit it on the line
        pickup = None if danger or health >= HEAL_BELOW else reachable_pickup(game, shifted, line_cx)
        if danger:
            target, why = dodge_target(danger, player_cx, game.shape[1]), "dodge"
        elif line_danger:
            # Safe here, but not on the line yet: wait at the nearest spot that stays clear.
            target, why = dodge_target(line_danger, player_cx, game.shape[1]), "wait"
        elif pickup is not None:
            target, why = pickup, "heal"
        else:
            target, why = line_cx, "line"

        frames = tap_frames(target - player_cx)
        self.pending_dx = frames * PX_PER_FRAME              # visible only from the observation after next
        meta = {"state": state, "why": why, "seen_x": int(round(seen_cx)), "expected_x": int(round(player_cx)),
                "target_x": int(round(target)), "tap_frames": frames,
                "health": round(float(health), 2), "threats": len(danger)}

        if frames == 0:
            # In place. Release anything still held, so the player does not drift.
            if (obs.held or {}).get("keys"):
                return Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]}, meta=meta)
            return Action("skip", meta=meta)
        key = "ArrowRight" if frames > 0 else "ArrowLeft"
        return Action("sequence", {"steps": [{"keys": [key], "duration_frames": abs(frames)},
                                             {"keys": [], "duration_frames": 0}]}, meta=meta)