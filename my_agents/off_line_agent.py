"""Agent 3 (version 4): a hand-written policy for the sample game `off_line`.

What the game is, as measured from three recordings:
  - The line is vertical and never moves: it stays at the centre column (x about 255).
  - The player is a 32 x 32 square near the bottom. It is blue while on the line and
    purple while off it. Its coloured part shrinks from the top as health drops.
  - Health drains only while off the line, does not recover on the line, and runs
    out after about 2.5 s off it in total. Blue squares restore it.
  - Holding an arrow moves the player about 12 px per game frame (about 240 px/s).
  - Orange and blue squares fall straight down at about 225 px/s.
  - The score is one point per 1/6 s on the line (see score_reader_off_line.py).

The policy, every turn (version 4):
  1. Title screen -> press Space.
  2. Otherwise    -> plan_target() picks the best spot the player can reach safely:
                     under a blue square if health is low and one lands near the line,
                     else on the line, else the safe spot nearest the line.
                     Then tap towards it.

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

Version 4, after watching version 3 (it dodged left into a 42 px gap between two
squares, jittered there in 12 px steps, and was clipped):
  - Rules 2 to 4 are replaced by a small planner, plan_target(). Every turn it scores
    each spot the player can reach (they lie on a 12 px grid, the size of one frame's
    movement), using every orange square on screen, not just the nearest:
      safe      no square is falling past the player's rows at that spot, or at any spot
                on the way, while the player is there (or within SAFE_HOLD_S of arriving)
      on line   the player's box still covers the line (3 spots: centre and +-12 px)
      cheap     close to where the player is going to be anyway
    It takes the best safe spot: on the line if possible, else the safe spot nearest
    the line; if nowhere is safe, the spot hit last.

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
REPLY_DELAY_S = 0.2             # a reply starts moving the player one grid point (200 ms) later
SAFE_HOLD_S = 0.6               # a target must stay clear this long after the player arrives (or after now, to stay)
PATH_MARGIN_S = 0.05            # a spot on the way must stay clear until the player has crossed it (one frame)
LINE_X_GUESS = 255              # the line's column, if it can't be seen this turn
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


def falling_squares(game: np.ndarray, player) -> list[tuple[int, int, int, int]]:
    """Orange squares that have not yet passed the player: (x0, x1, top_y, bottom_y)."""
    py1 = player[3]
    return [(ox0, ox1, oy0, oy1) for ox0, oy0, ox1, oy1, area in _components(game, ORANGE, tol=40)
            if area >= MIN_SQUARE_AREA and oy0 < py1]


def blocked_windows(squares, centre_x: float, player_top: float, player_bottom: float):
    """When a player standing at centre_x would be inside a square: (start_s, end_s) per square.
    A square blocks a spot only while it falls past the player's rows, not before or after."""
    half = PLAYER_SIZE / 2
    windows = []
    for ox0, ox1, top, bottom in squares:
        if ox0 - CLEARANCE_PX < centre_x + half and ox1 + CLEARANCE_PX > centre_x - half:
            start = max(0.0, (player_top - bottom) / FALL_PX_PER_S)
            end = (player_bottom - top) / FALL_PX_PER_S
            if end > 0:
                windows.append((start, end))
    return windows


def first_clash(squares, centre_x, player_top, player_bottom, t0, t1) -> float | None:
    """The earliest moment in [t0, t1] that a player at centre_x would be inside a square, or None."""
    clashes = [max(start, t0) for start, end in blocked_windows(squares, centre_x, player_top, player_bottom)
               if start < t1 and end > t0]
    return min(clashes) if clashes else None


def plan_target(squares, from_x: float, player_top: float, player_bottom: float, line_x: float,
                width: int, pickup_x: float | None = None) -> tuple[float, str]:
    """Pick where the player should be: (target centre x, reason).

    Candidates are the spots reachable in whole frames of movement (12 px apart). The
    player waits REPLY_DELAY_S for the reply to start, then moves one spot per frame.
    A plan is safe if no square overlaps the player on any spot it crosses, while it
    crosses it, nor at the target for SAFE_HOLD_S after arriving. Among safe plans: a
    blue square's spot if one is given, else a spot on the line, else the safe spot
    nearest the line. If none is safe, the plan whose first clash comes latest."""
    half = PLAYER_SIZE / 2
    frame_s = 1 / 20
    steps_left = int((from_x - half) // PX_PER_FRAME)
    steps_right = int((width - half - from_x) // PX_PER_FRAME)
    safe, best_unsafe = [], None
    for k in range(-steps_left, steps_right + 1):
        step = 1 if k > 0 else -1
        clash = None
        for j in range(step, k, step) if k else []:            # the spots crossed on the way
            t = REPLY_DELAY_S + abs(j) * frame_s
            c = first_clash(squares, from_x + j * PX_PER_FRAME, player_top, player_bottom,
                            t - frame_s, t + PATH_MARGIN_S)
            if c is not None:
                clash = c
                break
        x = from_x + k * PX_PER_FRAME
        if clash is None:
            arrive = REPLY_DELAY_S + abs(k) * frame_s if k else 0.0
            clash = first_clash(squares, x, player_top, player_bottom, max(0.0, arrive - frame_s),
                                arrive + SAFE_HOLD_S)
        if clash is None:
            safe.append(x)
        elif best_unsafe is None or clash > best_unsafe[1] or (clash == best_unsafe[1] and abs(k) < abs(best_unsafe[0] - from_x) / PX_PER_FRAME):
            best_unsafe = (x, clash)
    if not safe:
        return best_unsafe[0], "brace"                           # boxed in: delay the hit as long as possible
    if pickup_x is not None:
        near_pickup = [x for x in safe if abs(x - pickup_x) <= half - 2]
        if near_pickup:
            return min(near_pickup, key=lambda x: abs(x - from_x)), "heal"
    on_line = [x for x in safe if x - half <= line_x < x + half]
    if on_line:
        return min(on_line, key=lambda x: abs(x - from_x)), "line"
    return min(safe, key=lambda x: (abs(x - line_x), abs(x - from_x))), "wait"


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

        # 2-4. Plan: the best safe spot -- under a blue square if health is low, else on the line.
        squares = falling_squares(game, shifted)
        pickup = None if health >= HEAL_BELOW else reachable_pickup(game, shifted, line_cx)
        target, why = plan_target(squares, player_cx, shifted[1], shifted[3], line_cx, game.shape[1], pickup)
        danger = blocked_windows(squares, player_cx, shifted[1], shifted[3])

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