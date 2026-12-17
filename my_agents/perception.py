"""Phase 2: game-independent perception -- how much the screen changes, which of the
agent's actions caused it, and where the buttons are.

Nothing in here knows any particular game. Three pieces:

  change(a, b)        the share of pixels that changed between two small greyscale
                      thumbnails (0.0 to 1.0). Cheap enough to run every turn.
  find_buttons(jpeg)  boxes that look like on-screen buttons (PLAY, OK, ...), as
                      click targets for getting past menus and end screens.
  Perception          remembers the actions the agent sent and credits each grid
                      window's screen change to the action that was running then.

Why the crediting matters: a reply takes effect one grid point after the observation
it answers, and runs during the next 4 frames. Those frames end at the observation after
that. So the change between the screens at turns k - 1 and k was caused by the action
sent at turn k - 2. (This assumes the agent replies within about 150 ms, as
these agents do; a slower agent would shift it.)

Measured on the four sample games (largest change in any 0.2 s window):
  menus and end screens          0 - 1.8 %   (Asteroid Capitalist's asteroids drift)
  Blarglike while playing        0.6 - 0.8 % (one small step per key press)
  real-time play                 3 - 13 %
So "stuck" cannot mean "the screen is quiet". It has to mean "my actions make no
difference", which is what the experiments in general_agent.py test.

Run it on a finished run to see how the general agent spent its turns:
    python perception.py runs/<run>/<game>
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

THUMB_WIDTH = 160        # thumbnails for change(): small is fast and ignores JPEG noise
CHANGE_LEVEL = 20        # a pixel counts as changed if its grey level moves by more than this
HEAT_DECAY = 0.8         # the heat map forgets about half of what it saw within 3 turns (0.6 s)
OWN_CLICK_RADIUS = 0.08  # ignore changes this close to our own clicks (share of screen width) ...
OWN_CLICK_TURNS = 10     # ... for 2 s: cursors, selection boxes and "can't dig here" tooltips
HOT_MARGIN = 0.1         # only look for hot spots in the middle 80%: edges hold scores and menus


def thumb(jpeg: bytes) -> np.ndarray:
    """A small greyscale thumbnail of a JPEG frame."""
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    height = max(1, round(grey.shape[0] * THUMB_WIDTH / grey.shape[1]))
    return cv2.resize(grey, (THUMB_WIDTH, height), interpolation=cv2.INTER_AREA)


def change(a: np.ndarray, b: np.ndarray) -> float:
    """The share of pixels that changed between two thumbnails."""
    return float((cv2.absdiff(a, b) > CHANGE_LEVEL).mean())


def window_change(obs) -> float | None:
    """How much the screen changed during the grid window just before this observation:
    the first frame of obs.frames against the last. None if there is only one frame."""
    frames = obs.frames or []
    if len(frames) < 2:
        return None
    return change(thumb(frames[0][1]), thumb(frames[-1][1]))


def _border_coverage(edges: np.ndarray, x: int, y: int, w: int, h: int, band: int = 2) -> float:
    """How completely a box's outline is drawn: for each side, the longest unbroken run of
    edge pixels along it as a share of the side's length; the weakest side counts.
    A button has a continuous outline; a word only looks box-shaped once its letters
    merge, and the gaps between letters break every side."""
    def longest_run(present: np.ndarray) -> float:
        best = run = 0
        for hit in present:
            run = run + 1 if hit else 0
            best = max(best, run)
        return best / len(present) if len(present) else 0.0
    sides = [
        (edges[max(0, y - band):y + band + 1, x:x + w] > 0).any(axis=0),               # top
        (edges[max(0, y + h - 1 - band):y + h + band, x:x + w] > 0).any(axis=0),       # bottom
        (edges[y:y + h, max(0, x - band):x + band + 1] > 0).any(axis=1),               # left
        (edges[y:y + h, max(0, x + w - 1 - band):x + w + band] > 0).any(axis=1),       # right
    ]
    return min(longest_run(side) for side in sides)


def find_buttons(jpeg: bytes, max_buttons: int = 8) -> list[tuple[int, int]]:
    """Centres (x, y), in image pixels, of boxes that look like buttons: rectangles of a
    button's proportions, with a continuous drawn outline and something (usually text)
    inside. Top first. Tested on the four sample games: it finds Asteroid Capitalist's
    PLAY and every Cavebots menu button, and nothing on Blarglike or Off Line screens."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    scale = 2                                               # REDUCED_2 halves both sides
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = grey.shape
    edges = cv2.Canny(grey, 40, 120)
    closed = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (0.04 * width <= w <= 0.5 * width and 0.02 * height <= h <= 0.15 * height):
            continue                                        # not a button's size
        if not 1.8 <= w / h <= 12:
            continue                                        # not a button's shape
        if cv2.contourArea(contour) < 0.6 * w * h:
            continue                                        # not a closed rectangle
        inner = edges[y + 3:y + h - 3, x + 3:x + w - 3]
        if inner.size == 0 or not 0.01 <= (inner > 0).mean() <= 0.45:
            continue                                        # empty, or a busy patch of scenery
        if _border_coverage(edges, x, y, w, h) < 0.8:
            continue                                        # no drawn outline: a word, not a button
        boxes.append((x, y, w, h))
    # Keep the outermost of nested or overlapping boxes, biggest first.
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        if all(not (kx <= cx <= kx + kw and ky <= cy <= ky + kh) for kx, ky, kw, kh in kept):
            kept.append((x, y, w, h))
    kept = kept[:max_buttons]
    kept.sort(key=lambda b: (b[1], b[0]))                  # top first: PLAY usually heads a menu
    return [(int((x + w / 2) * scale), int((y + h / 2) * scale)) for x, y, w, h in kept]


class Perception:
    """Credits each grid window's screen change to the action that caused it.

    Call sent(label) every turn with a short name for the action just returned, and
    observe(obs) at the start of every turn. results[label] then holds the screen changes
    measured while that action ran."""

    LAG = 2      # a change seen at turn k comes from the action sent at turn k - 2

    def __init__(self, keep: int = 50) -> None:
        self.labels: deque[str | None] = deque(maxlen=self.LAG + 1)
        self.recent: deque[float] = deque(maxlen=keep)      # the latest window changes, newest last
        self.results: dict[str, list[float]] = {}
        self.current: np.ndarray | None = None              # the latest screen, as a thumbnail
        self.heat: np.ndarray | None = None                 # where the screen has been changing lately
        self.own_clicks: list[list[float]] = []             # [x share, y share, turns left]

    def reset(self) -> None:
        self.labels.clear()
        self.recent.clear()
        self.results.clear()
        self.current = None
        self.heat = None
        self.own_clicks = []

    def observe(self, obs) -> float | None:
        # The change over the last grid window: this screen against the previous turn's.
        # (First against last of obs.frames would miss a move made in one jump at the very
        # start of the window, as turn-based games do: all four frames would show it.)
        previous, self.current = self.current, thumb(obs.image)
        if previous is not None and previous.shape == self.current.shape:
            value = change(previous, self.current)
            self._add_heat(previous, self.current)
        else:
            value = window_change(obs)
        if value is not None:
            self.recent.append(value)
            if len(self.labels) == self.LAG and self.labels[0] is not None:
                self.results.setdefault(self.labels[0], []).append(value)
        return value

    def _add_heat(self, previous: np.ndarray, current: np.ndarray) -> None:
        mask = (cv2.absdiff(previous, current) > CHANGE_LEVEL).astype(np.float32)
        h, w = mask.shape
        for click in self.own_clicks:                       # not the changes our own clicks made
            cv2.circle(mask, (int(click[0] * w), int(click[1] * h)), int(OWN_CLICK_RADIUS * w), 0, -1)
            click[2] -= 1
        self.own_clicks = [c for c in self.own_clicks if c[2] > 0]
        if self.heat is None or self.heat.shape != mask.shape:
            self.heat = np.zeros_like(mask)
        self.heat *= HEAT_DECAY
        self.heat += mask

    def clicked(self, x_share: float, y_share: float) -> None:
        """Tell perception where the agent clicked (as shares of width and height)."""
        self.own_clicks.append([x_share, y_share, OWN_CLICK_TURNS])

    def hotspot(self, rng) -> tuple[float, float] | None:
        """A spot where the screen has been changing lately, picked at random in proportion
        to how much (as shares of width and height), or None if nothing has moved there."""
        if self.heat is None:
            return None
        h, w = self.heat.shape
        y0, y1, x0, x1 = int(HOT_MARGIN * h), int((1 - HOT_MARGIN) * h), int(HOT_MARGIN * w), int((1 - HOT_MARGIN) * w)
        inner = self.heat[y0:y1, x0:x1]
        total = float(inner.sum())
        if total < 3.0:                                     # a few pixels' worth: nothing is moving
            return None
        index = int(np.searchsorted(np.cumsum(inner, axis=None), rng.random() * total))
        row, col = divmod(min(index, inner.size - 1), inner.shape[1])
        return (x0 + col + rng.random()) / w, (y0 + row + rng.random()) / h

    def sent(self, label: str | None) -> None:
        if len(self.labels) == self.LAG:
            self.labels.popleft()
        self.labels.append(label)

    def differs_from(self, snapshot: np.ndarray | None) -> float:
        """How different the latest screen is from an earlier one (0 if either is missing).
        Unlike the window changes, this catches slow changes: a fade, an intro, a new level."""
        if snapshot is None or self.current is None or snapshot.shape != self.current.shape:
            return 0.0
        return change(self.current, snapshot)

    def busy_turns(self, turns: int, level: float) -> int:
        """How many of the last `turns` windows changed by at least `level`."""
        return sum(1 for value in list(self.recent)[-turns:] if value >= level)

    def activity(self, turns: int) -> float:
        """The largest change in the last `turns` windows (0 if none yet)."""
        recent = list(self.recent)[-turns:]
        return max(recent) if recent else 0.0

    def effect(self, label: str) -> float | None:
        """The latest change measured while `label` ran, or None if not measured yet."""
        values = self.results.get(label)
        return values[-1] if values else None


def summarize(game_folder: Path) -> None:
    """How a general_agent run spent its turns, from steps.jsonl."""
    steps = [json.loads(line) for line in (game_folder / "steps.jsonl").read_text().splitlines() if line.strip()]
    modes: dict[str, int] = {}
    unsticks = []
    for step in steps:
        meta = step.get("meta") or {}
        mode = meta.get("mode", "?")
        modes[mode] = modes.get(mode, 0) + 1
        if meta.get("unstuck_by"):
            unsticks.append((step.get("elapsed_s"), meta["unstuck_by"]))
    total = sum(modes.values()) or 1
    print(f"{len(steps)} turns: " + ", ".join(f"{m} {100 * n / total:.0f}%" for m, n in sorted(modes.items())))
    for elapsed, how in unsticks:
        print(f"  unstuck at {elapsed:.1f} s by {how}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python perception.py runs/<run>/<game>")
    summarize(Path(sys.argv[1]))