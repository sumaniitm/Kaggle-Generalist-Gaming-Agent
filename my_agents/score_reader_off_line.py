"""Phase 1: a score reader for the sample game `off_line`.

Local runs report no score, so this reads progress off the screen instead. It
classifies every frame into one of four states, from colours alone:

    menu   the title screen ("OFF LINE ... press space to start")
    on     playing, and the line is green: the player is on the line
    off    playing, and the line is purple: the player is off it (health drains)
    other  anything else (transitions, a blank frame)

From those states it reports each life (a run of play between title screens):
how long it lasted, how many seconds were spent on the line, and an estimated
game score.

Usage, after a run:
    python score_reader_off_line.py runs/<run>/off_line            # a runner game folder
    python score_reader_off_line.py path/to/recording.webm         # any recording
    python score_reader_off_line.py runs/<run>/off_line --timeline states.csv

It reads the video in the folder if there is one (every frame, most accurate),
otherwise the per-step images in frames/ (from --frames) timed by steps.jsonl.

Inside an agent, classify_jpeg(obs.image) gives the same state live, plus the
line's x position.

Needs: numpy, opencv-python (pip install numpy opencv-python).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Colours measured from a real off_line recording (RGB).
PEACH = (253, 220, 174)    # the game area's background
GREEN = (150, 200, 55)     # the line while the player is on it
PURPLE = (100, 85, 200)    # the line while the player is off it
BLUE = (25, 135, 240)      # the big "OFF LINE" title (also the score digit and pickups)

TOLERANCE = 45             # how far a pixel may be from a colour, per channel
LINE_FILL = 0.5            # a line column must cover at least half the game area's height
TITLE_FILL = 0.05          # the title fills about 18% of the top quarter; play stays under 2%

# The game adds one point for every 1/6 s on the line, rounded down. Calibrated on
# 16 lives across two recordings: floor(6 x seconds on the line) matched the "Score:"
# shown on the title screen for 15 of them and was one point low on the other (the
# video's 25 fps timing is only accurate to 0.04 s, i.e. about a quarter point).
SCORE_PER_SECOND_ON_LINE = 6.0


def _near(image: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    return (np.abs(image - np.array(colour, dtype=np.int16)).max(axis=2) < TOLERANCE)


def find_game_area(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """The game area's bounding box (x0, y0, x1, y1), found by its peach background.
    A recording has a white margin around it; obs.image does not."""
    peach = (np.abs(rgb.astype(np.int16) - np.array(PEACH)).max(axis=2) < 20)
    ys, xs = np.nonzero(peach)
    if len(xs) < 1000:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def classify(rgb: np.ndarray, area: tuple[int, int, int, int] | None = None) -> tuple[str, int | None]:
    """One frame (an RGB array) -> (state, line_x).

    line_x is the line's column in the image's own pixels (a click or steering
    target), or None when no line is visible. Pass `area` to skip finding the game
    area on every frame; it does not move within one source.
    """
    area = area or find_game_area(rgb)
    if area is None:
        return "other", None
    x0, y0, x1, y1 = area
    # Every second pixel is enough: the line is 4 pixels wide. int16 avoids overflow.
    game = rgb[y0:y1:2, x0:x1:2].astype(np.int16)
    height = game.shape[0]

    if _near(game[: height // 4], BLUE).mean() > TITLE_FILL:
        return "menu", None
    for state, colour in (("on", GREEN), ("off", PURPLE)):
        columns = _near(game, colour).sum(axis=0)
        if columns.max() > height * LINE_FILL:
            return state, x0 + 2 * int(columns.argmax())
    return "other", None


def classify_jpeg(jpeg: bytes, area: tuple[int, int, int, int] | None = None) -> tuple[str, int | None]:
    """classify() for obs.image (JPEG bytes), for use inside an agent."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return classify(bgr[:, :, ::-1], area)


# --- reading a whole run ------------------------------------------------------------

@dataclass
class Life:
    start_s: float
    end_s: float = 0.0
    on_s: float = 0.0          # seconds with the line green
    off_s: float = 0.0         # seconds with the line purple

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def estimated_score(self) -> int:
        # A small epsilon keeps 1.8333... from flooring to 10 through float rounding.
        return int(self.on_s * SCORE_PER_SECOND_ON_LINE + 1e-6)


@dataclass
class Report:
    seconds: dict[str, float] = field(default_factory=lambda: {"menu": 0.0, "on": 0.0, "off": 0.0, "other": 0.0})
    lives: list[Life] = field(default_factory=list)
    timeline: list[tuple[float, str, int | None]] = field(default_factory=list)


def _timed_frames_from_video(path: Path, every: int):
    """(seconds since the recording started, RGB frame), from a video file."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        sys.exit(f"cannot open {path}: is opencv-python installed with video support?")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    index = 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if index % every == 0:
            yield index / fps, bgr[:, :, ::-1], every / fps
        index += 1
    capture.release()


def _timed_frames_from_steps(folder: Path):
    """(game seconds, RGB frame, seconds until the next one), from frames/ and steps.jsonl."""
    steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines() if line.strip()]
    times = [(s["step"], s["elapsed_s"]) for s in steps]
    for (step, t), nxt in zip(times, times[1:] + [(None, None)]):
        image = folder / "frames" / f"{step:04d}.jpg"
        if not image.exists():
            continue
        bgr = cv2.imread(str(image))
        gap = (nxt[1] - t) if nxt[1] is not None else 0.2
        yield t, bgr[:, :, ::-1], max(0.0, gap)


def read_run(frames, offset_s: float = 0.0) -> Report:
    """Classify each timed frame and add the time up into states and lives.
    Each frame stands for the time until the next one."""
    report, area, life = Report(), None, None
    for t, rgb, duration in frames:
        t += offset_s
        if area is None:
            area = find_game_area(rgb)
        state, line_x = classify(rgb, area)
        report.seconds[state] += duration
        report.timeline.append((round(t, 3), state, line_x))
        if state == "menu":
            if life is not None:
                life.end_s = t
                report.lives.append(life)
                life = None
            continue
        if state in ("on", "off"):
            if life is None:
                life = Life(start_s=t)
            setattr(life, f"{state}_s", getattr(life, f"{state}_s") + duration)
            life.end_s = t + duration
    if life is not None:
        report.lives.append(life)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="a runner game folder, or a video file")
    parser.add_argument("--every", type=int, default=1, help="read every Nth video frame (faster, coarser)")
    parser.add_argument("--timeline", type=Path, help="also write each frame's state to this CSV")
    args = parser.parse_args()

    source, offset = args.source, 0.0
    if source.is_dir():
        episode = source / "episode.json"
        if episode.exists():   # recording time + video_start_s = game time
            offset = json.loads(episode.read_text()).get("video_start_s") or 0.0
        videos = sorted((source / "video").glob("*.webm")) if (source / "video").is_dir() else []
        if videos:
            frames, used = _timed_frames_from_video(videos[0], args.every), videos[0]
        elif (source / "frames").is_dir() and (source / "steps.jsonl").exists():
            frames, used, offset = _timed_frames_from_steps(source), source / "frames", 0.0
        else:
            sys.exit(f"no video/*.webm or frames/ + steps.jsonl in {source}")
    else:
        frames, used = _timed_frames_from_video(source, args.every), source

    report = read_run(frames, offset)
    print(f"read: {used}")
    total = sum(report.seconds.values()) or 1.0
    print("time by state: " + ", ".join(f"{k} {v:.1f} s ({100 * v / total:.0f}%)" for k, v in report.seconds.items()))
    print(f"lives: {len(report.lives)}")
    for i, life in enumerate(report.lives, 1):
        print(f"  life {i}: game time {life.start_s:6.1f}-{life.end_s:6.1f} s, lasted {life.length_s:5.1f} s, "
              f"on the line {life.on_s:5.1f} s, estimated score {life.estimated_score}")
    if report.lives:
        best = max(report.lives, key=lambda life: life.on_s)
        print(f"best life: on the line {best.on_s:.1f} s, estimated score {best.estimated_score} "
              f"(the game's Highscore; the harness keeps a run's best reading)")
        print(f"total on the line: {report.seconds['on']:.1f} s")

    if args.timeline:
        with args.timeline.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "state", "line_x"])
            writer.writerows(report.timeline)
        print(f"timeline: {args.timeline}")


if __name__ == "__main__":
    main()