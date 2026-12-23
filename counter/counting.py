"""Counting people from tracks: line crossings and unique visitors."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LineCounter:
    """Counts tracks whose foot point (bottom-centre of the box) crosses a line segment.

    The foot point is used because it is where the person actually stands;
    the box centre shifts with height and can cross a floor line too early.

    Hysteresis: a person standing *on* the line makes the foot point jitter
    back and forth by a few pixels, which a naive "sign changed" test counts as
    many crossings. Instead, each track has a confirmed side, which changes only
    once the foot point is more than `margin` x box-height away from the line
    on the other side. A crossing is counted when the confirmed side flips
    while the person is within the segment's extent. Each track counts at most
    once per direction.
    """

    a: tuple[float, float]
    b: tuple[float, float]
    margin: float = 0.1  # fraction of box height
    side: dict = field(default_factory=dict)
    counted: dict = field(default_factory=lambda: defaultdict(set))

    @staticmethod
    def foot(box) -> tuple[float, float]:
        return ((box[0] + box[2]) / 2, box[3])

    def _geometry(self, p) -> tuple[float, float]:
        """(signed distance in px from the infinite line, position along the segment 0..1)."""
        ax, ay = self.a
        dx, dy = self.b[0] - ax, self.b[1] - ay
        length = float(np.hypot(dx, dy))
        dist = (dx * (p[1] - ay) - dy * (p[0] - ax)) / length
        t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / length ** 2
        return dist, t

    def update(self, tracks: list[tuple[int, np.ndarray]]) -> list[tuple[int, str]]:
        events = []
        for tid, box in tracks:
            dist, t = self._geometry(self.foot(box))
            if abs(dist) < self.margin * (box[3] - box[1]):
                continue  # inside the dead band around the line: no decision
            new_side = 1 if dist > 0 else -1
            old_side = self.side.get(tid)
            self.side[tid] = new_side
            if old_side is None or old_side == new_side or not 0 <= t <= 1:
                continue
            direction = "in" if new_side > 0 else "out"
            if tid not in self.counted[direction]:
                self.counted[direction].add(tid)
                events.append((tid, direction))
        return events

    @property
    def counts(self) -> dict[str, int]:
        return {"in": len(self.counted["in"]), "out": len(self.counted["out"]),
                "total": len(self.counted["in"]) + len(self.counted["out"])}


def unique_count(track_lengths: dict[int, int], min_frames: int = 10) -> int:
    """Number of distinct people, ignoring tracks shorter than `min_frames`
    (brief false detections). Overcounts when a tracker loses and re-acquires
    the same person under a new ID, which is why ID switches matter."""
    return sum(1 for n in track_lengths.values() if n >= min_frames)


def count_from_tracks(per_frame: list[list[tuple[int, np.ndarray]]], line=None, min_frames: int = 10) -> dict:
    lengths: dict[int, int] = defaultdict(int)
    lc = LineCounter(tuple(line[0]), tuple(line[1])) if line else None
    for tracks in per_frame:
        for tid, _ in tracks:
            lengths[tid] += 1
        if lc:
            lc.update(tracks)
    out = {"unique": unique_count(lengths, min_frames)}
    if lc:
        out["line"] = lc.counts
    return out
