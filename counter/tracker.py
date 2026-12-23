"""A from-scratch multi-object tracker: Kalman filter + Hungarian matching,
with ByteTrack-style two-stage association.

Why two stages? When a person is partly hidden, the detector's confidence
drops. Throwing low-confidence boxes away breaks the track; using them for
*new* tracks creates false people. ByteTrack's idea: first match tracks to
confident boxes, then let the still-unmatched tracks try the low-confidence
boxes, and only start new tracks from confident ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4), boxes as x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class KalmanBox:
    """Constant-velocity Kalman filter on (cx, cy, aspect, height) and their velocities.

    Noise scales with box height, as in DeepSORT/ByteTrack: a 400-px-tall
    person near the camera moves more pixels per frame than a 40-px one far away.
    """

    _F = np.eye(8)
    _F[:4, 4:] = np.eye(4)
    _H = np.eye(4, 8)

    def __init__(self, box: np.ndarray):
        z = self.to_z(box)
        self.x = np.r_[z, np.zeros(4)]
        h = z[3]
        self.P = np.diag(np.square([2 * 0.05 * h, 2 * 0.05 * h, 1e-2, 2 * 0.05 * h,
                                    10 * 0.00625 * h, 10 * 0.00625 * h, 1e-5, 10 * 0.00625 * h]))

    @staticmethod
    def to_z(b: np.ndarray) -> np.ndarray:
        w, h = b[2] - b[0], b[3] - b[1]
        return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])

    def box(self) -> np.ndarray:
        cx, cy, a, h = self.x[:4]
        w = a * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self) -> None:
        h = self.x[3]
        q = np.square([0.05 * h, 0.05 * h, 1e-2, 0.05 * h, 0.00625 * h, 0.00625 * h, 1e-5, 0.00625 * h])
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + np.diag(q)

    def update(self, box: np.ndarray) -> None:
        h = self.x[3]
        R = np.diag(np.square([0.05 * h, 0.05 * h, 1e-1, 0.05 * h]))
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (self.to_z(box) - self._H @ self.x)
        self.P = (np.eye(8) - K @ self._H) @ self.P


@dataclass
class Track:
    track_id: int
    kf: KalmanBox
    score: float
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    history: list = field(default_factory=list)  # (frame, x1, y1, x2, y2)

    @property
    def box(self) -> np.ndarray:
        return self.kf.box()


@dataclass
class TrackerConfig:
    high_thresh: float = 0.5   # confident detections
    low_thresh: float = 0.1    # below this, ignore entirely
    new_track_thresh: float = 0.6
    match_iou: float = 0.2     # first-stage minimum IoU
    low_match_iou: float = 0.5  # second stage is stricter
    max_age: int = 30          # frames a lost track is kept (1 s at 30 fps)
    min_hits: int = 3          # frames before a track is reported
    two_stage: bool = True     # ablation switch: skip the low-confidence stage
    use_kalman: bool = True    # ablation switch: match against the last box instead of a prediction


class ByteTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self.next_id = 1
        self.frame = -1

    @staticmethod
    def _match(tracks: list[Track], boxes: np.ndarray, min_iou: float):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        iou = iou_matrix(np.array([t.box for t in tracks]), boxes)
        rows, cols = linear_sum_assignment(-iou)
        matches = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]
        mr, mc = {r for r, _ in matches}, {c for _, c in matches}
        return matches, [i for i in range(len(tracks)) if i not in mr], [j for j in range(len(boxes)) if j not in mc]

    def update(self, boxes: np.ndarray, scores: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """boxes: (N,4) x1y1x2y2, scores: (N,). Returns [(track_id, box)] for confirmed live tracks."""
        c = self.cfg
        self.frame += 1
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        hi, lo = scores >= c.high_thresh, (scores >= c.low_thresh) & (scores < c.high_thresh)

        for t in self.tracks:
            if c.use_kalman:
                t.kf.predict()
            t.age += 1
            t.time_since_update += 1

        # Stage 1: all tracks vs confident detections.
        hi_idx = np.flatnonzero(hi)
        m1, un_t, un_hi = self._match(self.tracks, boxes[hi_idx], c.match_iou)
        for ti, di in m1:
            self._update(self.tracks[ti], boxes[hi_idx[di]], scores[hi_idx[di]])

        # Stage 2: tracks left over (often occluded people) vs low-confidence detections.
        lo_idx = np.flatnonzero(lo) if c.two_stage else np.array([], dtype=int)
        rest = [self.tracks[i] for i in un_t]
        m2, _, _ = self._match(rest, boxes[lo_idx], c.low_match_iou)
        for ti, di in m2:
            self._update(rest[ti], boxes[lo_idx[di]], scores[lo_idx[di]])

        # New tracks only from confident, unmatched detections.
        for di in un_hi:
            j = hi_idx[di]
            if scores[j] >= c.new_track_thresh:
                t = Track(self.next_id, KalmanBox(boxes[j]), float(scores[j]))
                t.history.append((self.frame, *boxes[j]))
                self.tracks.append(t)
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= c.max_age]
        return [(t.track_id, t.box) for t in self.tracks
                if t.time_since_update == 0 and (t.hits >= c.min_hits or self.frame < c.min_hits)]

    def _update(self, t: Track, box: np.ndarray, score: float) -> None:
        if self.cfg.use_kalman:
            t.kf.update(box)
        else:
            t.kf = KalmanBox(box)  # no motion model: the track is just its last box
        t.hits += 1
        t.time_since_update = 0
        t.score = score
        t.history.append((self.frame, *box))
