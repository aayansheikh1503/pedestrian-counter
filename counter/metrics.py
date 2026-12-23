"""Tracking metrics (MOTA, IDF1, ID switches) via py-motmetrics.

Simplified protocol: ground truth = MOT17 'pedestrian' boxes that are not
flagged ignore; a prediction matches a GT box at IoU >= 0.5. The official
MOTChallenge kit additionally discards predictions that land on ignored
objects (static people, reflections...), so these numbers are slightly
pessimistic compared with leaderboard figures.
"""
from __future__ import annotations

import motmetrics as mm
import numpy as np

from .tracker import iou_matrix


def tracking_metrics(gt: list[list[tuple[int, np.ndarray]]], pred: list[list[tuple[int, np.ndarray]]]) -> dict:
    acc = mm.MOTAccumulator(auto_id=True)
    for g, p in zip(gt, pred):
        gb = np.array([b for _, b in g]).reshape(-1, 4)
        pb = np.array([b for _, b in p]).reshape(-1, 4)
        dist = 1 - iou_matrix(gb, pb)
        dist[dist > 0.5] = np.nan
        acc.update([i for i, _ in g], [i for i, _ in p], dist)
    s = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches", "precision", "recall"], name="x")
    r = s.loc["x"]
    return {"MOTA": round(float(r.mota), 3), "IDF1": round(float(r.idf1), 3), "ID_switches": int(r.num_switches),
            "det_precision": round(float(r.precision), 3), "det_recall": round(float(r.recall), 3)}
