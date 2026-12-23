"""Detect, track and count on the 7 MOT17 train sequences; compare with ground truth.

    python scripts/download_mot17.py          # ~800 MB into data/mot17
    python scripts/evaluate.py                # writes reports/results.json and reports/results.md

Detections are cached in cache/, so tracker changes re-run in seconds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from counter.counting import count_from_tracks  # noqa: E402
from counter.metrics import tracking_metrics  # noqa: E402
from counter.mot17 import MOT17, TRAIN_SEQUENCES  # noqa: E402
from counter.tracker import ByteTracker, TrackerConfig  # noqa: E402

VARIANTS = {
    "full (Kalman + two-stage)": TrackerConfig(),
    "no second stage": TrackerConfig(two_stage=False),
    "no Kalman (last box)": TrackerConfig(use_kalman=False),
}


def detections(ds: MOT17, seq: str, weights: str, imgsz: int) -> tuple[list, float]:
    cache = ROOT / "cache" / f"{Path(weights).stem}_{imgsz}_{seq}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["dets"]), float(z["fps"])
    from counter.detect import PersonDetector
    det = PersonDetector(weights, imgsz)
    out, t0 = [], time.time()
    for _, img in ds.frames(seq):
        out.append(np.c_[det(img)])
    fps = len(out) / (time.time() - t0)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, dets=np.array(out, dtype=object), fps=fps)
    print(f"  {seq}: {len(out)} frames detected at {fps:.1f} fps", flush=True)
    return out, fps


def run_tracker(dets: list, cfg: TrackerConfig, fps: float) -> list:
    cfg = TrackerConfig(**{**cfg.__dict__, "max_age": int(round(fps))})  # keep lost tracks for 1 second
    trk = ByteTracker(cfg)
    return [trk.update(d[:, :4], d[:, 4]) for d in dets]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "mot17"))
    ap.add_argument("--weights", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    args = ap.parse_args()
    ds = MOT17(args.data)
    lines = yaml.safe_load((ROOT / "configs" / "lines.yaml").read_text())
    report: dict = {"detector": f"{args.weights} @ {args.imgsz}px", "sequences": {}}
    for seq in TRAIN_SEQUENCES:
        dets, det_fps = detections(ds, seq, args.weights, args.imgsz)
        gt = ds.gt_tracks(seq)
        seq_fps = ds.fps(seq)
        line = lines.get(seq)
        r = {"frames": len(dets), "detector_fps_cpu": round(det_fps, 2), "gt": count_from_tracks(gt, line)}
        for name, cfg in VARIANTS.items():
            t0 = time.time()
            pred = run_tracker(dets, cfg, seq_fps)
            trk_fps = len(dets) / (time.time() - t0)
            r[name] = {**tracking_metrics(gt, pred), **count_from_tracks(pred, line), "tracker_fps": round(trk_fps)}
        report["sequences"][seq] = r
        print(seq, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()}) for k, v in r.items()}), flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
