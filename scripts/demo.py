"""Count people in a video file (or a MOT17 sequence) and write an annotated video.

    python scripts/demo.py --video street.mp4 --line 1000,600,1000,1080 --out out.mp4
    python scripts/demo.py --mot17 MOT17-09 --out assets/demo.gif --max-frames 150
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from counter.counting import LineCounter  # noqa: E402
from counter.detect import PersonDetector  # noqa: E402
from counter.tracker import ByteTracker, TrackerConfig  # noqa: E402


def colour(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw(img, tracks, lc: LineCounter | None, unique: int):
    for tid, b in tracks:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour(tid), 3)
        cv2.putText(img, str(tid), (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour(tid), 2)
    label = f"people seen: {unique}"
    if lc:
        cv2.line(img, tuple(map(int, lc.a)), tuple(map(int, lc.b)), (0, 0, 255), 4)
        c = lc.counts
        label += f"   crossed in: {c['in']}  out: {c['out']}"
    cv2.rectangle(img, (0, 0), (len(label) * 19 + 30, 60), (0, 0, 0), -1)
    cv2.putText(img, label, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return img


def frames_from(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        def gen():
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield f
        return gen(), fps
    from counter.mot17 import MOT17
    ds = MOT17(args.data)
    return (img for _, img in ds.frames(args.mot17)), ds.fps(args.mot17)


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--mot17")
    ap.add_argument("--data", default=str(ROOT / "data" / "mot17"))
    ap.add_argument("--line", help="x1,y1,x2,y2 (default for MOT17: configs/lines.yaml)")
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--weights", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--gif-scale", type=float, default=0.4)
    args = ap.parse_args()

    line = None
    if args.line:
        x1, y1, x2, y2 = map(float, args.line.split(","))
        line = ((x1, y1), (x2, y2))
    elif args.mot17:
        cfg = yaml.safe_load((ROOT / "configs" / "lines.yaml").read_text()).get(args.mot17)
        line = tuple(map(tuple, cfg)) if cfg else None

    frames, fps = frames_from(args)
    det = PersonDetector(args.weights, args.imgsz)
    trk = ByteTracker(TrackerConfig(max_age=int(round(fps))))
    lc = LineCounter(*line) if line else None
    lengths: dict[int, int] = {}
    out_frames, writer = [], None
    for i, img in enumerate(frames):
        if args.max_frames and i >= args.max_frames:
            break
        tracks = trk.update(*det(img))
        for tid, _ in tracks:
            lengths[tid] = lengths.get(tid, 0) + 1
        if lc:
            lc.update(tracks)
        frame = draw(img, tracks, lc, sum(n >= 10 for n in lengths.values()))
        if args.out.endswith(".gif"):
            out_frames.append(cv2.cvtColor(cv2.resize(frame, None, fx=args.gif_scale, fy=args.gif_scale), cv2.COLOR_BGR2RGB))
        else:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
    if out_frames:
        from PIL import Image
        ims = [Image.fromarray(f) for f in out_frames[::2]]  # every 2nd frame keeps the GIF small
        ims[0].save(args.out, save_all=True, append_images=ims[1:], duration=int(2000 / fps), loop=0, optimize=True)
    if writer:
        writer.release()
    print("wrote", args.out, "| counts:", lc.counts if lc else {}, "| unique:", sum(n >= 10 for n in lengths.values()))


if __name__ == "__main__":
    main()
