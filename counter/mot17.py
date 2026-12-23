"""Read MOT17 frames and ground truth from the TrackBench Parquet/tar packaging on Hugging Face.

Frames stay inside the per-sequence tar files; an index gives each JPEG's byte
offset, so a frame is one seek + read, with no extraction step.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HF_BASE = "https://huggingface.co/datasets/trackbench/mot17/resolve/main"
TRAIN_SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]


class MOT17:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index = pd.read_parquet(self.root / "frames" / "index_full.parquet")
        self.boxes = pd.read_parquet(self.root / "annotations" / "boxes.parquet")
        self.sequences = pd.read_parquet(self.root / "sequences.parquet").set_index("sequence")

    def n_frames(self, seq: str) -> int:
        return int(self.sequences.loc[seq, "num_frames"])

    def fps(self, seq: str) -> float:
        return float(self.sequences.loc[seq, "fps"])

    def frames(self, seq: str, start: int = 0, end: int | None = None):
        """Yield (frame_number, BGR image), frame numbers 0-based."""
        idx = self.index[self.index.sequence == seq].sort_values("frame")
        idx = idx[(idx.frame >= start) & (idx.frame < (end if end is not None else 10**9))]
        with open(self.root / "frames" / f"{seq}.tar", "rb") as f:
            for r in idx.itertuples():
                f.seek(r.offset)
                yield r.frame, cv2.imdecode(np.frombuffer(f.read(r.size), np.uint8), cv2.IMREAD_COLOR)

    def gt_tracks(self, seq: str) -> list[list[tuple[int, np.ndarray]]]:
        """Ground-truth pedestrians per frame as [(track_id, x1y1x2y2)].

        Only class 'pedestrian'; MOT17 also annotates static people, people on
        vehicles, reflections etc., which are flagged 'ignore'.
        """
        g = self.boxes[(self.boxes.sequence == seq) & (self.boxes.class_name == "pedestrian") & (~self.boxes.ignore)]
        per_frame: list[list] = [[] for _ in range(self.n_frames(seq))]
        for r in g.itertuples():
            per_frame[r.frame].append((int(r.track_id), np.array([r.x, r.y, r.x + r.w, r.y + r.h])))
        return per_frame


def download(root: str | Path, sequences: list[str] = TRAIN_SEQUENCES) -> None:
    """Fetch annotations, the frame index and the frame tars (~800 MB for the 7 train sequences)."""
    import urllib.request

    root = Path(root)
    files = ["sequences.parquet", "annotations/boxes.parquet", "frames/index_full.parquet"]
    files += [f"frames/{s}.tar" for s in sequences]
    for f in files:
        dest = root / f
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", f)
        urllib.request.urlretrieve(f"{HF_BASE}/{f}", dest)
