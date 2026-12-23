"""Person detection with a pretrained YOLO model (COCO class 0 = person)."""
from __future__ import annotations

import numpy as np


class PersonDetector:
    def __init__(self, weights: str = "yolo11s.pt", imgsz: int = 960, conf: float = 0.1, device: str = "cpu"):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (boxes x1y1x2y2 (N,4), scores (N,)). A low conf is kept on
        purpose: the tracker's second stage uses low-confidence boxes."""
        r = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, classes=[0], device=self.device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
