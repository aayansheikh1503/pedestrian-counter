"""Download the 7 MOT17 train sequences (frames + ground truth, ~800 MB) into data/mot17.

Source: the TrackBench repackaging of MOT17 on Hugging Face (values unchanged).
MOT17 is licensed CC BY-NC-SA 3.0 (https://motchallenge.net/data/MOT17/).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from counter.mot17 import download  # noqa: E402

if __name__ == "__main__":
    download(ROOT / "data" / "mot17")
