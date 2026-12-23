# Pedestrian Counter

![tests](https://github.com/aayansheikh1503/pedestrian-counter/actions/workflows/tests.yml/badge.svg)

Counts people in video: how many cross a line in each direction, and how many distinct people appear.
A pretrained YOLO model detects people. A **multi-object tracker written from scratch** (Kalman filter +
Hungarian matching + ByteTrack-style two-stage association) follows them from frame to frame. Every count is
checked against the hand-labelled ground truth of the MOT17 benchmark.

![demo](assets/demo.gif)

*MOT17-09, the first 240 frames. Boxes are tracks with their IDs; the red line is the counting line.*

## Results

7 MOT17 training sequences (5,316 frames), detector `yolo11s.pt` at 960 px, CPU only (about 5.5 fps for detection;
the tracker itself runs at over 1,000 fps). Full numbers: `reports/results.json`.

**Line counting** (the static-camera sequences, with lines from `configs/lines.yaml`):

| Sequence | True crossings (in / out) | Counted (in / out) |
|---|---|---|
| MOT17-02 | 11 (1 / 10) | 10 (1 / 9) |
| MOT17-04 | 13 (8 / 5) | 14 (9 / 5) |
| MOT17-09 | 11 (1 / 10) | 10 (2 / 8) |
| **Total** | **35** | **34** |

The "true" counts come from running the same line counter over the ground-truth tracks.

**Tracking quality and unique-person counts:**

| Sequence | Frames | MOTA | IDF1 | ID switches | True people | Counted people |
|---|---|---|---|---|---|---|
| MOT17-02 | 600 | 0.272 | 0.399 | 18 | 58 | 52 |
| MOT17-04 | 1050 | 0.340 | 0.493 | 15 | 83 | 60 |
| MOT17-05 | 837 | 0.465 | 0.589 | 84 | 109 | 100 |
| MOT17-09 | 525 | 0.557 | 0.509 | 36 | 26 | 43 |
| MOT17-10 | 654 | 0.427 | 0.467 | 87 | 57 | 90 |
| MOT17-11 | 900 | 0.517 | 0.584 | 20 | 70 | 70 |
| MOT17-13 | 750 | 0.295 | 0.422 | 31 | 104 | 67 |

**Ablation** (averaged over the 7 sequences):

| Tracker | Mean MOTA | Mean IDF1 | ID switches (total) | Unique-count error (mean abs.) |
|---|---|---|---|---|
| **Full: Kalman + two-stage** | **0.410** | **0.495** | 291 | **17.9** |
| Without the low-confidence second stage | 0.392 | 0.479 | 282 | 20.0 |
| Without Kalman prediction (match to last box) | 0.392 | 0.480 | 438 | 18.3 |

**What the numbers say**

- **Line counts are accurate (34 vs 35)** because a crossing only needs the person to be tracked for the few
  frames around the line, not for the whole clip.
- **Unique-person counts are much less reliable** (mean error 18 people). Two errors pull in opposite
  directions: people hidden in crowds are never detected (undercount: MOT17-13, 67 vs 104), and when a track
  breaks and restarts, one person gets two IDs (overcount: MOT17-10, a moving camera, 90 vs 57). For a
  "how many visitors" product you'd need re-identification (appearance features) to join broken tracks.
- **The Kalman filter's main job is keeping identities.** Without it, ID switches rise from 291 to 438 (+51%).
- **The second stage recovers occluded people.** Without it, detection recall falls (e.g. MOT17-04: 0.375 → 0.285)
  and MOTA drops on 4 of 7 sequences (on the other 3, skipping it slightly reduces false positives).
- MOTA is modest because MOT17 labels heavily occluded people that a COCO-trained detector never sees, and
  the detector was not fine-tuned on MOT17.

## How it works

```
frame ─► YOLO (COCO "person", conf ≥ 0.1) ─► boxes + scores
            │
            ▼
   ByteTracker.update()                           counter/tracker.py
     1. Kalman predict: where should each track be now?
     2. Stage 1: Hungarian-match tracks ↔ confident boxes (score ≥ 0.5) by IoU
     3. Stage 2: unmatched tracks ↔ low-confidence boxes (0.1–0.5), stricter IoU
     4. New tracks only from unmatched confident boxes (≥ 0.6)
     5. Drop tracks unseen for 1 second
            │
            ▼
   LineCounter.update()                           counter/counting.py
     foot point = bottom-centre of box; count when its confirmed side of the
     line flips (with a dead band against jitter), once per track per direction
```

- **Kalman filter** (`KalmanBox`). The state is box centre, aspect ratio, height, and their velocities. Each frame
  it *predicts* where the person will be (constant velocity), then *corrects* with the matched detection. Matching
  against the prediction, not the last position, is what keeps IDs through fast motion and short misses. Noise
  scales with box height, so near (big) and far (small) people are treated consistently.
- **Hungarian matching** (`scipy.optimize.linear_sum_assignment`). Finds the one-to-one track↔box assignment
  with the highest total IoU, instead of greedily grabbing the best pair first.
- **Two-stage association** (the ByteTrack idea). Occluded people get low detector scores. Discarding those boxes
  breaks tracks, but starting new tracks from them adds ghosts. So low-score boxes can only *continue* existing tracks.
- **Hysteresis in the line counter.** The first version counted every sign change of the foot point relative to the line.
  People standing on the line jitter by a few pixels, and ground-truth coordinates can land exactly on the line.
  Now each track has a confirmed side that only changes once the foot is more than 10% of the person's height past the line.
- **Evaluation** (`counter/metrics.py`). MOTA and IDF1 come from `py-motmetrics`, with IoU ≥ 0.5 matching against the
  MOT17 "pedestrian" boxes. This is a simplified protocol (the official kit also discards predictions on ignored
  objects such as static people and reflections), so the numbers are slightly lower than leaderboard figures.

## Run it

```bash
git clone https://github.com/aayansheikh1503/pedestrian-counter.git
cd pedestrian-counter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Your own video: give the counting line as x1,y1,x2,y2 in pixels
python scripts/demo.py --video street.mp4 --line 1000,600,1000,1080 --out counted.mp4

# Reproduce the benchmark
python scripts/download_mot17.py     # ~800 MB, MOT17 train sequences from Hugging Face
python scripts/evaluate.py           # ~16 min on a 4-core CPU; detections are cached, so re-runs take seconds
python scripts/demo.py --mot17 MOT17-09 --out assets/demo.gif --max-frames 240
pytest -q                            # 9 tests (tracker, Kalman filter, line counter); no model or data needed
```

## Project structure

```
counter/
  tracker.py    Kalman filter, IoU, Hungarian matching, two-stage tracker
  counting.py   line-crossing counter (with hysteresis), unique-person count
  detect.py     YOLO person detector wrapper
  mot17.py      reads MOT17 frames straight from tar files + ground truth
  metrics.py    MOTA / IDF1 / ID switches
scripts/        download, evaluate, demo
configs/        counting lines per sequence
```

## Data and licences

- MOT17 (Milan et al., 2016, https://motchallenge.net/data/MOT17/), CC BY-NC-SA 3.0, via the TrackBench repackaging
  on Hugging Face (`trackbench/mot17`; values unchanged). Not included in this repo.
- This project uses Ultralytics YOLO, which is AGPL-3.0, so this repository is AGPL-3.0 too.

## Limitations and next steps

- The detector is COCO-pretrained, not fine-tuned on crowds. Fine-tuning on MOT17/CrowdHuman would raise recall the most.
- No appearance features, so a person who is hidden for more than a second comes back with a new ID. Adding a re-ID
  embedding (as DeepSORT/BoT-SORT do) would cut the unique-count error.
- Counting lines are only meaningful for static cameras.
