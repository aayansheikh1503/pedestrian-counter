import numpy as np

from counter.counting import LineCounter, count_from_tracks, unique_count
from counter.tracker import ByteTracker, KalmanBox, TrackerConfig, iou_matrix


def box(cx, cy, w=40, h=100):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=float)


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_kalman_learns_velocity():
    kf = KalmanBox(box(100, 200))
    for i in range(1, 15):
        kf.predict()
        kf.update(box(100 + 10 * i, 200))
    kf.predict()
    cx = (kf.box()[0] + kf.box()[2]) / 2
    assert abs(cx - 250) < 3  # predicts the next position, not the last one


def walk(n_frames, starts, speed=8.0):
    """Synthetic detections: people walking right at constant speed."""
    return [[box(x + speed * f, y) for x, y in starts] for f in range(n_frames)]


def run(frames, scores=None, cfg=None):
    t = ByteTracker(cfg or TrackerConfig(min_hits=1))
    out = []
    for f, boxes in enumerate(frames):
        s = np.full(len(boxes), 0.9) if scores is None else scores[f]
        out.append(t.update(np.array(boxes).reshape(-1, 4), s))
    return out


def test_two_people_keep_their_ids():
    out = run(walk(40, [(100, 300), (100, 600)]))
    ids = {tid for frame in out for tid, _ in frame}
    assert ids == {1, 2}


def test_track_survives_missed_detections():
    frames = walk(40, [(100, 300)])
    for f in range(15, 20):
        frames[f] = []  # detector misses the person for 5 frames
    ids = {tid for frame in run(frames) for tid, _ in frame}
    assert ids == {1}


def test_second_stage_uses_low_confidence_boxes():
    frames = walk(30, [(100, 300)])
    scores = [np.array([0.9])] * 10 + [np.array([0.3])] * 10 + [np.array([0.9])] * 10  # occlusion lowers confidence
    full = run(frames, scores, TrackerConfig(min_hits=1, max_age=3))
    no_stage2 = run(frames, scores, TrackerConfig(min_hits=1, max_age=3, two_stage=False))
    assert {t for fr in full for t, _ in fr} == {1}
    assert len({t for fr in no_stage2 for t, _ in fr}) == 2  # loses the person, re-acquires with a new ID


def test_line_counter_directions_and_once_per_track():
    lc = LineCounter((500, 0), (500, 1000))
    lc.update([(1, box(480, 300))])
    assert len(lc.update([(1, box(520, 300))])) == 1
    lc.update([(1, box(480, 300))])  # walks back: counted once in the other direction
    lc.update([(1, box(520, 300))])  # jitter back again: not counted again
    assert lc.counts["total"] == 2 and lc.counts["in"] == 1 and lc.counts["out"] == 1


def test_line_segment_end_respected():
    lc = LineCounter((500, 0), (500, 100))  # short segment at the top
    lc.update([(1, box(480, 500))])
    lc.update([(1, box(520, 500))])  # feet at y=550, below the segment
    assert lc.counts["total"] == 0


def test_count_from_tracks_and_unique():
    per_frame = run(walk(60, [(400, 300), (100, 600)]))  # both pass x=500
    c = count_from_tracks(per_frame, line=[[500, 0], [500, 1080]], min_frames=10)
    assert c["unique"] == 2 and c["line"]["total"] == 2
    assert unique_count({1: 50, 2: 3}, min_frames=10) == 1


def test_jitter_on_the_line_is_not_counted():
    lc = LineCounter((500, 0), (500, 1000))
    lc.update([(1, box(450, 300))])  # clearly left
    for x in [497, 503, 498, 502, 499, 501]:  # standing on the line, jittering
        lc.update([(1, box(x, 300))])
    assert lc.counts["total"] == 0
    lc.update([(1, box(560, 300))])  # finally walks across
    assert lc.counts["total"] == 1
