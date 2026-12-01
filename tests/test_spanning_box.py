import numpy as np

from kukkiri.detector import Detection
from kukkiri.tracker import GappedTracker, _drop_spanning, merge_regions

H, W = 540, 960
LOWER, UPPER = (208, 218, 418, 539), (420, 78, 516, 213)
SPAN = (209, 77, 518, 539)


def _mask(*boxes):
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = True
    return m


def _dets(fi):
    d = [Detection(LOWER, 0.85, 0, _mask(LOWER)), Detection(UPPER, 0.83, 0, _mask(UPPER))]
    if fi in (70, 110, 112, 153):
        d.append(Detection(SPAN, 0.21, 0, _mask(LOWER, UPPER, (300, 200, 430, 230))))
    return d


def test_spanning_box_is_dropped():
    regions = merge_regions(_drop_spanning(_dets(110)))
    assert sorted(r.box for r in regions) == sorted([LOWER, UPPER])


def test_spanning_frames_keep_two_whole_tracks():
    tr = GappedTracker()
    tracks = []
    for fi in range(200):
        tracks += tr.push(fi, _dets(fi))
    tracks += tr.finish()
    assert len(tracks) == 2
    assert all((t.start, t.end) == (0, 199) for t in tracks)


def test_stronger_enclosing_mosaic_still_merges():
    d = _dets(0) + [Detection(SPAN, 0.9, 0, _mask(LOWER, UPPER, (300, 200, 430, 230)))]
    assert [r.box for r in merge_regions(_drop_spanning(d))] == [(208, 77, 518, 539)]


def test_one_odd_box_does_not_end_the_track():
    tr = GappedTracker()
    tracks = []
    for fi in range(60):
        box = (215, 76, 515, 538) if fi == 30 else LOWER
        tracks += tr.push(fi, [Detection(box, 0.85, 0, _mask(box))])
    tracks += tr.finish()
    assert [(t.start, t.end) for t in tracks] == [(0, 59)]


def test_duplicate_of_one_mosaic_does_not_drop_a_larger_one():
    big, part = (100, 100, 300, 300), (100, 100, 300, 260)
    d = [Detection(big, 0.5, 0, _mask(big)), Detection(part, 0.8, 0, _mask(part)), Detection(part, 0.7, 0, _mask(part))]
    assert [r.box for r in merge_regions(_drop_spanning(d))] == [big]


def test_last_box_does_not_steal_a_predicted_match():
    tr = GappedTracker()
    for fi, x in enumerate((0, 10)):
        tr.push(fi, [Detection((x, 0, x + 30, 30), 0.9, 0, None)])
    moving = tr.active[0]
    tr.push(2, [Detection((10, 0, 40, 30), 0.9, 0, None), Detection((21, 0, 51, 30), 0.9, 0, None)])
    assert moving.boxes[2] == (21, 0, 51, 30)


def test_merged_mosaics_followed_as_one_keep_their_track():
    left, right, both = (623, 303, 850, 543), (856, 292, 1220, 534), (623, 292, 1220, 543)
    tr = GappedTracker()
    tracks = []
    for fi in range(40):
        d = [Detection(both, 0.9, 0, _mask(both))]
        if fi == 20:
            d = [Detection(both, 0.36, 0, _mask(both)), Detection(left, 0.61, 0, _mask(left)), Detection(right, 0.39, 0, _mask(right))]
        tracks += tr.push(fi, d)
    tracks += tr.finish()
    assert [(t.start, t.end) for t in tracks] == [(0, 39)]


def test_a_span_absorbed_once_does_not_fuse_the_mosaics_for_good():
    tr = GappedTracker()
    tracks = []
    span = Detection(SPAN, 0.21, 0, _mask(LOWER, UPPER, (300, 200, 430, 230)))
    for fi in range(80):
        d = [Detection(LOWER, 0.85, 0, _mask(LOWER)), Detection(UPPER, 0.83, 0, _mask(UPPER))]
        if fi == 30:
            d = [span]
        elif fi > 30:
            d.append(span)
        tracks += tr.push(fi, d)
    tracks += tr.finish()
    assert sorted((t.start, t.end) for t in tracks) == [(0, 79), (0, 79)]
