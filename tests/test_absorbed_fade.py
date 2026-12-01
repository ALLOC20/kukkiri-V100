import numpy as np

from kukkiri.detector import Detection
from kukkiri.tracker import GappedTracker

H, W = 540, 960
LEFT, RIGHT, BOTH = (100, 100, 200, 300), (220, 100, 400, 300), (100, 100, 400, 300)


def _mask(box):
    m = np.zeros((H, W), bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return m


def _run(n=80, merge=50, other=None):
    tr, tracks = GappedTracker(), []
    for fi in range(n):
        if fi < merge:
            d = [Detection(LEFT, 0.9, 0, _mask(LEFT)), Detection(RIGHT, 0.9, 0, _mask(RIGHT))]
        else:
            d = [Detection(BOTH, 0.9, 0, _mask(BOTH))] + ([other] if other else [])
        for t in tr.push(fi, d):
            GappedTracker.hand_over(t, 12)
            tracks.append(t)
    tracks += tr.finish()
    return tracks


def test_absorbed_track_fades_into_the_absorber():
    tracks = _run()
    gone = next(t for t in tracks if t.end == 49)
    absorber = next(t for t in tracks if t.end == 79)
    assert gone.absorbed_by is absorber
    w = [gone.fade[f] for f in range(38, 50)]
    assert w == sorted(w, reverse=True) and 0 < w[-1] < w[0] < 1
    assert absorber.masks[49][150, 150]
    assert not absorber.masks[30][150, 150]


def test_a_track_that_just_ends_does_not_fade():
    tr, tracks = GappedTracker(), []
    for fi in range(60):
        d = [Detection(LEFT, 0.9, 0, _mask(LEFT))] + ([Detection(RIGHT, 0.9, 0, _mask(RIGHT))] if fi < 30 else [])
        for t in tr.push(fi, d):
            GappedTracker.hand_over(t, 12)
            tracks.append(t)
    right = next(t for t in tracks if t.end == 29)
    assert right.absorbed_by is None and not right.fade
