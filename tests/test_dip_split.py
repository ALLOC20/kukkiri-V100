import numpy as np

from kukkiri.detector import Detection
from kukkiri.tracker import GappedTracker

G = 96


def _det(x0, x1, y0=20, y1=60, score=0.5):
    m = np.zeros((G, G), bool)
    m[y0:y1, x0:x1] = True
    return Detection((x0 * 10, y0 * 10, x1 * 10, y1 * 10), score, 0, m)


def _run(frames):
    tk = GappedTracker(min_length=1)
    out = []
    for fi, dets in enumerate(frames):
        out += tk.push(fi, dets)
    return tk, out + tk.finish()


def test_a_one_frame_dip_is_filled_and_its_box_grown():
    whole, half = _det(10, 50), _det(10, 30)
    _, (tr,) = _run([[whole], [whole], [half], [whole], [whole]])
    assert tr.masks[2].sum() == whole.mask.sum()
    assert tr.boxes[2] == whole.box
    assert tr.raw_boxes[2] == half.box


def test_a_mosaic_that_really_changes_is_not_filled():
    _, (tr,) = _run([[_det(10, 50)], [_det(10, 30)], [_det(10, 30)], [_det(10, 30)]])
    assert tr.masks[1].sum() == _det(10, 30).mask.sum()


def test_neighbours_that_disagree_do_not_fill():
    _, (tr,) = _run([[_det(10, 50)], [_det(10, 30)], [_det(10, 50, 20, 40)]])
    assert tr.masks[1].sum() == _det(10, 30).mask.sum()


def test_a_merged_mosaic_splitting_fades_the_new_part_in():
    merged, left, right = _det(10, 70), _det(10, 38), _det(42, 70)
    tk, tracks = _run([[merged]] * 4 + [[left, right]] * 20)
    child = next(t for t in tracks if t.start == 4)
    parent = next(t for t in tracks if t.start == 0)
    assert child.split_from is parent
    GappedTracker.hand_in(child, 12)
    w = [child.fade[f] for f in range(4, 16)]
    assert w == sorted(w) and 0 < w[0] < 0.1 and 0.9 < w[-1] < 1
    assert parent.masks[4][child.masks[4]].all()


def test_a_new_mosaic_beside_another_is_not_a_split():
    a, b = _det(10, 38), _det(50, 80)
    _, tracks = _run([[a]] * 4 + [[a, b]] * 6)
    assert all(t.split_from is None for t in tracks)


def test_no_mosaic_left_in_the_frame_means_no_fill():
    whole, half = _det(10, 50), _det(10, 30)
    tk = GappedTracker(min_length=1)
    tk.mosaic_at = lambda f, cells: False
    for fi, d in enumerate([[whole], [whole], [half], [whole], [whole]]):
        tk.push(fi, d)
    (tr,) = tk.finish()
    assert tr.masks[2].sum() == half.mask.sum()


def test_reacquired_after_a_gap_is_not_a_split():
    merged, left, right = _det(10, 70), _det(10, 38), _det(42, 70)
    _, tracks = _run([[merged]] + [[]] * 5 + [[left, right]] * 6)
    assert all(t.split_from is None for t in tracks)


def test_mosaic_blocks_are_told_from_texture():
    from kukkiri.geometry import looks_mosaic

    h, w, b = 1080, 1920, 30
    rng = np.random.default_rng(0)
    blocks = rng.integers(0, 256, (h // b, w // b, 1)).repeat(b, 0).repeat(b, 1).repeat(3, 2).astype(np.uint8)
    smooth = (np.linspace(80, 180, w)[None, :, None] + rng.normal(0, 6, (h, w, 1))).clip(0, 255)
    smooth = smooth.repeat(3, 2).astype(np.uint8)
    cells = np.zeros((G, G), bool)
    cells[20:50, 20:50] = True
    assert looks_mosaic(blocks, cells)
    assert not looks_mosaic(smooth, cells)


def test_one_edge_is_not_a_mosaic():
    from kukkiri.geometry import looks_mosaic

    img = np.full((1080, 1920, 3), 100, np.uint8)
    img[:, 960:] = 160
    cells = np.zeros((G, G), bool)
    cells[30:60, 35:60] = True
    assert not looks_mosaic(img, cells)


def test_mosaic_next_to_the_cells_does_not_count():
    from kukkiri.geometry import looks_mosaic

    rng = np.random.default_rng(1)
    img = (120 + rng.normal(0, 2, (1080, 1920, 1))).clip(0, 255).repeat(3, 2).astype(np.uint8)
    img[300:660, 600:1080] = rng.integers(0, 256, (12, 16, 1)).repeat(30, 0).repeat(30, 1).repeat(3, 2)
    ring = np.zeros((G, G), bool)
    ring[15:75, 20:65] = True
    ring[27:61, 30:54] = False
    assert not looks_mosaic(img, ring)


def test_a_corner_is_not_a_mosaic():
    from kukkiri.geometry import looks_mosaic

    img = np.full((1080, 1920, 3), 80, np.uint8)
    img[540:, 960:] = 160
    cells = np.zeros((G, G), bool)
    cells[44:52, 44:52] = True
    assert not looks_mosaic(img, cells)
