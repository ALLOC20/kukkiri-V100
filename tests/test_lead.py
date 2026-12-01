import numpy as np
import torch

from kukkiri import staged
from kukkiri.geometry import CLIP, LEAD, SEAM, ClipCanvas, keep_lead, lead_canvas

S = 64


def _cc(frames_idx, rect):
    n = len(frames_idx)
    side = rect[2] - rect[0]
    return ClipCanvas(list(frames_idx), [rect] * n, (S / side, S / side), [(S, S)] * n, [(0, 0)] * n,
                      torch.zeros((n, S, S, 3), dtype=torch.uint8))


def _frames(n, h=100, w=100):
    g = torch.Generator().manual_seed(0)
    return [torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8) for _ in range(n)]


def test_same_window_gives_back_the_previous_restoration():
    frames = _frames(CLIP + LEAD)
    rect = (10, 20, 10 + S, 20 + S)
    prev = _cc(range(CLIP), rect)
    restored = torch.randint(0, 256, (CLIP, S, S, 3), dtype=torch.uint8)
    nxt = _cc(range(CLIP - SEAM, 2 * CLIP - SEAM), rect)
    lead = lead_canvas(keep_lead(prev, restored), nxt, frames, S)
    assert lead.shape == (LEAD, S, S, 3)
    assert torch.equal(lead, restored[CLIP - SEAM : CLIP - SEAM + LEAD])


def test_outside_the_previous_window_the_frame_is_kept():
    frames = _frames(CLIP + LEAD)
    prev = _cc(range(CLIP), (0, 0, S, S))
    restored = torch.zeros((CLIP, S, S, 3), dtype=torch.uint8)
    nxt = _cc(range(CLIP - SEAM, 2 * CLIP - SEAM), (S // 2, 0, S // 2 + S, S))
    lead = lead_canvas(keep_lead(prev, restored), nxt, frames, S)
    f = CLIP - SEAM
    assert (lead[0, :, : S // 2] == 0).all()
    assert torch.equal(lead[0, :, S // 2 :], frames[f][0:S, S : S + S // 2])


def test_kept_frames_do_not_hold_the_whole_clip():
    restored = np.zeros((CLIP, S, S, 3), np.uint8)
    kept = keep_lead(_cc(range(CLIP), (0, 0, S, S)), restored)
    assert sorted(kept) == list(range(CLIP - SEAM, CLIP - SEAM + LEAD))
    assert all(v[3].base is None for v in kept.values())


def test_missing_shared_frames_give_no_lead():
    prev = keep_lead(_cc(range(CLIP), (0, 0, S, S)), np.zeros((CLIP, S, S, 3), np.uint8))
    nxt = _cc(range(CLIP - SEAM + 1, 2 * CLIP), (0, 0, S, S))
    assert lead_canvas(prev, nxt, _frames(2 * CLIP), S) is None


class _Store:
    def __init__(self, frames):
        self.frames, self.hw = frames, tuple(frames[0].shape[:2])

    def __getitem__(self, i):
        return self.frames[i]

    def iter_batches(self):
        for i in range(0, len(self.frames), 16):
            yield self.frames[i : i + 16]

    def release(self, i):
        pass


class _Track:
    def __init__(self, tid, n):
        self.track_id, self.boxes = tid, {i: (20, 20, 80, 80) for i in range(n)}


def test_passes_mode_continues_a_tracks_clips(tmp_path):
    n = 2 * CLIP - SEAM
    a, b = list(range(CLIP)), list(range(CLIP - SEAM, n))
    tr, other = _Track(1, n), _Track(2, n)
    events = [("job", (CLIP - 1, tr, a, {})), ("job", (n - 1, tr, b, {})), ("job", (n - 1, other, b, {}))]
    calls = []

    class Ltx:
        canvas = S

        def restore_canvas(self, crops, lead=None):
            calls.append((len(crops), None if lead is None else tuple(lead.shape)))
            return np.zeros((len(crops), S, S, 3), np.uint8)

    staged.ltx_pass(events, _Store(_frames(n)), Ltx(), 0.1, tmp_path)
    assert calls == [(CLIP, None), (len(b), (LEAD, S, S, 3)), (len(b), None)]
