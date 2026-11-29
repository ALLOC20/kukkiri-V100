from kukkiri import staged
from kukkiri.streaming import JobSource


class _Frames:

    def __init__(self, n, batch=4):
        self.n, self.batch, self.released = n, batch, []

    def __len__(self):
        return self.n

    def iter_batches(self):
        for i in range(0, self.n, self.batch):
            yield [None] * min(self.batch, self.n - i)

    def release(self, i):
        self.released.append(i)


class _Track:
    def __init__(self, tid):
        self.track_id, self.boxes = tid, {}


def test_record_then_replay_issues_the_same_jobs_at_the_same_frames():
    n = 10
    jobs = {3: [(9, _Track(1), [0, 1, 2, 3], {})], 7: [(9, _Track(2), [4, 5, 6, 7], {})]}

    def produce(src):
        for fi in range(n):
            for j in jobs.get(fi, []):
                src.put(j)
            src.advance(fi - 1)
        src.close(n)

    frames = _Frames(n)
    events = staged.plan(produce, frames, n)
    assert frames.released == list(range(n))

    seen = []

    class _Source(JobSource):
        def put(self, job):
            seen.append(("job", job[1].track_id, self.frontier))
            super().put(job)

        def advance(self, f):
            seen.append(("advance", f))
            super().advance(f)

    src = _Source(n)
    staged.replay(events, _Frames(n), src)
    assert [e[0] for e in seen] == [k for k, _ in events if k != "close"]
    assert src.frontier == n and src.n_jobs == 2


def test_a_saved_clip_comes_back_exactly_and_much_smaller(tmp_path):
    import numpy as np

    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, 64 * 64 * 3).reshape(64, 64, 3)
    clip = np.stack([(base + rng.normal(0, 2, base.shape) + i).clip(0, 255) for i in range(8)]).astype(np.uint8)
    p = tmp_path / "c.npz"
    staged._save_clip(p, clip)
    assert np.array_equal(staged._load_clip(p), clip)
    assert p.stat().st_size < clip.nbytes / 2


def test_too_little_disk_for_the_clips_stops_before_restoring(tmp_path, monkeypatch):
    import shutil

    import pytest

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(100 << 30, 99 << 30, 1 << 30))
    staged.check_disk(tmp_path, 0)
    with pytest.raises(staged.NotEnoughDisk, match="GB free for temporary files"):
        staged.check_disk(tmp_path, 1000)


def test_temporary_folders_of_killed_restores_are_swept(tmp_path):
    import os
    import time

    from kukkiri.remaster import STALE_WORK_H, sweep_stale_work

    old, fresh, other = tmp_path / "kukkiri_old", tmp_path / "kukkiri_fresh", tmp_path / "someone_else"
    for d in (old, fresh, other):
        d.mkdir()
        (d / "clip.npz").write_bytes(b"x")
    long_ago = time.time() - (STALE_WORK_H + 1) * 3600
    for d in (old, other):
        os.utime(d, (long_ago, long_ago))
    sweep_stale_work(tmp_path)
    assert not old.exists() and fresh.exists() and other.exists()


def test_a_clip_file_is_deleted_once_it_is_put_back(tmp_path):
    import numpy as np

    clip = np.zeros((2, 8, 8, 3), np.uint8)
    p = tmp_path / "c.npz"
    staged._save_clip(p, clip)

    class Tr:
        track_id = 1

    out = staged.ReplayLtx({(1, 5): p}).restore_clip(Tr(), [5, 6], None)
    assert np.array_equal(out, clip) and not p.exists()
