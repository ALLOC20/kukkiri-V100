import queue
import threading
import time

from kukkiri.streaming import JobSource


def test_abort_releases_a_close_waiting_on_a_full_queue():
    src = JobSource(10, maxsize=1)
    src.q.put("job")
    t = threading.Thread(target=src.close, args=(10,), daemon=True)
    t.start()
    time.sleep(0.2)
    assert t.is_alive()
    src.abort()
    t.join(timeout=3)
    assert not t.is_alive()


def test_abort_makes_put_fail_instead_of_waiting():
    src = JobSource(10, maxsize=1)
    src.q.put("job")
    errors = []

    def put():
        try:
            src.put((5, object(), [1, 2], {}))
        except RuntimeError as e:
            errors.append(e)

    t = threading.Thread(target=put, daemon=True)
    t.start()
    time.sleep(0.2)
    src.abort()
    t.join(timeout=3)
    assert not t.is_alive() and errors


def test_a_failed_detector_stops_its_frame_store(monkeypatch):
    from kukkiri import remaster

    class Store:
        def __init__(self):
            self.stopped = threading.Event()

        def iter_batches(self):
            yield [0]
            self.stopped.wait(timeout=10)

        def stop(self):
            self.stopped.set()

    def boom(*a, **k):
        raise MemoryError("detector out of memory")

    monkeypatch.setattr(remaster, "_detect_loop", boom)
    store, stats = Store(), {"n_frames": 0}
    src = JobSource(10, maxsize=4)
    t0 = time.time()
    remaster._produce_jobs(None, store, src, 6, 2, stats, 0.3)
    assert isinstance(stats["error"], MemoryError) and store.stopped.is_set() and time.time() - t0 < 5
