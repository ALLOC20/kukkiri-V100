import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from kukkiri import weights

DATA = bytes(range(256)) * 4096


class _Flaky(BaseHTTPRequestHandler):

    drops = [2]
    starts: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        start = int(self.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
        _Flaky.starts.append(start)
        body = DATA[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if _Flaky.drops[0] > 0:
            _Flaky.drops[0] -= 1
            self.wfile.write(body[: len(body) // 3])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        self.wfile.write(body)


def test_a_dropped_download_continues_where_it_stopped(tmp_path):
    srv = HTTPServer(("127.0.0.1", 0), _Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    part = tmp_path / "w.part"
    part.write_bytes(DATA[:100_000])
    logs = []
    try:
        h, got = weights._fetch(f"http://127.0.0.1:{srv.server_port}/w", part, len(DATA), logs.append, wait_s=0)
    finally:
        srv.shutdown()
    assert got == len(DATA) and part.read_bytes() == DATA and h.hexdigest() == hashlib.sha256(DATA).hexdigest()
    assert _Flaky.starts[0] == 100_000 and all(s > 0 for s in _Flaky.starts)
    assert any("continuing from" in m for m in logs) and sum("connection lost" in m for m in logs) == 2


def test_a_missing_file_fails_at_once_instead_of_retrying(tmp_path):
    import pytest

    class _NotFound(BaseHTTPRequestHandler):
        hits = [0]

        def log_message(self, *a):
            pass

        def do_GET(self):
            _NotFound.hits[0] += 1
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _NotFound)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError, match="HTTP 404"):
            weights._fetch(f"http://127.0.0.1:{srv.server_port}/w", tmp_path / "w.part", 100, lambda m: None, wait_s=0)
    finally:
        srv.shutdown()
    assert _NotFound.hits[0] == 1
