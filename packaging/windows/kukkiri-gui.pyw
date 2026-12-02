import json
import os
import shutil
import sys
import time
from pathlib import Path

STAGED, OLD, MARKER, FAILED = "kukkiri.new", "kukkiri.old", "kukkiri-update.json", "kukkiri-update-failed.json"
OLD_INFO = "kukkiri-dist-info.old"
TRIES = 2


def _rename(src: Path, dst: Path, tries: int = 20) -> bool:
    for _ in range(tries):
        try:
            src.rename(dst)
            return True
        except OSError:
            time.sleep(0.5)
    return False


def _others_running(app: Path, wait_s: float = 15.0) -> bool:
    try:
        import psutil
    except ImportError:
        return False
    me, deadline = os.getpid(), time.time() + wait_s
    while True:
        windows, other = False, False
        for p in psutil.process_iter(["pid", "exe"]):
            try:
                exe = p.info["exe"]
                if p.info["pid"] != me and exe and Path(exe).resolve().parent == app:
                    if Path(exe).name.lower() == "pythonw.exe":
                        windows = True
                    else:
                        other = True
            except (psutil.Error, OSError):
                continue
        if other or (windows and time.time() > deadline):
            return True
        if not windows:
            return False
        time.sleep(0.5)


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class _InstallLock:

    def __init__(self, site: Path, wait_s: float = 30.0):
        self.path, self.wait_s, self.f, self.state = site / "kukkiri-update.lock", wait_s, None, "unavailable"

    def _try(self) -> bool:
        import errno

        try:
            if os.name == "nt":
                import msvcrt

                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as e:
            if e.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, getattr(errno, "EDEADLOCK", errno.EDEADLK),
                           errno.EDEADLK):
                return False
            raise

    def __enter__(self):
        deadline = time.time() + self.wait_s
        try:
            self.f = open(self.path, "a+b")
            while not self._try():
                if time.time() > deadline:
                    self.state = "busy"
                    return self
                time.sleep(0.2)
            self.state = "held"
        except OSError:
            self.state = "unavailable"
        return self

    def __exit__(self, *exc):
        if self.f is not None:
            try:
                if self.state == "held" and os.name == "nt":
                    import msvcrt

                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self.f.close()
            self.f = None
        return False


def _tell(text: str) -> None:
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "kukkiri", 0x40)

def _swap_info(site: Path, info: dict) -> bool:
    dist = info.get("dist_info")
    if not dist or not (site / (dist + ".new")).exists():
        return True
    (site / OLD_INFO).mkdir(exist_ok=True)
    for d in site.glob("kukkiri-*.dist-info"):
        if not _rename(d, site / OLD_INFO / d.name):
            return False
    return _rename(site / (dist + ".new"), site / dist)


def apply_update(site: Path, app: Path | None = None) -> str | None:
    cur, new, old, marker = site / "kukkiri", site / STAGED, site / OLD, site / MARKER
    info = _read(marker)
    if info is None:
        if not cur.exists() and old.exists():
            _rename(old, cur)
        return None
    state, version = info.get("state"), str(info.get("version"))
    if app is not None and _others_running(app, 15.0 if state == "staged" else 0.0):
        return None
    if state == "rolling_back":
        roll_back(site, version)
        return None
    if state == "swapped":
        info["tries"] = int(info.get("tries", 1)) + 1
        if info["tries"] > TRIES:
            roll_back(site, version)
            return None
        _write(marker, info)
        return version
    if state == "staged":
        if not cur.exists() and old.exists() and not _rename(old, cur):
            return None
        if not new.exists():
            return None
        for leftover in (old, site / OLD_INFO):
            shutil.rmtree(leftover, ignore_errors=True)
            if leftover.exists():
                return None
        info["state"] = state = "swapping"
        _write(marker, info)
    if state != "swapping":
        return None
    if new.exists() and cur.exists() and not old.exists() and not _rename(cur, old):
        info["state"] = "staged"
        _write(marker, info)
        return None
    if new.exists() and not cur.exists() and not _rename(new, cur):
        if old.exists() and _rename(old, cur):
            info["state"] = "staged"
            _write(marker, info)
        return None
    if not cur.exists():
        if old.exists() and _rename(old, cur):
            info["state"] = "staged"
            _write(marker, info)
        return None
    if not _swap_info(site, info):
        return None
    info.update(state="swapped", tries=1)
    _write(marker, info)
    return version


def roll_back(site: Path, version: str) -> bool:
    cur, old, bad_pkg, marker = site / "kukkiri", site / OLD, site / "kukkiri.failed", site / MARKER
    info = _read(marker) or {"version": version}
    info["state"] = "rolling_back"
    _write(marker, info)
    if old.exists():
        if cur.exists():
            shutil.rmtree(bad_pkg, ignore_errors=True)
            if not _rename(cur, bad_pkg):
                return False
        if not _rename(old, cur):
            return False
    if (site / OLD_INFO).exists():
        saved = list((site / OLD_INFO).iterdir())
        if saved:
            for d in site.glob("kukkiri-*.dist-info"):
                shutil.rmtree(d, ignore_errors=True)
        for d in saved:
            if not _rename(d, site / d.name):
                return False
        shutil.rmtree(site / OLD_INFO, ignore_errors=True)
    bad = _read(site / FAILED)
    _write(site / FAILED, sorted(set(bad if isinstance(bad, list) else []) | {version}))
    marker.unlink(missing_ok=True)
    for name in [m for m in sys.modules if m == "kukkiri" or m.startswith("kukkiri.")]:
        del sys.modules[name]
    return True


if __name__ == "__main__":
    app = Path(sys.executable).resolve().parent
    os.environ["PATH"] = str(app / "ffmpeg") + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("KUKKIRI_WEIGHTS_ROOT", str(app / "models"))
    os.environ.setdefault("KUKKIRI_WORKER_PYTHON", str(app / "python.exe"))
    site = app / "Lib" / "site-packages"
    lock = _InstallLock(site).__enter__()
    try:
        if lock.state == "busy":
            _tell("kukkiri is being updated. Start it again in a moment.")
            sys.exit(1)
        trial = None
        if lock.state == "held":
            trial = apply_update(site, app)
        elif (_read(site / MARKER) or {}).get("state") in ("swapping", "rolling_back"):
            _tell("kukkiri could not finish an update in its folder. Install it again with the full installer.")
            sys.exit(1)
        if trial is None and not (site / MARKER).exists():
            lock.__exit__()
            lock = None
        try:
            from kukkiri.gui import main
        except Exception:
            if not trial or lock is None or lock.state != "held" or not roll_back(site, trial):
                raise
            from kukkiri.gui import main
    finally:
        if lock is not None:
            lock.__exit__()
    main()
