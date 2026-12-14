import hashlib
from pathlib import Path

FILES = ("packaging/windows/constraints.txt", "packaging/windows/build.ps1", "packaging/windows/kukkiri-gui.pyw")


def fingerprint(root: Path) -> str:
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode() + b"\0" + (root / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


if __name__ == "__main__":
    import sys

    print(fingerprint(Path(__file__).resolve().parents[1]))
