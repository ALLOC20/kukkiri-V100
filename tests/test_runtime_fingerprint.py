import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
from runtime_fingerprint import fingerprint


def test_the_nvidia_fingerprint_is_unchanged():
    assert fingerprint(ROOT) in {"fe989446824e12ea", "722a9495c57b8812"}
