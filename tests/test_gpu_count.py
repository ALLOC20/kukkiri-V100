import os
import subprocess
import sys


def test_choosing_a_gpu_starts_no_gpu_first():
    code = (
        "import torch, kukkiri.cli as c\n"
        "def no(*a, **k): raise AssertionError('torch.cuda used before --gpu applies')\n"
        "torch.cuda.is_available = torch.cuda.device_count = torch.cuda.init = no\n"
        "c._gpu_count()\n"
    )
    env = {**os.environ, "KUKKIRI_DEVICE": ""}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
