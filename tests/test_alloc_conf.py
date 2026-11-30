import os
import subprocess
import sys

import pytest


def _conf(env):
    code = "import kukkiri, os; print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.skipif(os.name == "nt" or "microsoft" in os.uname().release.lower(), reason="not the default on Windows or WSL yet")
def test_gc_threshold_is_the_default(monkeypatch):
    import os

    env = {k: v for k, v in os.environ.items() if k not in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
    assert _conf(env) == "garbage_collection_threshold:0.7"


def test_a_user_setting_wins():
    import os

    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512")
    assert _conf(env) == "max_split_size_mb:512"


def test_the_newer_name_also_wins():
    import os

    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    env["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:512"
    assert _conf(env) == "None"
