import os
from types import SimpleNamespace

import torch

from kukkiri import remaster


def test_staged_mode_defaults_kiyo_to_batch_1(monkeypatch):
    for k in ("KUKKIRI_LTX_STAGED", "KUKKIRI_PRIMARY_BATCH", "KUKKIRI_FRAME_BUDGET_GB"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(total_memory=8 * 2**30))
    monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: None)
    assert remaster._ltx_staged() is True
    assert os.environ["KUKKIRI_PRIMARY_BATCH"] == "1" and os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "1.5"


def test_a_set_batch_wins(monkeypatch):
    for k in ("KUKKIRI_LTX_STAGED", "KUKKIRI_FRAME_BUDGET_GB"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "4")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(total_memory=12 * 2**30))
    monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: None)
    remaster._ltx_staged()
    assert os.environ["KUKKIRI_PRIMARY_BATCH"] == "4"


def test_forced_staged_mode_gets_the_defaults_too(monkeypatch):
    for k in ("KUKKIRI_PRIMARY_BATCH", "KUKKIRI_FRAME_BUDGET_GB"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("KUKKIRI_LTX_STAGED", "1")
    assert remaster._ltx_staged() is True
    assert os.environ["KUKKIRI_PRIMARY_BATCH"] == "1" and os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "1.5"
