import pytest
import torch

from kukkiri import device


@pytest.mark.parametrize(
    "name, cap, want",
    [
        ("NVIDIA GeForce GTX 1660", (7, 5), True),
        ("NVIDIA GeForce GTX 1650 SUPER", (7, 5), True),
        ("NVIDIA T1000 8GB", (7, 5), True),
        ("Quadro T2000", (7, 5), True),
        ("NVIDIA GeForce MX450", (7, 5), True),
        ("NVIDIA GeForce GTX 1630", (7, 5), True),
        ("NVIDIA CMP 30HX", (7, 5), True),
        ("Tesla T4", (7, 5), False),
        ("NVIDIA GeForce RTX 2080", (7, 5), False),
        ("Quadro RTX 4000", (7, 5), False),
        ("NVIDIA TITAN RTX", (7, 5), False),
        ("NVIDIA GeForce RTX 3060", (8, 6), False),
    ],
)
def test_half_broken_by_gpu(monkeypatch, name, cap, want):
    monkeypatch.delenv("KUKKIRI_FP32", raising=False)
    monkeypatch.setattr(device, "pick", lambda: device.Device.CUDA)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    assert device.half_broken() is want


def test_half_broken_env_overrides(monkeypatch):
    monkeypatch.setenv("KUKKIRI_FP32", "1")
    assert device.half_broken() is True
    monkeypatch.setenv("KUKKIRI_FP32", "0")
    assert device.half_broken() is False
