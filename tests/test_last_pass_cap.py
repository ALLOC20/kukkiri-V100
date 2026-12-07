import types

import pytest

torch = pytest.importorskip("torch")

from kukkiri import remaster

GB = 2**30


def _card(monkeypatch, free, total=16, reserved=6, allocated=4, prior=1.0):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free * GB, total * GB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: reserved * GB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: allocated * GB)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: calls.append(f))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda *a: prior)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=total * GB))
    for k in ("KUKKIRI_GPU_MEMORY_GB", "KUKKIRI_LAST_PASS_CAP"):
        monkeypatch.delenv(k, raising=False)
    return calls


def test_capped_at_what_is_free_less_the_margin(monkeypatch):
    calls = _card(monkeypatch, free=3)
    prior = remaster._cap_to_free()
    assert prior == 1.0 and calls == [pytest.approx((6 + 3 - remaster.FREE_MARGIN_GB) / 16)]
    remaster._uncap(prior)
    assert calls[-1] == 1.0


def test_an_existing_cap_is_kept_and_restored(monkeypatch):
    calls = _card(monkeypatch, free=3, prior=0.4)
    assert remaster._cap_to_free() is None and calls == []
    calls = _card(monkeypatch, free=1, prior=0.6)
    prior = remaster._cap_to_free()
    remaster._uncap(prior)
    assert prior == 0.6 and calls[-1] == 0.6


@pytest.mark.parametrize("free, env, limit", [(0.1, None, None),
                                               (12, None, None),
                                               (3, "0", None)])
def test_not_capped(monkeypatch, free, env, limit):
    calls = _card(monkeypatch, free=free)
    if env:
        monkeypatch.setenv("KUKKIRI_LAST_PASS_CAP", env)
    if limit:
        monkeypatch.setenv("KUKKIRI_GPU_MEMORY_GB", limit)
    assert remaster._cap_to_free() is None and calls == []


@pytest.mark.parametrize("hw, card, batch", [((2160, 3840), 16, 8), ((2160, 3840), 24, 32), ((1080, 1920), 16, 32)])
def test_decode_batch(monkeypatch, hw, card, batch):
    import types

    monkeypatch.delenv("KUKKIRI_GPU_MEMORY_GB", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=card * GB))
    assert remaster._decode_batch(hw) == batch
