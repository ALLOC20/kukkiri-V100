import pytest
import torch

from kukkiri import limits, remaster
from kukkiri.errors import Explained


@pytest.fixture
def card(monkeypatch):
    def set_free(gb, reserved_gb=0.0, cap=0.0):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(gb * 2**30), int(96 * 2**30)))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: int(reserved_gb * 2**30))
        monkeypatch.setattr(limits, "gpu_memory_cap", lambda: cap)
    return set_free


def test_8k_vr_is_refused_up_front_on_a_24_gb_card(card):
    card(21.7)
    with pytest.raises(Explained, match="8192x4096 video needs about 24 GB"):
        remaster._check_frame_room((4096, 8192), 134)


def test_8k_vr_fits_a_32_gb_card_and_4k_vr_a_16_gb_one(card):
    card(29.7)
    remaster._check_frame_room((4096, 8192), 134)
    card(12.0)
    remaster._check_frame_room((2048, 4096), 134)


def test_the_gpu_memory_limit_is_named(card):
    card(80.0, reserved_gb=1.0, cap=18.0)
    with pytest.raises(Explained, match="within the GPU memory limit"):
        remaster._check_frame_room((4096, 8192), 134)
