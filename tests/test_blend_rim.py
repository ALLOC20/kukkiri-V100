import torch

from kukkiri.streaming import MATCH_MEAN_BLOCKS, _match_local_mean

BLOCK = 30


def _scene(h=300, w=300):
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    base = 100 + 40 * torch.sin(x / 23) * torch.cos(y / 31)
    return base.expand(3, h, w).clone()


def test_mean_match_removes_a_small_gain():
    src = _scene()
    crop = src * 1.013
    out = _match_local_mean(crop, src, None, MATCH_MEAN_BLOCKS * BLOCK)
    assert (out - src).abs().mean() < 0.3 < (crop - src).abs().mean()


def test_mean_match_keeps_a_bright_area_under_a_coarse_mosaic():
    y, x = torch.meshgrid(torch.arange(400, dtype=torch.float32), torch.arange(400, dtype=torch.float32), indexing="ij")
    truth = torch.full((400, 400), 90.0)
    truth[((x - 200) ** 2 + (y - 200) ** 2) < 60**2] = 200.0
    truth = truth.expand(3, 400, 400).clone()
    coarse = 3 * BLOCK
    mosaic = torch.nn.functional.avg_pool2d(truth[None], coarse, ceil_mode=True)
    mosaic = torch.nn.functional.interpolate(mosaic, scale_factor=coarse, mode="nearest")[0, :, :400, :400]
    out = _match_local_mean(truth.clone(), mosaic, None, MATCH_MEAN_BLOCKS * BLOCK)
    assert (out - truth).abs().mean() < 1.0
