import numpy as np
import torch

from kukkiri import detector, ltx, w8a16


class PixelNorm(torch.nn.Module):
    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.dim, self.eps = dim, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt((x * x).mean(self.dim, keepdim=True) + self.eps)


def test_v100_encoder_fp32_threshold():
    assert ltx.FP16_ENCODER_FP32_FROM == 7


def test_v100_pixel_norm_fp32_reduction():
    x = torch.full((1, 4, 3), 300.0, dtype=torch.float16)
    holder = torch.nn.Sequential(PixelNorm())
    assert holder(x).float().abs().max() < 0.5
    ltx._fp32_norms(holder)
    y = holder(x)
    assert y.dtype == torch.float16 and torch.allclose(y.float(), torch.ones_like(y.float()), atol=1e-2)


def test_w8a16_custom_op_fake():
    rows = torch.empty((4, 16), dtype=torch.float16, device="meta")
    w = torch.empty((8, 16), dtype=torch.int8, device="meta")
    s = torch.empty((8,), dtype=torch.float32, device="meta")
    out = w8a16.w8a16_linear(rows, w, s, None)
    assert tuple(out.shape) == (4, 8)
    assert out.dtype == torch.float16


def test_detector_model_input_vectorized():
    frames_np = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
    out_np = detector._model_input(frames_np, torch.device("cpu"), 32)
    assert tuple(out_np.shape) == (3, 3, 32, 32)

    frames_t = [torch.zeros((64, 64, 3), dtype=torch.uint8) for _ in range(2)]
    out_t = detector._model_input(frames_t, torch.device("cpu"), 32)
    assert tuple(out_t.shape) == (2, 3, 32, 32)
