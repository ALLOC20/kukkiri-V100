from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_EXT = None
_FAILED = False


def get_ext():
    global _EXT, _FAILED
    if _EXT is not None:
        return _EXT
    if _FAILED or os.environ.get("KUKKIRI_W8A16_KERNEL", "1") == "0":
        return None
    try:
        from torch.utils.cpp_extension import load

        src = Path(__file__).with_name("w8a16_volta.cu")
        build_dir = Path.home() / ".cache" / "kukkiri" / "w8a16_sm70"
        build_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        _EXT = load(
            name="kukkiri_w8a16_volta",
            sources=[str(src)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_70"],
            build_directory=str(build_dir),
            verbose=False,
        )
        return _EXT
    except Exception as e:
        _FAILED = True
        logger.warning(f"w8a16_volta kernel build failed, using PyTorch fallback: {e}")
        return None


@torch.library.custom_op("kukkiri::w8a16_linear", mutates_args=())
def w8a16_linear(rows: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                 bias: torch.Tensor | None) -> torch.Tensor:
    ext = get_ext()
    assert ext is not None
    return ext.forward(rows, weight, weight_scale, bias)


@w8a16_linear.register_fake
def _w8a16_linear_fake(rows: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                       bias: torch.Tensor | None) -> torch.Tensor:
    return rows.new_empty((rows.shape[0], weight.shape[0]))
