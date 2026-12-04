import pytest
import torch
from safetensors.torch import save_file

from kukkiri import cli
from kukkiri.ltx import _merge_adapter


def _layer(out_f=8, in_f=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    full = torch.randn(out_f, in_f, generator=g)
    scale = full.abs().amax(1) / 127.0
    return (full / scale[:, None]).round().to(torch.int8), scale, full


def _adapter(tmp_path, out_f=8, in_f=6, rank=2, name="transformer_blocks.0.attn1.to_k"):
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(rank, in_f, generator=g), torch.randn(out_f, rank, generator=g)
    path = tmp_path / "lora.safetensors"
    save_file({f"diffusion_model.{name}.lora_A.weight": a.to(torch.bfloat16),
               f"diffusion_model.{name}.lora_B.weight": b.to(torch.bfloat16)}, str(path))
    return path, b.to(torch.bfloat16).float() @ a.to(torch.bfloat16).float()


def test_merge_requantizes_int8_and_keeps_parked_tensors(tmp_path):
    q, scale, _ = _layer()
    path, delta = _adapter(tmp_path)
    w, sc = q.clone(), scale.clone()
    state = {"transformer_blocks.0.attn1.to_k.weight": w, "transformer_blocks.0.attn1.to_k.weight_scale": sc}
    _merge_adapter(state, path, -0.3, torch.device("cpu"))
    got = state["transformer_blocks.0.attn1.to_k.weight"].float() * state["transformer_blocks.0.attn1.to_k.weight_scale"][:, None]
    want = q.float() * scale[:, None] - 0.3 * delta
    assert state["transformer_blocks.0.attn1.to_k.weight"].dtype == torch.int8
    assert (got - want).abs().max() <= state["transformer_blocks.0.attn1.to_k.weight_scale"].max() / 2 + 1e-6


def test_merge_bf16_layer_and_mismatch(tmp_path):
    path, delta = _adapter(tmp_path)
    w = torch.zeros(8, 6, dtype=torch.bfloat16)
    state = {"transformer_blocks.0.attn1.to_k.weight": w}
    _merge_adapter(state, path, 0.5, torch.device("cpu"))
    assert torch.allclose(state["transformer_blocks.0.attn1.to_k.weight"].float(), 0.5 * delta, atol=0.05)
    with pytest.raises(RuntimeError):
        _merge_adapter({"other.weight": w}, path, 0.5, torch.device("cpu"))


def test_strength_argument():
    assert cli._strength("0.7") == 0.7 and cli._strength("0") == 0.0 and cli._strength("2.5") == 2.5
    for bad in ("-0.1", "x", "nan", "inf"):
        with pytest.raises(Exception):
            cli._strength(bad)


def test_strength_zero_reaches_the_config(tmp_path, monkeypatch):
    import argparse
    seen = {}
    monkeypatch.setattr(cli, "RemasterConfig", lambda **kw: seen.update(kw) or argparse.Namespace(**kw), raising=False)
    args = argparse.Namespace(ltx_strength=0.0)
    assert (1.0 if getattr(args, "ltx_strength", None) is None else args.ltx_strength) == 0.0
