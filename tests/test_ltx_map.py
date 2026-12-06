import json

import pytest

torch = pytest.importorskip("torch")

from kukkiri import ltx, remaster


@pytest.mark.parametrize("env, want", [(None, False), ("0", False), ("1", True)])
def test_blocks_are_read_from_the_file_only_when_asked(monkeypatch, env, want):
    monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: 16)
    monkeypatch.delenv("KUKKIRI_LTX_MAP", raising=False) if env is None else monkeypatch.setenv("KUKKIRI_LTX_MAP", env)
    assert remaster._ltx_map_blocks() is want


def _safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        dt = {torch.int8: "I8", torch.bfloat16: "BF16", torch.float32: "F32"}[t.dtype]
        header[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def test_mapped_weights_equal_read_ones(tmp_path):
    g = torch.Generator().manual_seed(0)
    tensors = {"blk.1.a.weight": torch.randint(-127, 128, (64, 32), generator=g, dtype=torch.int8),
               "blk.1.a.weight_scale": torch.rand(64, generator=g),
               "blk.1.b.weight": torch.randint(-127, 128, (16, 32), generator=g, dtype=torch.int8),
               "blk.0.weight": torch.randint(-127, 128, (8, 8), generator=g, dtype=torch.int8)}
    path = tmp_path / "m.safetensors"
    _safetensors(path, tensors)
    on_host = lambda name: name.startswith("blk.1")
    plain = ltx._read_to_device(path, torch.device("cpu"), on_host)
    mapped = ltx._read_to_device(path, torch.device("cpu"), on_host, mapped=True)
    for k, t in tensors.items():
        assert torch.equal(plain[k], t) and torch.equal(mapped[k], t)
    gap = mapped["blk.1.b.weight"].data_ptr() - mapped["blk.1.a.weight"].data_ptr()
    assert gap == 64 * 32 + 64 * 4
    assert not any(t.is_pinned() for t in mapped.values())


@pytest.mark.parametrize("rows", [4, 32])
@pytest.mark.parametrize("extra", [-0.3, 0.5])
def test_adapter_at_run_time(rows, extra):
    g = torch.Generator().manual_seed(1)
    out_f, in_f, r = 64, 128, 8
    w = torch.randint(-127, 128, (out_f, in_f), generator=g, dtype=torch.int8)
    sc = torch.rand(out_f, generator=g) * 0.01
    a, b = torch.randn(r, in_f, generator=g) * 0.3, torch.randn(out_f, r, generator=g) * 0.3
    lin = ltx.Int8Linear(in_f, out_f, False)
    lin.weight, lin.weight_scale = w, sc
    x = torch.randn(rows, in_f, generator=g)
    plain = lin(x)
    lin.register_buffer("lora_a", a.bfloat16())
    lin.register_buffer("lora_b", b.bfloat16())
    lin.lora_scale = extra
    effect = lin(x) - plain
    want = x @ (b @ a * extra).t()
    assert want.abs().mean() > 10 * (plain - x @ (w.float() * sc[:, None]).t()).abs().mean()
    assert torch.allclose(effect, want, rtol=0.05, atol=0.05 * want.abs().max().item())
