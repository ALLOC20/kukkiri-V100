import os
import types

import numpy as np
import torch

from kukkiri import w8a16


class PixelNorm(torch.nn.Module):
    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.dim, self.eps = dim, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt((x * x).mean(self.dim, keepdim=True) + self.eps)


def test_v100_encoder_fp32_threshold():
    from kukkiri import ltx

    assert ltx.FP16_ENCODER_FP32_FROM == 7


def test_v100_pixel_norm_fp32_reduction():
    from kukkiri import ltx

    x = torch.full((1, 4, 3), 300.0, dtype=torch.float16)
    holder = torch.nn.Sequential(PixelNorm())
    assert holder(x).float().abs().max() < 0.5
    ltx._fp32_norms(holder)
    y = holder(x)
    assert y.dtype == torch.float16 and torch.allclose(y.float(), torch.ones_like(y.float()), atol=1e-2)


def test_memory_efficient_pixel_norm_inplace_avoids_fp16_overflow(monkeypatch):
    from ltx_core.model.video_vae import memory_efficient_decode as med

    from kukkiri import ltx

    orig = med._pixel_norm_inplace
    try:
        x_bad = torch.full((1, 4, 2, 2, 2), 300.0, dtype=torch.float16)
        orig(x_bad)
        assert x_bad.float().abs().max() < 0.5

        ltx._install_fp32_memory_efficient_norm()
        x_good = torch.full((1, 4, 2, 2, 2), 300.0, dtype=torch.float16)
        med._pixel_norm_inplace(x_good)
        assert x_good.dtype == torch.float16
        assert torch.allclose(x_good.float(), torch.ones_like(x_good.float()), atol=1e-2)

        x_f32 = torch.full((1, 4, 2, 2, 2), 300.0, dtype=torch.float32)
        med._pixel_norm_inplace(x_f32)
        assert torch.allclose(x_f32, torch.ones_like(x_f32), atol=1e-5)
    finally:
        monkeypatch.setattr(med, "_pixel_norm_inplace", orig)
        med._pixel_norm_inplace = orig


def test_w8a16_custom_op_fake():
    rows = torch.empty((4, 16), dtype=torch.float16, device="meta")
    w = torch.empty((8, 16), dtype=torch.int8, device="meta")
    s = torch.empty((8,), dtype=torch.float32, device="meta")
    out = w8a16.w8a16_linear(rows, w, s, None)
    assert tuple(out.shape) == (4, 8)
    assert out.dtype == torch.float16


def test_detector_model_input_vectorized():
    from kukkiri import detector

    frames_np = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
    out_np = detector._model_input(frames_np, torch.device("cpu"), 32)
    assert tuple(out_np.shape) == (3, 3, 32, 32)

    frames_t = [torch.zeros((64, 64, 3), dtype=torch.uint8) for _ in range(2)]
    out_t = detector._model_input(frames_t, torch.device("cpu"), 32)
    assert tuple(out_t.shape) == (2, 3, 32, 32)


def test_enable_cudnn_depthwise_replaces_rfdetr_wrapper():
    from kukkiri import detector

    class DepthwiseConvBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dwconv = torch.nn.Conv2d(4, 4, 3, padding=1, groups=4)
            self.saw_cudnn = None

        def _depthwise_conv(self, x: torch.Tensor) -> torch.Tensor:
            with torch.backends.cudnn.flags(enabled=False):
                self.saw_cudnn = torch.backends.cudnn.enabled
                return self.dwconv(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._depthwise_conv(x)

    block = DepthwiseConvBlock()
    wrapper = types.SimpleNamespace(model=types.SimpleNamespace(model=block))
    x = torch.randn(1, 4, 8, 8)
    y_before = block(x)
    assert block.saw_cudnn is False

    assert detector._enable_cudnn_depthwise(wrapper) == 1
    assert block._depthwise_conv is not type(block)._depthwise_conv
    block.saw_cudnn = None
    y_after = block(x)
    assert block.saw_cudnn is None
    assert torch.allclose(y_before, y_after)


def test_censor_detector_enables_cudnn_depthwise_on_cuda(monkeypatch, tmp_path):
    from kukkiri import detector

    called = []

    class FakeModel:
        def __init__(self, **kw) -> None:
            self.model = types.SimpleNamespace(model=torch.nn.Identity())

    monkeypatch.setenv("KUKKIRI_RFDETR_CUDNN", "1")
    monkeypatch.setattr(detector, "_checkpoint_resolution", lambda w: None)
    monkeypatch.setattr(detector, "_model_class", lambda s: FakeModel)
    monkeypatch.setattr(detector, "_enable_cudnn_depthwise", lambda m: called.append(m) or 1)

    detector.CensorDetector(tmp_path / "det.pth", device="cpu")
    assert called == []
    detector.CensorDetector(tmp_path / "det.pth", device="cuda")
    assert len(called) == 1


def test_v100_frame_budget_does_not_clobber_ltx(monkeypatch, tmp_path):
    from kukkiri import remaster

    for k in ("KUKKIRI_FRAME_BUDGET_GB", "KUKKIRI_PRIMARY_BATCH", "KUKKIRI_LTX_STAGED", "KUKKIRI_LTX_RESIDENT_BLOCKS"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=16 * 2**30))
    monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: None)

    assert remaster._ltx_resident_blocks() == 0
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "1.5"

    monkeypatch.delenv("KUKKIRI_FRAME_BUDGET_GB")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=24 * 2**30))
    assert remaster._ltx_resident_blocks() == 24
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "2"

    # Full _build_models check: non-LTX gets "3", LTX on 16GB gets "1.5" (not "3")
    from kukkiri import detector as det_mod
    from kukkiri import restorer as res_mod
    from kukkiri import weights as w_mod

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=16 * 2**30))
    monkeypatch.setattr(remaster.device, "pick", lambda: remaster.Device.CUDA)
    monkeypatch.setattr(remaster.device, "half_broken", lambda: False)
    monkeypatch.setattr(w_mod, "restore_detector_dir", lambda d, v=None: d)
    (tmp_path / "detector.pth").write_bytes(b"")
    monkeypatch.setattr(w_mod, "detector_checkpoint", lambda d: d / "det.pth")
    monkeypatch.setattr(w_mod, "restorer_weights", lambda d: d / "res.pth")
    monkeypatch.setattr(det_mod, "CensorDetector", lambda *a, **k: types.SimpleNamespace(fast=False, trt=False))
    monkeypatch.setattr(res_mod, "VideoRestorer", lambda *a, **k: types.SimpleNamespace(graph_batch=1))
    monkeypatch.setattr("kukkiri.ltx.LtxRestorer", lambda *a, **k: types.SimpleNamespace(canvas=512))

    monkeypatch.delenv("KUKKIRI_FRAME_BUDGET_GB")
    remaster._build_models(tmp_path, remaster.RemasterConfig(ltx=True), 0.35, 8)
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "1.5"

    monkeypatch.delenv("KUKKIRI_FRAME_BUDGET_GB")
    remaster._build_models(tmp_path, remaster.RemasterConfig(ltx=False), 0.35, 8)
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "3"


def test_plan_subproc_returns_bounds_without_parent_cuda(tmp_path):
    from kukkiri import split

    assert split._plan_subproc(tmp_path / "missing.mp4", 1, 30.0, 100, 0.3) == [(0, 100)]
    bounds = split._plan_subproc(tmp_path / "missing.mp4", 2, 30.0, 100, 0.3)
    assert bounds == [(0, 50), (50, 100)]

    class BoomQueue:
        def __init__(self) -> None:
            self.items = []

        def put(self, item) -> None:
            self.items.append(item)

    q = BoomQueue()
    split._plan_worker(q, tmp_path / "missing.mp4", 2, 30.0, 100, 0.3, 1, None)
    assert q.items == [("ok", [(0, 50), (50, 100)])]

    q_err = BoomQueue()
    split._plan_worker(q_err, None, 2, 30.0, None, 0.3, 1, None)  # type: ignore[arg-type]
    assert len(q_err.items) == 1 and q_err.items[0][0] == "err"
    assert isinstance(q_err.items[0][1], BaseException)


def test_ltx_restorer_keeps_memory_efficient_decode_on_volta(monkeypatch, tmp_path):
    from ltx_core.model.video_vae import memory_efficient_decode as med
    import ltx_pipelines.utils.blocks as blocks

    from kukkiri import ltx

    class FakeVAE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_blocks = torch.nn.ModuleList([])
            self.per_channel_statistics = torch.nn.Identity()
            self.conv_norm_out = torch.nn.Identity()
            self.conv_act = torch.nn.Identity()
            self.conv_out = torch.nn.Identity()
            self.disabled = False

    class FakeBuilder:
        def __init__(self, mod) -> None:
            self._mod = mod

        def build(self, **kw):
            return self._mod

    disabled_calls = []
    norm_installs = []
    enc = FakeVAE()
    dec = FakeVAE()

    monkeypatch.setattr("kukkiri.weights.ltx_paths", lambda p, v=None: (tmp_path / "tr", tmp_path / "vae", tmp_path / "prompt"))
    monkeypatch.setattr(ltx, "load_file", lambda p: {"video_encoding": torch.zeros(1, 1)})
    monkeypatch.setattr(ltx, "_load_transformer", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(ltx, "_prepare_int8_linear", lambda *a, **k: None)
    monkeypatch.setattr(ltx, "_fp16_vae", lambda *a, **k: None)
    monkeypatch.setattr(ltx, "_fp32_norms", lambda *a, **k: None)
    monkeypatch.setattr(ltx, "_install_fp32_memory_efficient_norm", lambda: norm_installs.append(True))
    monkeypatch.setattr(blocks, "ImageConditioner", lambda *a, **k: types.SimpleNamespace(_encoder_builder=FakeBuilder(enc)))
    monkeypatch.setattr(blocks, "VideoDecoder", lambda *a, **k: types.SimpleNamespace(_prepared_builder=lambda: FakeBuilder(dec)))
    monkeypatch.setattr(med, "disable_memory_efficient_decode", lambda d: disabled_calls.append(d) or d)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.delenv("KUKKIRI_LTX_COMPILE_VAE", raising=False)
    monkeypatch.delenv("KUKKIRI_LTX_MEM_EFFICIENT_DECODE", raising=False)

    restorer = ltx.LtxRestorer(tmp_path, device="cpu", compile=False, resident_blocks=None)
    assert restorer.decoder is dec
    assert disabled_calls == []
    assert norm_installs == [True]

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 9))
    monkeypatch.setenv("KUKKIRI_LTX_KITCHEN", "0")
    restorer_ada = ltx.LtxRestorer(tmp_path, device="cpu", compile=False, resident_blocks=None)
    assert restorer_ada.decoder is dec
    assert disabled_calls == [dec]


def test_ffmpeg_calls_isolate_stdin_and_preserve_tty_echo(monkeypatch, tmp_path):
    import ast
    import pathlib
    import subprocess

    # 1. Verify every subprocess.run/Popen in media modules passes stdin=... (DEVNULL or PIPE).
    pkg = pathlib.Path(__file__).resolve().parents[1] / "kukkiri"
    media_mods = ("gate.py", "mux.py", "preview.py", "video_io.py", "video_io_gpu.py", "video_io_sw.py")
    for name in media_mods:
        py = pkg / name
        tree = ast.parse(py.read_text(), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess" and node.func.attr in ("run", "Popen"):
                    kw = {k.arg: k.value for k in node.keywords if k.arg}
                    assert "stdin" in kw, f"{py.name}:{node.lineno} missing stdin=... in subprocess.{node.func.attr}"

    # 2. Verify gate._reader passes -nostdin and stdin=DEVNULL and leaves a real PTY's ECHO flag intact.
    from kukkiri import gate, video_io

    video_io.frame_rate_mode("ffmpeg", "passthrough")
    seen = []

    class FakeProc:
        pass

    def fake_popen(cmd, **kw):
        seen.append((cmd, kw))
        return FakeProc()

    with monkeypatch.context() as m:
        m.setattr(gate.subprocess, "Popen", fake_popen)
        gate._reader(tmp_path / "in.mp4", "ffmpeg", 320, 180, 0.0, 1.0)
    assert len(seen) == 1
    assert "-nostdin" in seen[0][0]
    assert seen[0][1].get("stdin") is subprocess.DEVNULL

    if os.name != "nt":
        import pty
        import sys
        import termios

        master, slave = pty.openpty()
        try:
            before = termios.tcgetattr(slave)
            assert bool(before[3] & termios.ECHO)
            src = tmp_path / "clip.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i",
                 "testsrc=size=64x64:rate=25:duration=1", str(src)],
                stdin=subprocess.DEVNULL, check=True,
            )
            # Spawn ffmpeg with slave PTY as our own stdin; -nostdin + DEVNULL must leave ECHO intact even if killed.
            code = (
                "from pathlib import Path; from kukkiri.gate import _reader; "
                f"p = _reader(Path({str(src)!r}), 'ffmpeg', 64, 64, 0.0, None); "
                "p.stdout.read(64 * 64 * 3); p.kill(); p.wait()"
            )
            subprocess.run([sys.executable, "-c", code], stdin=slave, check=True)
            after = termios.tcgetattr(slave)
            assert bool(after[3] & termios.ECHO)
        finally:
            os.close(master)
            os.close(slave)


def test_fp32_norms_skips_native_torch_norms_but_wraps_custom():
    from kukkiri import ltx

    class CustomNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float16))
            self.seen_dtype = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_dtype = x.dtype
            return x * self.weight

    class AdaNormBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, dtype=torch.float16)

    holder = torch.nn.Module()
    holder.rms = torch.nn.RMSNorm(4, dtype=torch.float16)
    holder.ln = torch.nn.LayerNorm(4, dtype=torch.float16)
    holder.custom = CustomNorm()
    holder.ada = AdaNormBlock()

    orig_rms_fwd = holder.rms.forward
    orig_ln_fwd = holder.ln.forward

    ltx._fp32_norms(holder)

    # Native PyTorch RMSNorm/LayerNorm already accumulate in FP32 and must remain FP16 without lambda copies.
    assert holder.rms.weight.dtype == torch.float16 and holder.rms.forward == orig_rms_fwd
    assert holder.ln.weight.dtype == torch.float16 and holder.ln.forward == orig_ln_fwd
    # Linear containers stay FP16 while custom non-PyTorch norm classes still run in FP32.
    assert holder.ada.linear.weight.dtype == torch.float16
    assert holder.custom.weight.dtype == torch.float32
    y = holder.custom(torch.ones((1, 4), dtype=torch.float16))
    assert holder.custom.seen_dtype == torch.float32 and y.dtype == torch.float16


def test_read_to_device_fp16_casts_bfloat16_and_non_scale_float32(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from kukkiri import ltx

    if not torch.cuda.is_available():
        return
    g = torch.Generator().manual_seed(7)
    ts = {
        "a.weight": torch.randn(32, 16, generator=g).to(torch.bfloat16),
        "b.bias": torch.randn(16, generator=g),
        "c.q.weight": torch.randint(-127, 127, (16, 16), generator=g, dtype=torch.int8),
        "c.q.weight_scale": torch.rand(16, generator=g),
    }
    p = tmp_path / "fp16.safetensors"
    save_file(ts, str(p))
    for budget in (1 << 62, 0):
        monkeypatch.setattr(ltx, "_pin_budget", lambda b=budget: b)
        got = ltx._read_to_device(p, torch.device("cuda"), fp16=True)
        assert got["a.weight"].device.type == "cuda" and got["a.weight"].dtype == torch.float16
        assert torch.allclose(got["a.weight"].cpu().float(), ts["a.weight"].float(), atol=1e-2)
        assert got["b.bias"].dtype == torch.float16
        assert torch.allclose(got["b.bias"].cpu().float(), ts["b.bias"], atol=1e-2)
        assert got["c.q.weight"].dtype == torch.int8 and torch.equal(got["c.q.weight"].cpu(), ts["c.q.weight"])
        assert got["c.q.weight_scale"].dtype == torch.float32 and torch.equal(got["c.q.weight_scale"].cpu(), ts["c.q.weight_scale"])


def test_union_rect_and_blend_mask_prefetch_match_sum_crops():
    from kukkiri.geometry import blend_alpha
    from kukkiri.streaming import AlphasAhead, _accumulate_job_gpu, _blend_frame_gpu, _union_rect

    tr = types.SimpleNamespace(
        track_id=1,
        masks={0: np.ones((64, 64), np.float32)},
        ltx_frames=set(),
        fade={},
    )
    cc = types.SimpleNamespace(pads=[(0, 0)], sizes=[(16, 16)], rects=[(8, 12, 24, 28)], fish=None, eye=0)
    cc2 = types.SimpleNamespace(pads=[(0, 0)], sizes=[(16, 16)], rects=[(12, 16, 32, 36)], fish=None, eye=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    restored = torch.full((1, 16, 16, 3), 200.0, dtype=torch.float32, device=dev)
    acc: dict = {}
    _accumulate_job_gpu(tr, [0], {0: 0.5}, cc, restored, 1, acc)
    _accumulate_job_gpu(tr, [0], {0: 0.5}, cc2, restored, 1, acc)
    rect = _union_rect(acc[(1, 0)])
    assert rect == (8, 12, 32, 36)
    alpha = blend_alpha(tr.masks[0], rect, (64, 64))
    assert alpha.ndim == 2 and alpha.shape[0] > 0 and alpha.shape[1] > 0
    if torch.cuda.is_available():
        ahead = AlphasAhead((64, 64))
        try:
            frame = torch.zeros((64, 64, 3), dtype=torch.uint8, device="cuda")
            assert _blend_frame_gpu(0, [tr], acc, frame, (64, 64), ahead=ahead)
            assert int(frame[14, 14].max().item()) > 0
        finally:
            ahead.close(cancel=True)

