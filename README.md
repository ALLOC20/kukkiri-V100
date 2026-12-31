<img src="docs/media/logo.png" width="96" alt="kukkiri logo">

# kukkiri (V100 Fork)

> **NVIDIA Tesla V100 (`sm70`, 16 GB) Fork of [`treehog2/kukkiri`](https://github.com/treehog2/kukkiri) `v0.20.0`**
> Native FP16 TensorCore `W8A16` kernel + zero-OOM `one pass` (`staged=False`) execution for `kiyo-ltx-v1.2` (`detector-v2`), `kiyo-ltx-v1.1`, `kiyo-ltx-v1`, and `kiyo-v4`.

### V100 Speed & VRAM at a Glance (`Tesla V100-SXM2-16GB`)

#### 1. End-to-End Real Video (`kiyo-ltx`, `1920×1080`, `one pass`)

| Test Video | Model & GPU Config | Restored Frames | Inference Time (`done`) | Total Wall (`time`) | Speed / LTX Clip | Card VRAM (Peak / Range) & RAM |
| --- | --- | --- | --- | --- | --- | --- |
| **`test1.mp4`** (`60 s`, 100% mosaic) | **`kiyo-ltx-v1.2` + `det-v2`** (`v0.20.0`, `GPU 1 x16`, `0/48`) | `1798 / 1798`\* | **`290 s` (`4m50s`)** | `5m14.44s` | **`~9 fps`** (`234.8 s` remaster) | **`11.8 GB`** (`10.98 GiB` peak, `p20..p90 1.94–9.11 GiB`) |
| **`test1.mp4`** (`60 s`, 100% mosaic) | `kiyo-ltx-v1.1` (`v0.17.0`, `GPU 1 x16`, `0/48`) | `1931 / 1931` | `306 s` (`5m06s`) | `5m34.53s` | `~9 fps` (`9.3 s` avg, `9.6 s` max) | `11.9 GB` (`11.09 GiB` peak, `5.6 / 15.8 GB` steady), `12.0 GB` locked RAM |
| **`test1.mp4`** (`60 s`, 100% mosaic) | `kiyo-ltx-v1` (`v0.17.0`, `GPU 1 x16`, `0/48`) | `1931 / 1931` | `286 s` (`4m46s`) | `5m14.37s` | `~9 fps` (`249.7 s` remaster) | `12.0 GB` (`11.19 GiB` peak), `12.0 GB` locked RAM |
| **`test3.mp4`** (`8553 s` / `2h22m`, 47.7% mosaic) | `kiyo-ltx-v1` (`v0.15.7`, `GPU 1+0` `x16`+`x8`, **`0/48`**) | `134,052 / 256,329` (`11/11` parts) | **`11,025 s` (`3h03m45s`)** | `184m18.80s` | **`~23.2 fps`** (`7.0–10.1 s` GPU 1, `6.8–10.3 s` GPU 0) | **`11.2 GB` peak** (`5.9–10.7 GB`), `12.0 GB` locked RAM/proc |
| **`test3.mp4`** (`8553 s` / `2h22m`, 47.7% mosaic) | `kiyo-ltx-v1` (`v0.15.7`, `GPU 1+0` `x16`+`x8`, `16/48`) | `134,052 / 256,329` (`11/11` parts) | `11,047 s` (`3h04m07s`) | `184m37.11s` | `~23.1 fps` (`7.0–10.2 s` GPU 1, `7.4–11.0 s` GPU 0) | `15.5 GB` peak (`8.6–14.3 GB`), **`8.0 GB` locked RAM/proc** |
| **`test2.mp4`** (`600 s` / `10 min`, 55.6% mosaic) | `kiyo-ltx-v1` (`v0.15.7`, `GPU 1 x16`, `0/48`) | `11,721 / 17,983` | **`1550 s` (`25m50s`)** | `26m14.80s` | **`~11.6 fps`** (`7.4–9.6 s`/clip) | **`11.9 GB`** peak (`6.1–8.1 GB` steady), `12.0 GB` locked RAM |
| **`test1.mp4`** (`60 s`, GPU 1 busy) | `kiyo-ltx-v1` (`v0.15.7`, `GPU 0 x8`, `0/48`) | `1931 / 1931` | `317 s` (`5m17s`) | `5m45.75s` | `8 fps` (`10.5 s`/clip) | `6.6 / 15.8 GB` steady |

> **Notes**:
> - \*Upstream `v0.19.0+` / `v0.20.0` automatically converts unshown leading frames from lossless cuts (`test1.mp4`: `133` hidden frames converted in `8.5 s`, yielding exact `1798` visible frames, `1` continuous track with `detector-v2`).
> - `kiyo-ltx-v1.1` / `v1.2` merge their `1.3 GB` LoRA into the shared INT8 transformer at load (`+~20 s` startup vs `v1`; same **`~9 fps`** decode/restore throughput).
> - **`0/48` vs `16/48`**: Default **`0/48`** hides PCIe H2D transfers behind `_Prefetch`, matching or slightly beating `16/48` (`11,025 s` vs `11,047 s`) while leaving `>4.6 GB` VRAM headroom (`11.2 GB` vs `15.5 GB` peak). Use `KUKKIRI_LTX_RESIDENT_BLOCKS=16 KUKKIRI_FRAME_BUDGET_GB=1.5 KUKKIRI_PRIMARY_BATCH=1` only when host RAM is tight (saves `4.0 GB` locked RAM per GPU worker).

#### 2. Component Speedups vs Alternatives (`Tesla V100-SXM2-16GB`)

| Component | Baseline / Alternative | Optimized V100 (`sm70`) | Speedup & Impact |
| --- | --- | --- | --- |
| **Transformer `Int8Linear` (`4096×4096`)** | `12.464 ms` (BF16) / `9.798 ms` (FP32) | **`1.674 ms`** (`w8a16_volta`) | **`7.45×`** vs BF16 · **`5.85×`** vs FP32 |
| **LTX `17×512×512` Clip (`color_bars`)** | `8.801 s` (true BF16, eager) | **`2.677 s`** (compiled `w8a16` + FP16 norm) | **`3.29×`** faster · `MAE <= 0.79/255` |
| **Transformer Norm Optimization (6 patterns)** | `3.799 s` avg (wrapped `RMSNorm`/`LayerNorm`) | **`2.647 s` avg** (`2.595–2.677 s` on 7 patterns) | **`30.3%` faster** (`Command Buffer Full` fixed) |
| **VAE Encoder (`17×512×512`)** | `1641–1893 ms` (FP32) / `552–575 ms` (`from=5`) | **`403.9–415.6 ms`** (`from=7`) | **`4.06×–4.56×`** vs FP32 · **`~1.36×`** vs upstream |
| **VAE Round-Trip (`Encode+Decode`)** | `1803–1959 ms` · `4066–4117 MiB` (FP32) | **`359.5–386.6 ms`** · `3592–3618 MiB` | **`5.0×–5.3×`** faster · `PSNR 56.5–77.2 dB` |
| **Decoder Tiled Decode VRAM** | `3.05 GiB` (`3.43 GiB` res., `1.589 s`) | **`1.72 GiB`** (`1.91 GiB` res., `1.215 s`) | **`-1.33 GiB` VRAM** · **`1.31×`** faster · `0` NaN |

---

### Why FP16 Replaces BF16 & Why Encoder Layers 7–8 Stay FP32

```text
Input ([-1,1], FP16) ─▶ Encoder down_blocks[0..6] (FP16 TensorCores, max |x| = 849.45)
                             │
                             ▼  1024-ch 3D conv amplifies ~287× ─▶ 181k–228k (> 65,504 FP16 max!)
                        Encoder down_blocks[7..8] + conv_norm_out/conv_out (Promoted to FP32, 0 NaN)
                             │
                             ▼
                        Transformer w8a16_volta (FP16 TensorCore GEMM, FP32 scales & native RMSNorm/LayerNorm)
                             │
                             ▼
                        Decoder (FP16 + tiled memory_efficient_decode + FP32 vector_norm) ─▶ Output (FP32→uint8)
```

- **Why FP16 instead of BF16**: V100 (`sm70`) only has **FP16 TensorCores** (BF16 requires Ampere `sm80+`, `torch._int_mm` INT8 requires Turing `sm75+`). TensorCores accumulate in FP32 internally; `.weight_scale`, LoRA residuals, `PixelNorm`, and PyTorch's CUDA `RMSNorm`/`LayerNorm` reductions all stay FP32.
- **Why `FP16_ENCODER_FP32_FROM = 7`**: Activations stay `<= 849.45` through `down_blocks[6]`, then jump to **`181,384–228,528`** in `down_blocks[7..8]` (overflowing `65,504` into 100% NaN even on pure black) until `conv_norm_out` rescales back to `6.30`. Keeping `5..6` in FP16 gives **~1.36×** faster encoding than upstream's `from=5` with `0` NaNs.

<details>
<summary><strong>Detailed Benchmarks: Extreme Images & Microbenchmarks</strong></summary>

#### 1. `4096×4096×4096` `Int8Linear` Microbenchmark (`GPU 0`)

| Mode | Latency | Peak Alloc | Speedup vs BF16 |
| --- | --- | --- | --- |
| **`w8a16_volta` (CUDA bit-dequant + FP16 TensorCore `addmm`)** | **`1.674 ms`** | **`216.1 MiB`** | **`7.45×`** |
| Naive PyTorch FP16 dequant (`w.half() * s.half()`) | `1.924 ms` | `216.2 MiB` | `6.48×` |
| FP32 scalar CUDA-core dequant + GEMM | `9.798 ms` | `280.2 MiB` | `1.27×` |
| BF16 scalar-emulated GEMM on V100 | `12.464 ms` | `216.2 MiB` | `1.00×` |

#### 2. VAE Encoder Threshold Ablation (`17×512×512`, Extreme Patterns)

| Pattern | FP32 Ref (ms) | FP32 Peak `abs_max` (`db0..6` / `db7..8`) | All-FP16 (`from=99`) | `from=8` | **`from=7` (V100)** | `from=5` (Upstream) |
| --- | --- | --- | --- | --- | --- | --- |
| `black` | `1893.3` | `<=849.45` / `228,528` | `522.0 ms`, **NaN** (`163,840` bad) | `410.8 ms`, **NaN** (`163,840` bad) | **`415.6 ms`**, `0` NaN, `max_err=0.0145`, `cos=0.999993` | `566.7 ms`, `0` NaN, `max_err=0.0144`, `cos=0.999994` |
| `white` | `1640.5` | — | `379.6 ms`, **NaN** (`163,840` bad) | `397.1 ms`, **NaN** (`163,840` bad) | **`403.9 ms`**, `0` NaN, `max_err=0.0166`, `cos=0.999996` | `551.6 ms`, `0` NaN, `max_err=0.0169`, `cos=0.999997` |
| `checker_1px_st` | `1689.2` | — | `380.5 ms`, **NaN** (`163,840` bad) | `400.6 ms`, **NaN** (`163,840` bad) | **`405.5 ms`**, `0` NaN, `max_err=0.0113`, `cos=0.999991` | `558.5 ms`, `0` NaN, `max_err=0.0112`, `cos=0.999991` |
| `checker_32px_st` | `1743.4` | — | `385.3 ms`, **NaN** (`163,840` bad) | `403.9 ms`, **NaN** (`163,840` bad) | **`410.9 ms`**, `0` NaN, `max_err=0.0127`, `cos=1.000002` | `561.6 ms`, `0` NaN, `max_err=0.0125`, `cos=1.000002` |
| `neon_grid` | `1763.4` | — | `389.9 ms`, **NaN** (`163,840` bad) | `408.8 ms`, **NaN** (`163,840` bad) | **`414.0 ms`**, `0` NaN, `max_err=0.0092`, `cos=1.000004` | `562.8 ms`, `0` NaN, `max_err=0.0089`, `cos=1.000005` |
| `binary_noise` | `1800.6` | — | `388.9 ms`, **NaN** (`163,840` bad) | `409.7 ms`, **NaN** (`163,840` bad) | **`415.3 ms`**, `0` NaN, `max_err=0.0227`, `cos=1.000002` | `574.5 ms`, `0` NaN, `max_err=0.0224`, `cos=1.000002` |

<sub>In `from=99` and `from=8`, `down_blocks[7]` saturated at `65,440.0` (`491,188` non-finite), cascading to `7,864,320` non-finite in `down_blocks[8]`. `cos > 1.0` reflects float32 rounding.</sub>

#### 3. Full VAE Round-Trip & Compiled `LtxRestorer` (`17×512×512`)

| Pattern | VAE FP32 (`Encode+Decode`) | VAE V100 FP16 (`from=7`) | Decode PSNR vs FP32 | Full `LtxRestorer` (`compile=True`, `GPU 1`) |
| --- | --- | --- | --- | --- |
| `black` | `1803.0 ms` (`4066 MiB`) | **`360.6 ms`** (`3592 MiB`), `0` NaN | `73.35 dB` (`MAE=0.00035`) | **`2.618 s`**, `2.74 GiB` (`mean=76.21`) |
| `white` | `1879.1 ms` (`4117 MiB`) | **`359.5 ms`** (`3618 MiB`), `0` NaN | `77.20 dB` (`MAE=0.00022`) | **`2.624 s`**, `2.74 GiB` (`mean=235.47`) |
| `checker_1px_st` | `1922.6 ms` (`4117 MiB`) | **`362.7 ms`** (`3618 MiB`), `0` NaN | `66.87 dB` (`MAE=0.00067`) | **`2.606 s`**, `2.74 GiB` (`mean=145.66`) |
| `checker_32px_st` | `—` | `—` | `—` | **`2.598 s`**, `2.74 GiB` (`mean=96.01`) |
| `neon_grid` | `1944.1 ms` (`4117 MiB`) | **`377.2 ms`** (`3618 MiB`), `0` NaN | `56.47 dB` (`MAE=0.00220`) | **`2.595 s`**, `2.74 GiB` (`mean=39.74`) |
| `color_bars` | `1958.9 ms` (`4117 MiB`) | **`370.3 ms`** (`3618 MiB`), `0` NaN | `70.86 dB` (`MAE=0.00043`) | **`2.677 s`**, `2.74 GiB` (`mean=128.35`) |
| `binary_noise` | `1953.7 ms` (`4117 MiB`) | **`386.6 ms`** (`3618 MiB`), `0` NaN | `57.83 dB` (`MAE=0.00195`) | **`2.639 s`**, `2.74 GiB` (`mean=134.64`) |

</details>

<details>
<summary><strong>All Modifications vs Upstream <code>v0.20.0</code></strong></summary>

- **Upstream `v0.17.1–v0.20.0` Included (ROCm/AMD & Apple Silicon `mps` excluded)**: `kiyo-ltx-v1.2`, `detector-v2`, `training/` LoRA trainer, one-shot long video splitting, VR 16 GB support, `kukkiri estimate`, `--live` HLS streaming, `--patch` / `apply`, custom models (`--model <folder>`), `AlphasAhead` async alpha blending (`streaming.py`), `_any_length` compile wrapper, 12/16 GB `one pass` scheduler, `KUKKIRI_TEMP`, non-UTF-8 mux fix, and hidden-lead-frame conversion (`_unshown_lead`). (`NvFp4Linear` is kept but inactive on V100; requires RTX 50 `sm100/120` + `KUKKIRI_LTX_NVFP4=1` + `comfy_kitchen`.)

- **Volta `W8A16` Kernel**: [`w8a16_volta.cu`](kukkiri/w8a16_volta.cu) + [`w8a16.py`](kukkiri/w8a16.py) (`torch.library.custom_op("kukkiri::w8a16_linear")`), `_prepare_int8_linear()` in [`ltx.py`](kukkiri/ltx.py), `(7, 0)` gate in [`cli.py`](kukkiri/cli.py), TensorRT disabled for `sm < 7.5` in [`remaster.py`](kukkiri/remaster.py), `kukkiri-v100` entry in [`pyproject.toml`](pyproject.toml).
- **FP16 & Precision**: `torch.float16` default (`_read_to_device` + `_cast_fp16`), `FP16_ENCODER_FP32_FROM = 7`, lightweight `linalg.vector_norm` `_fp32_norms` (keeps native `RMSNorm`/`LayerNorm` in FP16), eager VAE (`compile_transformer` retained) in [`ltx.py`](kukkiri/ltx.py).
- **One-Pass 16 GB OOM Fixes**: Retained `memory_efficient_decode` + `_fp32_pixel_norm_inplace` ([`ltx.py`](kukkiri/ltx.py)), removed `rfdetr` global `cudnn.flags` toggle via `_enable_cudnn_depthwise` ([`detector.py`](kukkiri/detector.py)), `1.5 GB` frame budget for 15–20 GB LTX (`1 GB` <15 GB, `2 GB` >=20 GB, `3 GB` non-LTX) ([`remaster.py`](kukkiri/remaster.py)), subprocess `plan()` in `_plan_subproc` ([`split.py`](kukkiri/split.py)), `expandable_segments:True` ([`__init__.py`](kukkiri/__init__.py)).
- **Speedups, TTY & Tests**: Vectorized `_model_input`, `AlphasAhead` + `non_blocking=True` ([`streaming.py`](kukkiri/streaming.py)), async batch feed ([`staged.py`](kukkiri/staged.py)), subprocess keyframe check & `-q` filter ([`cli.py`](kukkiri/cli.py)), `-nostdin` + `stdin=DEVNULL` across all `ffmpeg`/`ffprobe` calls, FFmpeg `< 7.0` `mov_text` + `setts` guard (`_shortens_packets()`), tests in [`tests/test_v100_ops.py`](tests/test_v100_ops.py) & [`tests/test_alloc_conf.py`](tests/test_alloc_conf.py).

</details>

Restore mosaic-censored video. kukkiri finds the pixelated areas in every frame, follows them through the scene and
rebuilds what is under them, then writes the result back into the original video with its sound. It streams the
video, so a two-hour film needs no more memory than a two-minute clip.

It also works the other way: [`kukkiri add-mosaic`](#add-mosaics) adds a block mosaic over the areas that are
normally censored.

> **kukkiri is in beta.** Please expect some issues and regular updates.

[![original, mosaic and kukkiri side by side](docs/media/strawberry.webp)](docs/media/strawberry.mp4)

*Left to right: original, mosaic, kukkiri (kiyo-ltx-v1, `--sensitivity high`). An AI-generated clip with a synthetic mosaic; click for the full-quality video.*

## Requirements

- An NVIDIA Tesla V100 (Volta compute capability 7.0+) or GTX 16-series / RTX 20-series / newer GPU (7.5+) and driver 580 or newer
- With pip: Python 3.10+ and `ffmpeg` on the `PATH` (the Windows app includes both)

## Install

### Windows

Download the installer, [kukkiri-setup.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup.exe)
(about 3 GB), and follow the [Windows guide](docs/windows.md), which walks through installing and using the app with
screenshots.

On Windows, use the installer rather than pip: a working pip setup needs NVIDIA's package index
(`--extra-index-url https://pypi.nvidia.com`), PyTorch's CUDA 13 builds, ffmpeg on the `PATH` and the CUDA 12 runtime
next to PyNvVideoCodec, all of which the installer brings with it. A plain `pip install` can pick a CPU-only PyTorch
or versions that do not work together.

### Linux

```
git clone https://github.com/ALLOC20/kukkiri-V100 && cd kukkiri-V100
./install.sh            # add --gui for the desktop app
```

Or with Docker (NVIDIA Container Toolkit, driver 580 or newer):

```
docker run --rm --gpus all -v "$PWD:/data" -v "$PWD/weights:/weights" -e KUKKIRI_LOG_DIR=/data/logs \
    ghcr.io/treehog2/kukkiri restore /data/input.mp4 -o /data/restored.mp4 --weights /weights
```

Details, the desktop app, several GPUs and memory settings: [Linux guide](docs/linux.md).

### Mac (Apple Silicon, experimental)

```
brew install ffmpeg
git clone https://github.com/treehog2/kukkiri && cd kukkiri
python3 -m venv .venv && source .venv/bin/activate    # Python 3.10 or newer
pip install .
kukkiri restore input.mp4
```

- `restore` with kiyo-v4 and `add-mosaic` work; VR needs an NVIDIA GPU. kiyo-ltx is experimental here: very slow (about 1 frame a second) and refused on Macs with less than 36 GB of memory. To set it up, in the same environment:

```
pip install ".[ltx]"
LTX=https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip
pip install --no-deps torchaudio==2.11.0 cloudpickle "ltx-core @ $LTX#subdirectory=packages/ltx-core" "ltx-pipelines @ $LTX#subdirectory=packages/ltx-pipelines"
```
- A 2-minute 720p film takes about 2 minutes on a high-end chip; smaller chips will be slower.
- It uses about 3 GB of memory at 1080p and 9 GB at 4K; `--max-1080p` lowers that.

### ComfyUI

[ComfyUI-kukkiri](https://github.com/treehog2/ComfyUI-kukkiri) adds Kukkiri Mosaic Restore and Kukkiri Mosaic Add
nodes (they run an installed kukkiri), plus a core-nodes workflow for the kiyo-ltx LoRA alone.

## Models

| | kiyo-v4 (default) | kiyo-ltx-v1.2 |
|---|---|---|
| Best for | speed | the clearest detail on larger mosaics |
| GPU memory | 6 GB or more (videos above 1080p are restored at 1080p below 8 GB) | 8 GB or more, 6 GB on RTX 30 and newer (slower below 32 GB) |
| First-use download | about 450 MB | about 17 GB |
| Speed on a high-end GPU | a 2-minute 720p film in about 20 seconds | a 10-second 1080p clip in about 45 seconds, including loading the model |

Smaller GPUs are slower. The weights are downloaded on first use ([where they go](docs/weights.md)), and the first run
on a machine takes a few extra minutes to prepare the GPU. kiyo-ltx sends small mosaics to kiyo and the larger ones to
Lightricks' LTX-2.5 video model, fine-tuned to restore mosaics; its memory modes, system memory needs and licence are
in [docs/kiyo-ltx.md](docs/kiyo-ltx.md). The earlier `kiyo-ltx-v1.1` and `kiyo-ltx-v1` are still available.

## Usage

```
kukkiri restore input.mp4 -o restored.mp4
kukkiri restore input.mp4 --model kiyo-ltx-v1.2
kukkiri restore movies/ extra.mkv -o restored/                       # several files and folders, one after another
kukkiri restore input.mp4 -o section.mp4 --start 37:45 --duration 30   # only part (mp4: from the keyframe before)
```

Without `-o` the result goes next to the input as `<name>.kukkiri-<model>.mp4`. Before restoring, kukkiri samples the
file and skips it when there is nothing to restore (already uncensored or already processed). In a batch, a file that
is declined or fails is reported and the rest go on; earlier kukkiri outputs in those folders are left out. Inputs the
GPU decoder cannot read directly (AVI, WMV, MPEG-TS, ...) are converted to MP4 first.

Subtitles are kept. Image subtitles (e.g. Blu-ray) need an `.mkv` output: `-o restored.mkv`.

The output can be played while it is written (`<name>.part`, renamed when done; in the app, **Watch** opens it in VLC,
except with kiyo-ltx on smaller GPUs, where it restores in passes and writes the video only in the last one; see [kiyo-ltx](docs/kiyo-ltx.md)). On an NVIDIA GPU, a video of 15
minutes or more is restored in parts, kept in a `<output>.kukkiri-job` folder until it is done: if the restore is
interrupted, run the same command again and it carries on from the last finished part. The folder needs up to about
twice the output's size on the output's disk. On those smaller GPUs kiyo-ltx needs temporary files: about 22 GB per hour of
video (`KUKKIRI_SPLIT=1`: about half, in parts, slower). Temporary files go to the system's temporary folder, usually on C: on Windows; set the environment variable `KUKKIRI_TEMP` to a folder on another drive to put them there.

| Option | |
|---|---|
| `--model` | `kiyo-v4` (default), `kiyo-ltx-v1.2`, `kiyo-ltx-v1.1`, `kiyo-ltx-v1` or `kiyo-v3`; or the folder of a [custom model](docs/weights.md#custom-models): a detector and / or a kiyo-ltx LoRA of your own (**+ Custom…** in the app's model list) |
| `--sensitivity high` / `low` | `high` also finds faint or small mosaics (and may touch things that are not mosaics), `low` makes fewer false finds |
| `--max-1080p` | restore sources above 1080p (4K) at 1080p: faster, smaller files |
| `--ltx-strength 0.7` | kiyo-ltx: how strongly its restoration training applies (default 1.0; 0.7 to 1.2 recommended). Lower invents less detail but restores less firmly |
| `--keep-fps` | kiyo-ltx: keep sources above 30 fps at their full rate (about twice as slow; by default 59.94 becomes 29.97) |
| `--full-frame` | kiyo-ltx: redraw the whole picture, for mosaics that are not found otherwise (see Limitations) |
| `--vr sbs` | side-by-side 180° VR video ([details](docs/vr.md)) |
| `--patch` | also write a small patch file; `kukkiri apply`, or the small kukkiri-apply program on Windows, rebuilds the restored video from it and the original, no GPU needed (alpha, [details](docs/patches.md)) |
| `--codec hevc` | HEVC output: about a third smaller at the same quality (`h264`, the default, plays everywhere) |
| `--quality smaller` / `higher` | Output size and quality: `same` (the default) is about the source's bitrate, `smaller` about 0.7x (a little softer), `higher` about 1.5x |
| `--gpu 1` | restore on another NVIDIA GPU (numbered as `nvidia-smi` lists them) |
| `--gpus 0,1` / `all` | split each video across several NVIDIA GPUs |
| `--restart` | start an interrupted restore over instead of resuming it |
| `--previews` | also write up to three watermarked before/after clips |
| `--skip-check` | restore even if the input looks uncensored |
| `kukkiri check` | test the GPU, driver, disk, model files and ffmpeg |

## Add mosaics

```
kukkiri add-mosaic input.mp4
```

Adds a block mosaic (blocks of about a 36th of the frame height, on a grid fixed to the frame) over the areas
that are normally censored, written next to the input as `<name>.kukkiri-mosaic.mp4` (or to `-o`). `--block` sets the
block size in pixels; `--sensitivity high` misses fewer. Subtitles are kept. It needs only the kiyo-v4 weights. It is best effort: a frame
the detector misses for longer than a few frames stays uncensored, so check the result before relying on it.

## Limitations

- Pixelated faces are recognised and left as they are; kukkiri never restores them.
- Content another tool has already "decensored" into smooth shapes cannot be recovered; the input check declines it.
- The restored detail is generated, not recovered.
- `--full-frame` is slow and needs a 16 GB GPU for 1080p, so leave it off for ordinary censored video. It also redraws
  faces and areas without a mosaic: do not use it to try to identify real people. A 5-second clip takes about 40
  seconds on a high-end GPU.

How kukkiri works: [docs/how-it-works.md](docs/how-it-works.md).

## Help

- **Restored areas look odd or misshapen (kiyo-ltx):** lower the kiyo-ltx strength, for example to 0.7 (Advanced in the
  app, `--ltx-strength 0.7` on the command line). Lower values invent less detail but restore less firmly.
- **Some mosaic is left, often faint or in dark scenes:** set the detection sensitivity to High (Advanced, or
  `--sensitivity high`).
- **The models do not download (no access to huggingface.co):** set a mirror, e.g. `HF_ENDPOINT=https://hf-mirror.com`
  (Windows: `setx HF_ENDPOINT https://hf-mirror.com`, then restart kukkiri), or download the model's folder from
  [Hugging Face](https://huggingface.co/treehog/kukkiri/tree/main) by hand into one folder and use it as the Weights
  folder (`--weights`).
- **Windows, "ran out of system memory" with kiyo-ltx:** close other programs and let Windows manage the page file
  size.

Questions and results: [Discussions](https://github.com/treehog2/kukkiri/discussions). Bugs:
[Issues](https://github.com/treehog2/kukkiri/issues); please include the log (the app's **Save log**, or the run's log
file). Every run keeps one in `%LOCALAPPDATA%\kukkiri\logs` (Windows) or `~/.cache/kukkiri/logs` (the last 30). It lists
your GPU, RAM and versions. kukkiri replaces your user folder, video names and their folders in it, but please read
the log before posting it and remove anything you would rather keep private.

## License

Copyright (c) 2026 kukkiri authors. The code is licensed under the GNU General Public License v3.0 only
(`LICENSE`); the vendored BasicVSR++ code keeps its Apache-2.0 license (`licenses/APACHE-2.0.txt`). Third-party
components and their licenses are listed in `NOTICE.md`. The model weights are released under the same license.
`LICENSE-EXCEPTION.md` grants an additional permission to combine kukkiri with NVIDIA's CUDA, TensorRT and Video
Codec SDK libraries. The kiyo-ltx weights are not GPL: they are a derivative of Lightricks' LTX-2.x, under the LTX-2.x
Community License ([details](docs/kiyo-ltx.md#licence)). The kukkiri name and logo are not covered by the license;
see `CONTRIBUTING.md`.

## Acknowledgements

- [Lada](https://github.com/ladaapp/lada), for showing what open mosaic restoration can do
- [BasicVSR++](https://arxiv.org/abs/2104.13371) (Chan et al., CVPR 2022), via OpenMMLab's
  [MMagic](https://github.com/open-mmlab/mmagic): the restoration network
- Roboflow's [RF-DETR](https://github.com/roboflow/rf-detr): the detector
- Lightricks' [LTX-2](https://github.com/Lightricks/LTX-2): the video diffusion model behind kiyo-ltx
- Special thanks to testers: secretsecret
