# ComfyUI-MiniMaxH3-Opt

[English](README.md) · [简体中文](README_ZH.md)

[![Release](https://img.shields.io/badge/release-v1.0.0-176b53)](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/releases/tag/v1.0.0) [![MIT](https://img.shields.io/badge/license-MIT-3158a6)](LICENSE) [![ComfyUI](https://img.shields.io/badge/ComfyUI-%3E%3D0.48.0-383a49)](#installation)

[Download ZIP](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/archive/refs/tags/v1.0.0.zip) · [Changelog](CHANGELOG.md) · [Share a benchmark](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/issues/new?template=benchmark.md)

This project started on an RTX 4060 laptop with 8 GB of VRAM and 24 GB of RAM. The aim is to help creators run video generation on the GPU they already own.

**A performance toolkit for MiniMax-H3 33B in ComfyUI on NVIDIA RTX GPUs.** Choose nodes for first-pass sampling, second-pass refinement, conditioning caches, VAE decoding and export.

On smaller GPUs, start by reducing sampling and decode memory peaks. With more VRAM, try caching and streaming export first to reduce repeated work and disk traffic. Chunking may help at high resolutions or on long clips, but adds overhead. Speedups on higher-memory GPUs remain unverified.

**Where do the two sampling nodes go?**

- **First pass** · Connect `H3UnifiedPass1` to the first guider’s MODEL input to time initial sampling.
- **Second pass** · Connect `H3UnifiedPass2` to the second guider’s MODEL input for separate refinement timing and scheduling. Skip this node in a single-pass graph.

**RTX 4060 Laptop 8 GB development run** · For one 6 s clip, the **first pass took 146.881 s**, the **second pass took 297.456 s**, and the **whole job took 495.535 s**, including both passes and other processing.

In a separate 15 s clip test, the **four-step second pass alone** fell from 1,501.1 s to 1,178.0 s (21.52% less time). No first-pass or end-to-end timing was reported for that test.

## Installation

Use ComfyUI >= 0.48.0 with native MiniMax-H3 support, CUDA-enabled PyTorch, comfy-kitchen >= 0.2.44 and FFmpeg with libx264. Supply compatible H3 weights and VAEs separately. Optional fused paths need compatible Triton and CUDA kernels. NVENC requires both hardware and FFmpeg support.

From the ComfyUI root, using its Python environment, run the following and restart ComfyUI. Avoid duplicate installs that register the same node IDs.

```bash
git clone https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt.git custom_nodes/ComfyUI-MiniMaxH3-Opt
python -m pip install -r custom_nodes/ComfyUI-MiniMaxH3-Opt/requirements.txt
```

## First export

1. Connect the sampler’s final LATENT to `samples` and the Sol video VAE to `vae`. For joint AV latents connect `audio_vae`, or provide decoded `audio`. No separate video decode or combine node is required.
2. Start with 24 fps, libx264, CRF 19, yuv420p and all trims at zero. Match the source frame rate. Set `trim_frames` to skip a prefix or `frames_cap` to limit the end. Continuation mode requires `tail_drop=17` at 24 fps.
3. Queue a short clip. With `save_output` enabled look under `output/H3_Stream`. Keep `save_metadata` off when sharing. Enabling it can embed prompts and workflows in the MP4.

Sol-VAE sends decoded blocks through GPU FP32 → uint8 RGB24 conversion and a bounded queue to one FFmpeg process. This reduces pixel transfer size by 4× and overlaps decoding with encoding. Audio and container data can still use temporary storage. Other VAEs may fall back to full decoding.

## How streaming works

```mermaid
flowchart TB
  A["AV latent"] --> B["VAE decode"] --> C["Full FP32 video on disk"] --> D["Encode video"] --> E["Mux audio"] --> F["Write metadata"]
  A --> G["Sol-VAE block decode"] --> H["Skip trimmed frames"] --> I["GPU RGB24"] --> J["Bounded queue"] --> K["FFmpeg MP4"]
  L["Optional audio and metadata"] --> K
```

The upper path represents the measured disk-backed baseline. The streaming path can encode one block while decoding the next. RGB24 needs 3 bytes per pixel instead of 12 for FP32 RGB, a **75% reduction in raw pixel bytes**. This ratio does not predict the MP4 size or total memory savings.

## Node wiring

| Node ID | Connect | Purpose |
|---|---|---|
| `H3U_SolStreamVideoExport` | LATENT + VAE → VHS_FILENAMES + AUDIO | MP4 and built-in preview. No VHS install required. |
| `H3UnifiedVAE` | VAE + audio VAE → VAE + audio VAE | Place between loaders and decode/export to limit decoder scratch. |
| `H3U_FineSinkSparseAttention` | MODEL → MODEL | Before sampling. Select dense regions and sparse schedule. Can change results. |
| `H3U_LongSeqHeadChunkPatch` | MODEL → MODEL | Enable before sampling to process long attention by head groups. Off by default. |
| `H3U_Int8ShapeDispatchPatch` | MODEL → MODEL | Optional INT8 projection chunking. The shape-specific cuBLAS heuristic targets SM 8.9. |
| `H3UnifiedPass1` | MODEL → MODEL | Feed the first-pass guider for timing and scheduling. |
| `H3UnifiedPass2` | MODEL → MODEL | Feed the second-pass guider. Compatibility mode passes the model through. |
| `H3U_FastVideoVAEDecode` | LATENT + VAE → IMAGE | Use instead of streaming when downstream nodes need frames. |
| `H3U_CachedReferenceToVideo` | CLIP + text + optional media/VAEs → CONDITIONING + LATENT + lengths + status | Feed the guider and sampler. Use IMAGE for a still or a video batch (≥5 frames), AUDIO for sound. |

Leave `cache_dir` empty for `temp/h3-cond-cache` or select a trusted local directory. Decoder scratch uses `temp/h3-sol-temp`. Both use ComfyUI temp with system temp as fallback. Temp data may be cleared. Treat caches and recovery latents as private.

## RTX 4060 Laptop measurements

8 GiB VRAM, 24 GiB RAM, ComfyUI 0.48.0. Historical development measurements from December 2026. Export rows are warm runs on existing latents. Sampling rows measure separate workloads. These figures predate the portable release.

### First pass, second pass and whole job

Clip duration is playback length. A dash means the timing was unavailable. The 6 s test used a 0.5 MP portrait clip, 1.5× upscale and no LoRA.

| Clip and workload | First pass (s) | Second pass (s) | Other work (s) | Whole job (s) |
|---|---:|---:|---:|---:|
| 6 s · 0.5 MP · historical baseline | — | — | — | 526.186 |
| 6 s · 0.5 MP · optimized | **146.881** | **297.456** | 51.198 | **495.535** |
| 15 s · 0.7 MP · 183k rows · four-step refinement baseline | — | 1,501.1 | — | — |
| 15 s · 0.7 MP · 183k rows · four-step refinement optimized | — | **1,178.0** | — | — |

The 6 s whole job took **5.83%** less time. Other work is the total minus both passes. The 15 s second pass took **21.52%** less time. A separate 15 s, 0.4 MP mixed workload fell from 1,002.9 s to 821.0 s. Its timing cannot be attributed to either pass individually.

### Decode and export only

These tests start from existing latents and exclude both sampling passes. For the 15 s libx264 test, temporary FP32 video writes fell from 3,733 MiB to zero.

| Workload | Baseline → optimized | Time (s) | FP32 video writes (MiB) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|
| 15 s · 1280×704 · 362 → 340 frames | VHS → libx264 CRF 19 | 80.96 → 71.08 | 3,733 → 0 | 5,666 → 5,722 |
| 15 s · 1280×704 · 362 → 340 frames | VHS → H.264 NVENC CQ 19 | 80.96 → 69.39 | 3,733 → 0 | 5,666 → 5,722 |
| 4.5 s · 1600×896 · 107 frames | VHS → libx264 | 35.56 → 31.87 | 1,756 → 0 | — |
| 4.5 s · 1600×896 · 107 − 22 − 17 = 68 | VHS → libx264 | — → 31.26 | — | 5,796 → 5,021 |

**Lossless relative to the tested baseline.** GPU conversion matched the CPU RGB24 bytes. Decoded libx264 video matched VideoCombineV2 at both 340 and 68 frames (maximum absolute difference 0). CRF 19 itself is lossy. NVENC measured 37.12 dB PSNR against libx264. Peak VRAM increased by 56 MiB on the 15 s run. The trimmed 68-frame run saved 775 MiB. Dashes indicate missing or inapplicable data.

### Additional development benchmarks

| Test | Baseline → optimized | Scope |
|---|---:|---|
| LoRA · 208 patches · Dense | 3.36 → 2.37 s | Single layer |
| LoRA · SOL | 1.86× cold / 1.70× warm | Output and K/V matched byte for byte |
| Sol FP16 → INT8 ConvRot · cold load | 4.20 → 0.64 s | Load only |
| 4.5 s · 1600×896 · FP16 → INT8 | 34.97 → 14.91 s | Decode and export, 2.35× |
| 15 s · 1280×704 · FP16 → INT8 | 66.05 → 32.80 s | Decode and export, 2.01× |

The 6 s run peaked at 7,964 MiB VRAM. The INT8 comparisons used the same latents as FP16. Quality changed slightly (PSNR 36.64–36.90 dB, SSIM 0.9627–0.9661, MAE 2.47–2.58/255). Keep FP16 for comparisons. These isolated speedups cannot be multiplied together.

## NVIDIA starting points

RTX 30 / 40 / 50 series can attempt accelerated paths at CUDA compute capability ≥ 8.0. Per-device tiny-tensor checks gate the fused paths. Failed checks leave native operations in use. Only the RTX 4060 Laptop has measurements here. Driver, kernel, model and memory compatibility still matter.

| VRAM | Suggested starting settings, not benchmarks |
|---|---|
| 8 GB | INT8 model with offload, Sol FP16 streaming, VAE limiter. Enable automatic head chunking at 78,000 tokens, dense/sparse groups 8/4, QKV 4096. Start short. |
| 12–16 GB | Keep streaming. Try 4/2 groups, QKV 4096. Return to 8/4 if peaks are high. |
| 24 GB+ | Start with chunking off. Try 4/2 and QKV 4096 for long clips. Offload may still be needed. |

For a quality comparison, leave sparse attention off first. If enabled, start at `tau=1.35`, `extra_tokens=64`. Change one option at a time. If memory runs low, reduce frames or resolution and check free RAM and temp space. No configuration guarantees freedom from OOM.

### Hardware coverage

| Example GPU | VRAM | Evidence |
|---|---:|---|
| RTX 3060 | 12 GB | Community testing welcome |
| RTX 4060 Laptop | 8 GB | Development benchmarks above |
| RTX 4070 | 12 GB | Community testing welcome |
| RTX 4090 | 24 GB | Community testing welcome |
| RTX 5060 Ti | 16 GB | Community testing welcome |
| RTX 5090 | 32 GB | Community testing welcome |

These are example configurations. The portable package has passed syntax and simulated interface checks. Full inference on this release remains to be verified.

## FAQ

**Missing nodes?** Check the first import error in the ComfyUI console. Install dependencies with the same interpreter that runs ComfyUI. Remove duplicate node registrations before restarting.

**Out of memory?** Reduce frame count or resolution first. Try the VAE limiter during decode and head chunking during sampling. Check host RAM and free temp space as well.

**Encoder unavailable?** Check that imageio-ffmpeg is installed. Try libx264 first. A custom FFmpeg executable can be selected with `VHS_FORCE_FFMPEG_PATH`.

**No speedup?** Compare warm exports from identical latents, with matching trim and encoder settings. Streaming affects export time. A native fallback or CPU encoding bottleneck can limit gains.

**Can I share outputs?** Keep metadata off and inspect files before posting. Never attach private workflows, prompts, caches or model weights to issues.

## Roadmap

- Collect comparable RTX 30, 40 and 50 series results with the [benchmark template](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/issues/new?template=benchmark.md).
- Validate clean installs and full inference across ComfyUI versions.
- Add repeatable tests for frame trimming, audio sync and pixel parity.

## Credits and license

Thanks to [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen). [MIT](LICENSE) covers this plugin. Models and dependencies retain their own licenses.
