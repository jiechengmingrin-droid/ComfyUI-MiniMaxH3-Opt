# ComfyUI-MiniMaxH3-Opt

[English](README.md) · [简体中文](README_ZH.md)

Run 33B MiniMax-H3 with less pressure on **8–16 GB GPUs and host RAM**. Choose individual nodes for sampling, caching or export. Start with the exporter if your graph already generates usable latents.

**15 s, 1280×704 on an RTX 4060 Laptop** · Export fell from **80.96 s to 71.08 s**. Temporary FP32 video writes fell from **3,733 MiB to zero**. The decoded output matched the baseline pixel for pixel in this test.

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

| Workload | Baseline → optimized | Time (s) | FP32 video writes (MiB) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|
| 15 s · 1280×704 · 362 → 340 frames | VHS → libx264 CRF 19 | 80.96 → 71.08 | 3,733 → 0 | 5,666 → 5,722 |
| 15 s · 1280×704 · 362 → 340 frames | VHS → H.264 NVENC CQ 19 | 80.96 → 69.39 | 3,733 → 0 | 5,666 → 5,722 |
| 4.5 s · 1600×896 · 107 frames | VHS → libx264 | 35.56 → 31.87 | 1,756 → 0 | — |
| 4.5 s · 1600×896 · 107 − 22 − 17 = 68 | VHS → libx264 | — → 31.26 | — | 5,796 → 5,021 |
| 15 s · 0.7 MP · 183k | Second pass, 4 steps | 1,501.1 → 1,178.0 | — | — |
| 15 s · 0.4 MP | Mixed workload | 1,002.9 → 821.0 | — | — |

**Lossless relative to the tested baseline.** GPU conversion matched the CPU RGB24 bytes. Decoded libx264 video matched VideoCombineV2 at both 340 and 68 frames (maximum absolute difference 0). CRF 19 itself is lossy. NVENC measured 37.12 dB PSNR against libx264. Peak VRAM increased by 56 MiB on the 15 s run. The trimmed 68-frame run saved 775 MiB. Dashes indicate missing or inapplicable data.

## NVIDIA starting points

RTX 30 / 40 / 50 series can attempt accelerated paths at CUDA compute capability ≥ 8.0. Per-device tiny-tensor checks gate the fused paths. Failed checks leave native operations in use. Only the RTX 4060 Laptop has measurements here. Driver, kernel, model and memory compatibility still matter.

| VRAM | Suggested starting settings, not benchmarks |
|---|---|
| 8 GB | INT8 model with offload, Sol FP16 streaming, VAE limiter. Enable automatic head chunking at 78,000 tokens, dense/sparse groups 8/4, QKV 4096. Start short. |
| 12–16 GB | Keep streaming. Try 4/2 groups, QKV 4096. Return to 8/4 if peaks are high. |
| 24 GB+ | Start with chunking off. Try 4/2 and QKV 4096 for long clips. Offload may still be needed. |

For a quality comparison, leave sparse attention off first. If enabled, start at `tau=1.35`, `extra_tokens=64`. Change one option at a time. If memory runs low, reduce frames or resolution and check free RAM and temp space. No configuration guarantees freedom from OOM.

## Credits and license

Thanks to [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen). [MIT](LICENSE) covers this plugin. Models and dependencies retain their own licenses.
