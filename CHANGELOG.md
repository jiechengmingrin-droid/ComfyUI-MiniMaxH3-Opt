# Changelog · 更新日志

## ComfyUI-MiniMaxH3-Opt v1.0.0

Nine modular nodes for MiniMax-H3 33B. Connect the final LATENT and Sol video VAE to `H3U_SolStreamVideoExport` to try streaming without changing your sampler. For joint audio/video latents, also connect the audio VAE.

- GPU RGB24 conversion, bounded buffering and single-pass FFmpeg export.
- Optional head chunking, sparse attention, INT8 dispatch, two-pass scheduling, VAE memory controls and reference caching.
- On an RTX 4060 Laptop 8 GB, a 15 s export took 71.08 s vs 80.96 s. Temporary FP32 video writes fell from 3,733 MiB to zero. Decoded pixels matched the tested libx264 baseline. INT8 VAE and NVENC can change the result.

## 中文说明

首个正式版本包含 9 个可独立接入的节点。将最终潜变量与 Sol 视频 VAE 接入 `H3U_SolStreamVideoExport` 即可试用，音视频联合潜变量另接音频 VAE。

- GPU 转换 RGB24、有界队列缓冲、FFmpeg 单遍封装。
- 支持长序列分头、稀疏注意力、INT8 调度、两阶段采样、VAE 解码限峰和参考素材缓存。
- RTX 4060 Laptop 8GB 开发实测中，15 秒视频导出由 80.96 秒降至 71.08 秒，临时 FP32 视频写盘由 3,733 MiB 降至零。成片解码像素与测试中的 libx264 基线一致。INT8 VAE 和 NVENC 可能改变结果。

**Validation / 验证范围**

Development benchmarks only. This portable build passed syntax and simulated interface checks. Full inference and other GPUs still need validation.

数据来自开发阶段。通用版已通过语法与模拟接口检查，完整推理和其他显卡仍待验证。

**Installation / 安装**

Extract the source ZIP into `ComfyUI/custom_nodes`, install `requirements.txt` in ComfyUI’s Python environment and restart. No models included.

将源码 ZIP 解压到 `ComfyUI/custom_nodes`，用 ComfyUI 的 Python 安装 `requirements.txt` 中的依赖后重启。模型需另备。
