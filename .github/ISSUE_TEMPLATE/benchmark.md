---
name: "GPU benchmark / 显卡实测"
about: "Compare two runs on the same machine / 同机对照测试"
title: "[Benchmark] "
---

Please post numbers only. Omit prompts, paths, logs, workflows, images and weights.
请只填写脱敏数据，不要上传提示词、路径、日志、工作流、图片或模型。

- GPU / 显卡型号、显存、系统内存
- OS, driver, PyTorch, CUDA, ComfyUI, comfy-kitchen, plugin version / 系统及各组件版本
- Model precision, VAE, LoRA on/off / 模型精度、VAE、是否启用 LoRA
- Resolution, frames, fps, steps, encoder, trim / 分辨率、帧数、帧率、步数、编码器和裁剪
- Single change under test / 唯一改动项
- Scope, cold or warm, repeat count / 测量阶段、冷启动或热态、重复次数

| Metric / 指标 | Baseline / 基线 | Optimized / 优化后 |
|---|---|---|
| Time / 耗时 (s) | | |
| Peak VRAM / 显存峰值 (MiB) | | |
| Peak RAM / 内存峰值 (MiB) | | |
| Temporary video writes / 视频临时写盘 (MiB) | | |

- Same seed or latents? / 是否同种子或同潜变量？
- Quality, audio sync, fallback or errors / 画质、音画同步、是否回退及错误摘要
