# ComfyUI-MiniMaxH3-Opt

[English](README.md) · [简体中文](README_ZH.md)

面向 **8–16 GB 显存**运行 33B MiniMax-H3 时的显存与内存压力，提供可独立使用的采样、缓存和导出节点。如果已有能出潜变量的工作流，先试直出节点即可。

**RTX 4060 Laptop，15 秒，1280×704** · 导出耗时从 **80.96 秒降至 71.08 秒**，临时 FP32 视频写盘从 **3,733 MiB 降至零**。该组实测中，成片解码后与基线逐像素一致。

## 安装

需要 ComfyUI >= 0.48.0 且含原生 MiniMax-H3 支持、CUDA 版 PyTorch、comfy-kitchen >= 0.2.44，以及支持 libx264 的 FFmpeg。请自行准备兼容的 H3 权重和 VAE。可选融合路径需要匹配的 Triton 和 CUDA 内核。NVENC 需要显卡和 FFmpeg 同时支持。

在 ComfyUI 根目录打开终端，使用 ComfyUI 自己的 Python 环境执行以下命令并重启 ComfyUI。避免同时加载注册相同节点 ID 的插件副本。

```bash
git clone https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt.git custom_nodes/ComfyUI-MiniMaxH3-Opt
python -m pip install -r custom_nodes/ComfyUI-MiniMaxH3-Opt/requirements.txt
```

## 第一次导出

1. 将采样器最终 LATENT 接到 `samples`，Sol 视频 VAE 接到 `vae`。音视频联合潜变量另接 `audio_vae`，也可以直接传入已解码的 `audio`。无需另接视频解码或合成节点。
2. 建议从 24 fps、libx264、CRF 19、yuv420p 和零裁剪开始，帧率需与源匹配。用 `trim_frames` 跳过开头，用 `frames_cap` 限制结束位置。续接裁尾模式仅支持 24 fps 下的 `tail_drop=17`。
3. 先排队生成短片。开启 `save_output` 后在 `output/H3_Stream` 查看。分享视频时保持 `save_metadata` 关闭，开启后可能把提示词和工作流嵌入 MP4。

Sol-VAE 逐块解码，在 GPU 将 FP32 转成 uint8 RGB24，通过有界队列送入单个 FFmpeg 进程。像素传输量降至四分之一，解码与编码可以并行。音频和封装仍可能使用临时文件。其他 VAE 可能回退到完整解码。

## 节点连线

| Node ID | 连接 | 用途 |
|---|---|---|
| `H3U_SolStreamVideoExport` | LATENT + VAE → VHS_FILENAMES + AUDIO | MP4 直出与内置预览，无需安装 VHS。 |
| `H3UnifiedVAE` | 视频 VAE + 音频 VAE → 两路 VAE | 放在加载器与解码或导出之间，限制解码临时显存。 |
| `H3U_FineSinkSparseAttention` | MODEL → MODEL | 在采样前控制稠密区域和稀疏区间，可能改变画面。 |
| `H3U_LongSeqHeadChunkPatch` | MODEL → MODEL | 采样前按头分组处理长序列，默认关闭，需手动启用。 |
| `H3U_Int8ShapeDispatchPatch` | MODEL → MODEL | 可选 INT8 投影分块，特定形状的 cuBLAS 调度仅针对 SM 8.9。 |
| `H3UnifiedPass1` | MODEL → MODEL | 接一采引导器，启用计时与调度。 |
| `H3UnifiedPass2` | MODEL → MODEL | 接二采引导器，兼容模式直接透传。 |
| `H3U_FastVideoVAEDecode` | LATENT + VAE → IMAGE | 下游需要图像帧时，选择这条解码路径。 |
| `H3U_CachedReferenceToVideo` | CLIP + 文本 + 可选素材及 VAE → 条件、潜变量、长度与状态 | 输出接引导器和采样器。单图和视频帧批次（至少 5 帧）均用 IMAGE，声音用 AUDIO。 |

留空 `cache_dir` 使用 `temp/h3-cond-cache`，也可指定可信的本地目录。解码暂存使用 `temp/h3-sol-temp`。两者优先使用 ComfyUI 临时目录，无法获取时回退系统临时目录。临时内容可能被清理。请妥善保管缓存和恢复用潜变量。

## RTX 4060 Laptop 实测

8 GiB 显存、24 GiB 内存、ComfyUI 0.48.0。数据来自 2026 年 12 月开发阶段记录。导出使用已有潜变量热态测试，采样数据来自独立负载。通用化发布副本尚未重跑这些基准。

| 负载 | 基线 → 优化 | 耗时（秒） | FP32 视频写盘（MiB） | 显存峰值（MiB） |
|---|---|---:|---:|---:|
| 15 秒 · 1280×704 · 362 → 340 帧 | VHS → libx264 CRF 19 | 80.96 → 71.08 | 3,733 → 0 | 5,666 → 5,722 |
| 15 秒 · 1280×704 · 362 → 340 帧 | VHS → H.264 NVENC CQ 19 | 80.96 → 69.39 | 3,733 → 0 | 5,666 → 5,722 |
| 4.5 秒 · 1600×896 · 107 帧 | VHS → libx264 | 35.56 → 31.87 | 1,756 → 0 | — |
| 4.5 s · 1600×896 · 107 − 22 − 17 = 68 | VHS → libx264 | — → 31.26 | — | 5,796 → 5,021 |
| 15 秒 · 0.7 MP · 183k | 四步二采 | 1,501.1 → 1,178.0 | — | — |
| 15 秒 · 0.4 MP | 混合负载 | 1,002.9 → 821.0 | — | — |

**零损指相对测试基线的像素一致性。** GPU 转换与 CPU RGB24 字节一致。340 帧和 68 帧两组成片用 libx264 编码后，解码像素均与 VideoCombineV2 一致（最大绝对差 0）。CRF 19 本身仍是有损编码。NVENC 相对 libx264 的 PSNR 为 37.12 dB。15 秒组显存峰值增加 56 MiB，裁剪至 68 帧的组减少 775 MiB。破折号表示未记录或不适用。

## NVIDIA 参数起点

RTX 30 / 40 / 50 系列在 CUDA 计算能力 ≥ 8.0 时可尝试加速。融合路径需通过每张卡的一次性小张量自检，失败后使用原生运算。这里仅有 RTX 4060 Laptop 的实测。仍需匹配驱动、内核、模型和内存容量。

| 显存 | 建议起点，未经逐卡实测 |
|---|---|
| 8 GB | INT8 模型配合卸载，Sol FP16 直出并接限峰。启用自动分头，阈值 78,000，稠密/稀疏组数 8/4，QKV 4096。先试短片。 |
| 12–16 GB | 保留直出，尝试 4/2 组、QKV 4096，峰值过高时恢复 8/4。 |
| 24 GB 以上 | 先关闭分头，长片再试 4/2 组、QKV 4096。仍可能需要卸载。 |

画质对照建议先关闭稀疏注意力。启用后从 `tau=1.35`、`extra_tokens=64` 开始，每次只改一项。内存吃紧时减少帧数或分辨率，并检查可用内存与临时空间。任何配置都不能保证完全避免内存不足。

## 致谢与许可

感谢 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 与 [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)。插件采用 [MIT 许可](LICENSE)，模型与依赖各自遵循原许可。
