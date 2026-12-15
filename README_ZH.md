# ComfyUI-MiniMaxH3-Opt

[English](README.md) · [简体中文](README_ZH.md)

[![Release](https://img.shields.io/badge/release-v1.0.0-176b53)](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/releases/tag/v1.0.0) [![MIT](https://img.shields.io/badge/license-MIT-3158a6)](LICENSE) [![ComfyUI](https://img.shields.io/badge/ComfyUI-%3E%3D0.48.0-383a49)](#安装)

[下载 ZIP](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/archive/refs/tags/v1.0.0.zip) · [更新日志](CHANGELOG.md) · [提交实测](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/issues/new?template=benchmark.md)

这个项目始于一台只有 8GB 显存和 24GB 内存的 RTX 4060 笔记本。希望更多创作者用手边的显卡就能尝试 AI 视频生成。

**MiniMax-H3 33B 全流程性能优化套件**，面向使用 NVIDIA RTX 显卡的 ComfyUI 用户。可按需接入一采、二采、条件缓存、VAE 解码和视频导出节点。

显存紧张时，优先降低采样和解码峰值。显存充足时，可先试缓存和流式导出，减少重复计算与临时写盘。长视频或高分辨率任务仍可能受益于分块，但分块也有开销。高显存显卡的实际提速仍待验证。

**两阶段采样怎么接？**

- **一采** · 将 `H3UnifiedPass1` 接到第一阶段引导器的 MODEL 输入，记录初次采样时间。
- **二采** · 将 `H3UnifiedPass2` 接到第二阶段引导器的 MODEL 输入，对后续细化采样单独计时和调度。只有一采的工作流可跳过此节点。

**RTX 4060 Laptop 8GB 开发实测** · 同一条 6 秒视频，一采 **146.881 秒**，二采 **297.456 秒**，整单 **495.535 秒**。整单已包含两次采样和其他处理。

另一个 15 秒视频测试中，**仅四步二采**从 1,501.1 秒降至 1,178.0 秒（耗时减少 21.52%）。该记录未提供一采或整单耗时。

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

## 流式直出原理

```mermaid
flowchart TB
  A["音视频潜变量"] --> B["VAE 解码"] --> C["整段 FP32 视频落盘"] --> D["视频编码"] --> E["混合音频"] --> F["写入元数据"]
  A --> G["Sol-VAE 分块解码"] --> H["跳过待裁帧"] --> I["GPU RGB24"] --> J["有界队列"] --> K["FFmpeg MP4"]
  L["可选音频和元数据"] --> K
```

第一条路径是实测中的整段 FP32 落盘方案。第二条路径将解码、裁帧和编码串起来，编码上一块时可同时解码下一块。每个像素由 FP32 RGB 的 12 字节降至 RGB24 的 3 字节，**原始像素数据量减少 75%**。成片大小和总内存占用不会按这个比例下降。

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

### 一采、二采与整单耗时

视频时长指成片长度。下表按计时范围分列，破折号表示未记录。6 秒组为 0.5 MP 竖屏、1.5× 放大、无 LoRA。

| 视频时长与规格 | 一采（秒） | 二采（秒） | 其他处理（秒） | 整单（秒） |
|---|---:|---:|---:|---:|
| 6 秒 · 0.5 MP · 历史基线 | — | — | — | 526.186 |
| 6 秒 · 0.5 MP · 优化后 | **146.881** | **297.456** | 51.198 | **495.535** |
| 15 秒 · 0.7 MP · 183k 行 · 四步二采基线 | — | 1,501.1 | — | — |
| 15 秒 · 0.7 MP · 183k 行 · 四步二采优化后 | — | **1,178.0** | — | — |

6 秒整单耗时减少 **5.83%**，其他处理耗时按整单减去一采和二采计算。15 秒四步二采耗时减少 **21.52%**。另有一组 15 秒 0.4 MP 混合负载从 1,002.9 秒降至 821.0 秒，记录未拆分阶段，无法归入单独一采或二采。

### 仅解码与导出

以下测试从已有潜变量开始，不含一采和二采。15 秒组使用 libx264 时，临时 FP32 视频写盘由 3,733 MiB 降至零。

| 负载 | 基线 → 优化 | 耗时（秒） | FP32 视频写盘（MiB） | 显存峰值（MiB） |
|---|---|---:|---:|---:|
| 15 秒 · 1280×704 · 362 → 340 帧 | VHS → libx264 CRF 19 | 80.96 → 71.08 | 3,733 → 0 | 5,666 → 5,722 |
| 15 秒 · 1280×704 · 362 → 340 帧 | VHS → H.264 NVENC CQ 19 | 80.96 → 69.39 | 3,733 → 0 | 5,666 → 5,722 |
| 4.5 秒 · 1600×896 · 107 帧 | VHS → libx264 | 35.56 → 31.87 | 1,756 → 0 | — |
| 4.5 s · 1600×896 · 107 − 22 − 17 = 68 | VHS → libx264 | — → 31.26 | — | 5,796 → 5,021 |

**零损指相对测试基线的像素一致性。** GPU 转换与 CPU RGB24 字节一致。340 帧和 68 帧两组成片用 libx264 编码后，解码像素均与 VideoCombineV2 一致（最大绝对差 0）。CRF 19 本身仍是有损编码。NVENC 相对 libx264 的 PSNR 为 37.12 dB。15 秒组显存峰值增加 56 MiB，裁剪至 68 帧的组减少 775 MiB。破折号表示未记录或不适用。

### 更多开发阶段实测

| 测试项 | 基线 → 优化后 | 范围 |
|---|---:|---|
| LoRA · 208 个补丁 · Dense | 3.36 → 2.37 s | 单层 |
| LoRA · SOL | 1.86× 冷态 / 1.70× 热态 | 输出与 K/V 逐字节一致 |
| Sol FP16 → INT8 ConvRot · 冷加载 | 4.20 → 0.64 s | 仅加载 |
| 4.5 s · 1600×896 · FP16 → INT8 | 34.97 → 14.91 s | 解码直出, 2.35× |
| 15 s · 1280×704 · FP16 → INT8 | 66.05 → 32.80 s | 解码直出, 2.01× |

6 秒任务峰值显存为 7,964 MiB。INT8 与 FP16 使用相同潜变量，画质存在轻微差异（PSNR 36.64–36.90 dB、SSIM 0.9627–0.9661、MAE 2.47–2.58/255）。画质对照建议保留 FP16。不同阶段的加速倍数不能直接相乘。

## NVIDIA 参数起点

RTX 30 / 40 / 50 系列在 CUDA 计算能力 ≥ 8.0 时可尝试加速。融合路径需通过每张卡的一次性小张量自检，失败后使用原生运算。这里仅有 RTX 4060 Laptop 的实测。仍需匹配驱动、内核、模型和内存容量。

| 显存 | 建议起点，未经逐卡实测 |
|---|---|
| 8 GB | INT8 模型配合卸载，Sol FP16 直出并接限峰。启用自动分头，阈值 78,000，稠密/稀疏组数 8/4，QKV 4096。先试短片。 |
| 12–16 GB | 保留直出，尝试 4/2 组、QKV 4096，峰值过高时恢复 8/4。 |
| 24 GB 以上 | 先关闭分头，长片再试 4/2 组、QKV 4096。仍可能需要卸载。 |

画质对照建议先关闭稀疏注意力。启用后从 `tau=1.35`、`extra_tokens=64` 开始，每次只改一项。内存吃紧时减少帧数或分辨率，并检查可用内存与临时空间。任何配置都不能保证完全避免内存不足。

### 硬件验证情况

| 显卡示例 | 显存 | 验证情况 |
|---|---:|---|
| RTX 3060 | 12 GB | 待社区验证 |
| RTX 4060 Laptop | 8 GB | 开发阶段实测见上表 |
| RTX 4070 | 12 GB | 待社区验证 |
| RTX 4090 | 24 GB | 待社区验证 |
| RTX 5060 Ti | 16 GB | 待社区验证 |
| RTX 5090 | 32 GB | 待社区验证 |

表中为示例配置。通用发布版已通过语法和模拟接口检查，完整推理仍待验证。

## 常见问题

**节点报红或找不到？** 查看 ComfyUI 控制台第一条导入错误，确认依赖安装在运行 ComfyUI 的 Python 中，排除重复注册后重启。

**显存不足？** 先减少帧数或降低分辨率。解码时尝试 VAE 限峰，采样时启用长序列分头，同时检查系统内存和临时目录剩余空间。

**找不到编码器？** 确认安装了 imageio-ffmpeg，先试 libx264。可用 `VHS_FORCE_FFMPEG_PATH` 指定自备的 FFmpeg 可执行文件。

**速度没有提升？** 使用相同潜变量、裁剪参数和编码设置对比热态导出。直出优化主要影响导出阶段，原生回退或 CPU 编码瓶颈都可能限制收益。

**可以分享成片吗？** 保持元数据关闭并在分享前检查文件。请勿在反馈中附带私人工作流、提示词、缓存或模型权重。

## 后续计划

- 通过[测试反馈模板](https://github.com/jiechengmingrin-droid/ComfyUI-MiniMaxH3-Opt/issues/new?template=benchmark.md)收集 RTX 30、40、50 系列同条件数据。
- 在不同 ComfyUI 版本验证全新安装和完整推理。
- 补充可重复执行的裁帧、音画同步和像素一致性测试。

## 致谢与许可

感谢 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 与 [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)。插件采用 [MIT 许可](LICENSE)，模型与依赖各自遵循原许可。
