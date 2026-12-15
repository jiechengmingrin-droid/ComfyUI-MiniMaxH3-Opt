"""Phase Next - Stage B:
Universal Sol-H3-VAE GPU uint8 streaming-to-FFmpeg exporter.

Eliminates full-clip FP32 CPU/disk spooling and multi-pass MP4 remuxing:
  - Hooks MiniMaxH3VideoVAE.decode(z, output_buffer=sink) directly
  - Skips leading trim_frames without GPU->CPU copy and early-stops at frames_cap / tail_drop
  - Converts each decoded FP32 block to RGB24 uint8 on GPU (4x PCIe & RAM shrinkage)
  - Streams uint8 blocks via a bounded background queue to a single-pass FFmpeg process
    (video + pre-trimmed audio + optional ComfyUI metadata in one pass)
  - Default encoder: libx264 CRF 19 with exact VHS BT.709 color tags (zero quality loss vs VideoCombineV2)
  - Optional hardware encoders: h264_nvenc / hevc_nvenc (NVENC)
  - Outputs standard VHS_FILENAMES + VHS preview UI.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch

LOGGER = logging.getLogger("H3SolStreamExport")

_MIB = 1 << 20
_CONTINUATION_DROP = 17

ENCODER_LIBX264 = "libx264 (CRF 19 零画质损失)"
ENCODER_H264_NVENC = "h264_nvenc (硬件极速)"
ENCODER_HEVC_NVENC = "hevc_nvenc (H.265)"
ENCODERS = [ENCODER_LIBX264, ENCODER_H264_NVENC, ENCODER_HEVC_NVENC]


class _EarlyStopDecode(Exception):
    """Sentinel raised inside output_buffer once all kept frames have been consumed."""


def _find_ffmpeg() -> str:
    forced = os.environ.get("VHS_FORCE_FFMPEG_PATH")
    if forced and os.path.isfile(forced):
        return forced
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise ProcessLookupError("未找到可用的 ffmpeg 可执行文件。")


def _write_ffmetadata(metadata: dict[str, Any], path: str) -> None:
    def escape(key: str, value: Any) -> str:
        text = json.dumps(value, ensure_ascii=False)
        text = text.replace("\\", "\\\\").replace(";", "\\;").replace("#", "\\#")
        text = text.replace("=", "\\=").replace("\n", "\\\n")
        return f"{key}={text}"

    with open(path, "w", encoding="utf-8") as stream:
        stream.write(";FFMETADATA1\n")
        for key in ("prompt", "workflow"):
            if key in metadata:
                stream.write(escape(key, metadata[key]) + "\n")
        for key, value in metadata.items():
            if key not in {"prompt", "workflow"}:
                stream.write(escape(key, value) + "\n")


def _extract_av_latents(samples: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract (video_latent, optional_audio_latent) from a ComfyUI LATENT dict or tensor."""
    raw = samples["samples"] if isinstance(samples, dict) else samples
    if isinstance(raw, torch.Tensor) and getattr(raw, "is_nested", False):
        parts = list(raw.unbind())
    elif getattr(raw, "tensors", None) is not None:
        parts = list(raw.tensors)
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        parts = [raw]

    if len(parts) >= 2 and isinstance(parts[0], torch.Tensor) and isinstance(parts[-1], torch.Tensor):
        if parts[0].ndim == 5:
            return parts[0], parts[-1]
        if parts[-1].ndim == 5:
            return parts[-1], parts[0]

    video_lat = None
    audio_lat = None
    for part in parts:
        if not isinstance(part, torch.Tensor):
            continue
        if part.ndim == 5 and video_lat is None:
            video_lat = part
        elif video_lat is not None and audio_lat is None:
            audio_lat = part
        elif part.ndim == 4 and video_lat is None:
            video_lat = part
    if video_lat is None:
        raise ValueError("H3 流式直出：samples 中未找到有效的视频 latent。")
    return video_lat, audio_lat


def compute_trim_plan(
    total_frames: int,
    trim_frames: int = 0,
    frames_cap: int = 0,
    tail_drop: int = 0,
    fps: float = 24.0,
    match_tail: bool = True,
) -> tuple[int, int, bool]:
    """Compute (keep_start, keep_end, effective_match_tail) for export."""
    total = int(total_frames)
    trim = max(0, int(trim_frames or 0))
    cap = max(0, int(frames_cap or 0))
    drop = max(0, int(tail_drop or 0))
    eff_match = bool(match_tail)

    if drop > 0:
        end = total - drop
        if drop != _CONTINUATION_DROP or abs(float(fps) - 24.0) > 1e-6 or end <= trim:
            raise ValueError(
                f"续接 Drop 需要 24 fps 且 tail_drop={_CONTINUATION_DROP}，且裁切后至少保留一帧"
                f"（收到 total={total}, trim={trim}, tail_drop={drop}, fps={fps}）。"
            )
        if 0 < cap < end:
            raise ValueError("参考长度早于 续接 接点，无法保证下一段从导出末帧接续。")
        keep_end = end
        eff_match = True
    else:
        keep_end = cap if (0 < cap < total) else total

    if trim >= keep_end:
        raise ValueError(
            f"H3 流式直出：要求裁掉开头 {trim} 帧，但有效帧数仅 {keep_end} 帧（总帧数 {total}）。"
        )
    return trim, keep_end, eff_match


def trim_audio_exact(
    audio: dict[str, Any] | None,
    trim_frames: int,
    kept_frames: int,
    fps: float = 24.0,
    match_tail: bool = True,
) -> dict[str, Any] | None:
    """Trim and tail-match audio waveform to the selected frame range."""
    if audio is None or not isinstance(audio, dict) or audio.get("waveform") is None:
        return None
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    if trim_frames > 0:
        seconds = trim_frames / float(fps)
        cut = int(round(seconds * sr))
        length = int(waveform.shape[-1])
        if cut >= length:
            raise ValueError(
                f"H3 流式直出：音频裁剪 {seconds:.3f}s 超过总时长 {length / sr:.3f}s。"
            )
        waveform = waveform[..., cut:]
    if match_tail:
        want = int(round(kept_frames / float(fps) * sr))
        have = int(waveform.shape[-1])
        if have > want:
            waveform = waveform[..., :want]
        elif have < want:
            pad = torch.zeros(
                (*waveform.shape[:-1], want - have),
                dtype=waveform.dtype,
                device=waveform.device,
            )
            waveform = torch.cat([waveform, pad], dim=-1)
    return {"waveform": waveform.contiguous(), "sample_rate": sr}


def fp32_block_to_gpu_rgb24(block_bcthw: torch.Tensor) -> torch.Tensor:
    """Convert [1, 3, T, H, W] FP32 pixels in [0, 1] -> [T, H, W, 3] uint8 on GPU.

    Matches VHS `np.clip(tensor.cpu().numpy() * 255 + 0.5, 0, 255).astype(np.uint8)`.
    Uses separate mul + add (non-FMA) so float32 rounding matches x86 NumPy bit-for-bit.
    """
    hwc = block_bcthw[0].permute(1, 2, 3, 0)
    scaled = torch.mul(hwc, 255.0)
    rounded = torch.add(scaled, 0.5)
    return rounded.clamp_(0.0, 255.0).to(torch.uint8).contiguous()


def _build_ffmpeg_command(
    ffmpeg_exe: str,
    width: int,
    height: int,
    fps: float,
    output_path: str,
    encoder: str = ENCODER_LIBX264,
    crf: int = 19,
    pix_fmt: str = "yuv420p",
    audio_f32_path: str | None = None,
    audio_sr: int = 0,
    audio_ch: int = 0,
    kept_frames: int = 0,
    trim_to_audio: bool = False,
    metadata_path: str | None = None,
) -> list[str]:
    cmd = [
        ffmpeg_exe, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-color_range", "pc", "-colorspace", "rgb",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]
    next_idx = 1
    audio_idx = None
    meta_idx = None
    if audio_f32_path is not None:
        cmd += [
            "-ar", str(audio_sr),
            "-ac", str(audio_ch),
            "-f", "f32le",
            "-i", audio_f32_path,
        ]
        audio_idx = next_idx
        next_idx += 1
    if metadata_path is not None:
        cmd += ["-i", metadata_path]
        meta_idx = next_idx
        next_idx += 1

    cmd += ["-map", "0:v:0"]
    if audio_idx is not None:
        cmd += ["-map", f"{audio_idx}:a:0"]
    if meta_idx is not None:
        cmd += ["-map_metadata", str(meta_idx)]

    # Encoder selection (default: exact VHS libx264 CRF 19 zero-loss match)
    if encoder == ENCODER_H264_NVENC:
        cmd += [
            "-c:v", "h264_nvenc",
            "-preset", "p5",
            "-rc", "vbr",
            "-cq", str(int(crf)),
            "-b:v", "0",
            "-pix_fmt", pix_fmt,
        ]
    elif encoder == ENCODER_HEVC_NVENC:
        cmd += [
            "-c:v", "hevc_nvenc",
            "-preset", "p5",
            "-rc", "vbr",
            "-cq", str(int(crf)),
            "-b:v", "0",
            "-pix_fmt", pix_fmt,
            "-tag:v", "hvc1",
        ]
    else:
        cmd += [
            "-c:v", "libx264",
            "-pix_fmt", pix_fmt,
            "-crf", str(int(crf)),
        ]

    cmd += [
        "-vf", "scale=out_color_matrix=bt709",
        "-color_range", "tv",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
    ]

    if audio_idx is not None:
        cmd += ["-c:a", "aac"]
        if not trim_to_audio and kept_frames > 0:
            min_audio_dur = kept_frames / float(fps) + 1.0
            cmd += ["-af", f"apad=whole_dur={min_audio_dur}"]
        cmd += ["-shortest"]

    if Path(output_path).suffix.lower() in {".mp4", ".m4v", ".mov"}:
        cmd += ["-movflags", "use_metadata_tags"]

    cmd.append(output_path)
    return cmd


class _AsyncFFmpegPipe:
    """Bounded async writer feeding RGB24 uint8 blocks into a single FFmpeg process."""

    def __init__(self, cmd: list[str], queue_depth: int = 2):
        self.cmd = cmd
        self._queue: queue.Queue[torch.Tensor | None] = queue.Queue(maxsize=max(1, queue_depth))
        self._err: BaseException | None = None
        self._stderr_chunks: list[bytes] = []
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
            **flags,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._stderr_thread.start()
        self._writer_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            while True:
                data = self.proc.stderr.read(4096)
                if not data:
                    break
                self._stderr_chunks.append(data)
        except Exception:
            pass

    def _writer_loop(self) -> None:
        assert self.proc.stdin is not None
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                mv = memoryview(item.numpy()).cast("B")
                self.proc.stdin.write(mv)
                del mv, item
            self.proc.stdin.flush()
            self.proc.stdin.close()
        except BaseException as exc:
            self._err = exc
            try:
                self.proc.stdin.close()
            except Exception:
                pass

    def push(self, cpu_u8_block: torch.Tensor) -> None:
        if self._err is not None:
            raise RuntimeError(f"FFmpeg 管道写入失败: {self._err}") from self._err
        self._queue.put(cpu_u8_block)
        if self._err is not None:
            raise RuntimeError(f"FFmpeg 管道写入失败: {self._err}") from self._err

    def finish(self) -> None:
        self._queue.put(None)
        self._writer_thread.join()
        ret = self.proc.wait()
        self._stderr_thread.join(timeout=5.0)
        stderr_text = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
        if self._err is not None:
            raise RuntimeError(f"FFmpeg 管道写入异常: {self._err}\n{stderr_text}") from self._err
        if ret != 0:
            raise RuntimeError(f"FFmpeg 编码失败 (exit={ret}):\n{stderr_text}")

    def abort(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except Exception:
            pass
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        self._writer_thread.join(timeout=2.0)
        self._stderr_thread.join(timeout=2.0)


class _GPUUint8StreamSink:
    """Drop-in `output_buffer` for MiniMaxH3VideoVAE.decode_noncausal / decode_temporal.

    Receives GPU FP32 [1, 3, F_blk, H, W] blocks, skips out-of-range trimmed frames,
    converts kept frames to RGB24 uint8 on GPU, copies 4x-smaller bytes to CPU, and
    pushes asynchronously to FFmpeg.
    """

    def __init__(
        self,
        shape: tuple[int, int, int, int, int],
        keep_start: int,
        keep_end: int,
        pipe: _AsyncFFmpegPipe,
        allow_early_stop: bool = True,
    ):
        self.shape = tuple(shape)
        self.keep_start = int(keep_start)
        self.keep_end = int(keep_end)
        self.pipe = pipe
        self.allow_early_stop = allow_early_stop
        self.next_frame = 0
        self.pending_range: tuple[int, int] | None = None
        self.frames_written = 0
        self.frames_skipped_head = 0
        self.frames_skipped_tail = 0
        self.blocks_seen = 0
        self.early_stopped = False

    def __getitem__(self, region: Any) -> "_GPUUint8StreamSink":
        if self.pending_range is not None:
            raise RuntimeError("H3 Sol 流式写入状态错乱（上一块未完成）")
        # Still-image path: output_buffer[i:i+1].copy_(...)
        if isinstance(region, slice):
            if region != slice(0, 1) or self.shape[2] != 1:
                raise RuntimeError(f"H3 Sol 流式切片不支持: {region!r}")
            f0, f1 = 0, 1
        elif (
            isinstance(region, tuple)
            and len(region) == 3
            and region[:2] == (slice(0, 1), slice(None))
            and isinstance(region[2], slice)
            and region[2].step is None
        ):
            f0 = 0 if region[2].start is None else int(region[2].start)
            f1 = self.shape[2] if region[2].stop is None else int(region[2].stop)
        else:
            raise RuntimeError(f"H3 Sol 流式输出区域不匹配: {region!r}")

        if f0 != self.next_frame or not (f0 < f1 <= self.shape[2]):
            raise RuntimeError(f"H3 Sol 流式输出帧区间不连续: 期望从 {self.next_frame} 起，收到 [{f0}, {f1})")

        if self.allow_early_stop and f0 >= self.keep_end:
            self.frames_skipped_tail += self.shape[2] - f0
            self.early_stopped = True
            raise _EarlyStopDecode()

        self.pending_range = (f0, f1)
        return self

    def copy_(self, block: torch.Tensor) -> "_GPUUint8StreamSink":
        if self.pending_range is None:
            raise RuntimeError("H3 Sol 流式 copy_ 调用缺少前置区间")
        f0, f1 = self.pending_range
        self.pending_range = None
        self.next_frame = f1
        self.blocks_seen += 1

        expected_f = f1 - f0
        b, c, _, h, w = self.shape
        if block.shape != (b, c, expected_f, h, w):
            raise RuntimeError(f"H3 Sol 流式帧形状不匹配: 期望 {(b, c, expected_f, h, w)}，收到 {tuple(block.shape)}")

        ov_start = max(f0, self.keep_start)
        ov_end = min(f1, self.keep_end)
        if ov_start >= ov_end:
            if f1 <= self.keep_start:
                self.frames_skipped_head += expected_f
            else:
                self.frames_skipped_tail += expected_f
            return self

        if ov_start > f0:
            self.frames_skipped_head += ov_start - f0
        if ov_end < f1:
            self.frames_skipped_tail += f1 - ov_end

        local_s = ov_start - f0
        local_e = ov_end - f0
        sub = block[:, :, local_s:local_e, :, :]
        u8_gpu = fp32_block_to_gpu_rgb24(sub)
        # Copy 4x-smaller uint8 block to CPU and hand off to async FFmpeg pipe
        u8_cpu = u8_gpu.to(device="cpu", non_blocking=False)
        del u8_gpu
        self.pipe.push(u8_cpu)
        self.frames_written += (ov_end - ov_start)
        return self


def _is_sol_stream_capable(vae: Any, core: Any, shape: tuple[int, ...]) -> bool:
    try:
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        if (
            type(core) is not MiniMaxH3VideoVAE
            or not getattr(core, "noncausal", False)
            or getattr(core.decode, "__func__", None) is not MiniMaxH3VideoVAE.decode
            or getattr(core.decode_noncausal, "__func__", None) is not MiniMaxH3VideoVAE.decode_noncausal
            or not getattr(core, "comfy_has_chunked_io", False)
            or tuple(shape[:2]) != (1, 3)
            or shape[2] < 1
        ):
            return False
        inspect.signature(vae.prepare_decode).bind(None)
        inspect.signature(core.decode).bind(None, output_buffer=None)
        inspect.signature(core.decode_noncausal).bind(None, output_buffer=None)
        return True
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def _should_use_compact_ffn(vae: Any, core: Any, video_lat: torch.Tensor) -> bool:
    """Match H3Unified/decode.py compact FFN heuristic so 15s high-res stays safe on 8GB VRAM."""
    try:
        from comfy.ldm.minimax.vae import NonCausalViT3DDecoder, FeedForward
        d = getattr(core, "decoder", None)
        if type(d) is not NonCausalViT3DDecoder or not all(
            type(blk.ff) is FeedForward and hasattr(blk.ff, "w1") and hasattr(blk.ff, "w2")
            for blk in d.blocks
        ):
            return False
        t, h, w = video_lat.shape[-3:]
        area = h * w
        if t * area >= 580000:
            return True
        if getattr(vae.device, "type", None) == "cuda":
            free_vram, _ = torch.cuda.mem_get_info(vae.device)
            native = int(vae.memory_used_decode(video_lat.shape, vae.vae_dtype))
            if native + 512 * _MIB > free_vram:
                return True
        return False
    except Exception:
        return False


@contextlib.contextmanager
def _compact_decoder_ctx(decoder: Any, enabled: bool):
    if not enabled:
        yield
        return
    # Reuse H3Unified's battle-tested compact_ffn + AST-verified QKV early-release if available
    try:
        from . import decode as h3_decode
        with h3_decode.temporary(decoder):
            yield
        return
    except Exception:
        pass
    # Fallback standalone compact_ffn (same exact math as H3Unified/decode.py)
    import comfy.ops as ops
    with contextlib.ExitStack() as stack:
        for blk in decoder.blocks:
            ff = blk.ff
            orig = ff.forward
            if "forward" in vars(ff):
                stack.callback(setattr, ff, "forward", orig)
            else:
                stack.callback(delattr, ff, "forward")

            def _make(ff_mod, orig_fn):
                def _f(x, pre_norm, residual, residual_scale):
                    if x.ndim != 2 or len(x) <= 4096 or x.dtype != torch.float16 or not x.is_cuda or torch.is_grad_enabled():
                        return orig_fn(x, pre_norm, residual, residual_scale)
                    act = None
                    for i in range(0, len(x), 2048):
                        h = ops.linear_input_act(ff_mod.w1, x[i:i + 2048], "rms_norm", act_weight=pre_norm)
                        gate, up = h.chunk(2, -1)
                        if act is None:
                            act = h.new_empty((len(x), gate.shape[-1]))
                        act[i:i + len(h)].copy_(torch.nn.functional.silu(gate).mul_(up))
                        del gate, up, h
                    return ops.linear_input_act(ff_mod.w2, act, None, residual=residual, residual_scale=residual_scale)
                return _f

            ff.forward = _make(ff, orig)
        yield


def _next_output_path(
    filename_prefix: str,
    width: int,
    height: int,
    save_output: bool,
    has_audio: bool,
    ext: str = "mp4",
) -> tuple[str, str, str, str]:
    """Allocate next non-colliding output path matching VHS / ComfyUI numbering."""
    import folder_paths

    base_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
    full_output_folder, filename, _, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, base_dir, width, height
    )
    os.makedirs(full_output_folder, exist_ok=True)
    # Match VHS counter scanning across both silent and `-audio` files
    pattern = re.compile(rf"^{re.escape(filename)}_(\d+)(?:-audio)?\.{re.escape(ext)}$")
    max_counter = 0
    for entry in os.listdir(full_output_folder):
        m = pattern.match(entry)
        if m:
            max_counter = max(max_counter, int(m.group(1)))
    counter = max_counter + 1
    suffix = "-audio" if has_audio else ""
    file_name = f"{filename}_{counter:05d}{suffix}.{ext}"
    full_path = os.path.join(full_output_folder, file_name)
    return full_path, file_name, subfolder, ("output" if save_output else "temp")


def stream_decode_and_export(
    samples: Any,
    vae: Any,
    output_path: str,
    audio_vae: Any = None,
    audio: dict[str, Any] | None = None,
    trim_frames: int = 0,
    frames_cap: int = 0,
    tail_drop: int = 0,
    frame_rate: float = 24.0,
    match_tail: bool = True,
    encoder: str = ENCODER_LIBX264,
    crf: int = 19,
    pix_fmt: str = "yuv420p",
    trim_to_audio: bool = False,
    metadata: dict[str, Any] | None = None,
    release_decoder_after: bool = True,
) -> dict[str, Any]:
    """Core streaming decode + encode engine (usable both inside ComfyUI node and offline tests)."""
    import comfy.model_management as mm
    import comfy.model_prefetch as pf

    t_start = time.perf_counter()
    video_lat, audio_lat = _extract_av_latents(samples)

    # Check accidental audio/video VAE swap
    if audio_vae is not None:
        v_name = type(getattr(vae, "first_stage_model", None)).__name__.lower()
        a_name = type(getattr(audio_vae, "first_stage_model", None)).__name__.lower()
        if "audio" in v_name or "video" in a_name or "sol" in a_name:
            raise ValueError("H3 音视频 VAE 可能错接，请核对视频和音频加载器。")

    core = getattr(vae, "first_stage_model", None)
    if core is not None and hasattr(core, "decode_output_shape") and video_lat.ndim == 5:
        shape = tuple(int(x) for x in core.decode_output_shape(video_lat.shape))
        total_frames, height, width = shape[2], shape[3], shape[4]
    else:
        shape = None
        total_frames = None
        height = width = None

    # 1. Decode audio first (fast & tiny) if audio_vae provided and audio not already decoded
    t_audio_0 = time.perf_counter()
    decoded_audio = audio
    if decoded_audio is None and audio_vae is not None and audio_lat is not None:
        wav = audio_vae.decode(audio_lat).movedim(-1, 1)
        # Match ComfyUI comfy_extras.nodes_audio.vae_decode_audio exactly
        std = torch.std(wav, dim=[1, 2], keepdim=True) * 5.0
        std[std < 1.0] = 1.0
        wav = wav / std
        sr = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100))
        if isinstance(samples, dict) and "sample_rate" in samples:
            sr = samples["sample_rate"]
        decoded_audio = {"waveform": wav.cpu(), "sample_rate": int(sr)}
    t_audio_s = time.perf_counter() - t_audio_0

    sol_streaming = shape is not None and _is_sol_stream_capable(vae, core, shape)

    # Non-Sol fallback: decode via standard vae.decode, then stream GPU/CPU uint8 chunks into FFmpeg
    if not sol_streaming:
        pixels = vae.decode(video_lat)
        if pixels.ndim == 5:
            pixels = pixels.reshape(-1, pixels.shape[-3], pixels.shape[-2], pixels.shape[-1])
        total_frames, height, width = int(pixels.shape[0]), int(pixels.shape[1]), int(pixels.shape[2])
        keep_start, keep_end, eff_match = compute_trim_plan(
            total_frames, trim_frames, frames_cap, tail_drop, frame_rate, match_tail
        )
        kept_frames = keep_end - keep_start
        trimmed_audio = trim_audio_exact(decoded_audio, keep_start, kept_frames, frame_rate, eff_match)
        return _encode_tensor_fallback(
            pixels[keep_start:keep_end],
            trimmed_audio,
            output_path,
            width,
            height,
            frame_rate,
            encoder,
            crf,
            pix_fmt,
            trim_to_audio,
            metadata,
            t_start,
            t_audio_s,
        )

    keep_start, keep_end, eff_match = compute_trim_plan(
        total_frames, trim_frames, frames_cap, tail_drop, frame_rate, match_tail
    )
    kept_frames = keep_end - keep_start
    trimmed_audio = trim_audio_exact(decoded_audio, keep_start, kept_frames, frame_rate, eff_match)

    ffmpeg_exe = _find_ffmpeg()
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="h3_stream_", dir=out_dir)
    audio_f32_path = None
    audio_sr = audio_ch = 0
    meta_path = None
    tmp_video_path = os.path.join(tmp_dir, f"out_{uuid.uuid4().hex}{Path(output_path).suffix or '.mp4'}")
    pipe = None

    try:
        if trimmed_audio is not None:
            wf = trimmed_audio["waveform"]
            audio_sr = int(trimmed_audio["sample_rate"])
            audio_ch = int(wf.shape[1])
            audio_f32_path = os.path.join(tmp_dir, "audio.f32")
            audio_bytes = wf.squeeze(0).transpose(0, 1).contiguous().to(dtype=torch.float32, device="cpu").numpy().tobytes()
            with open(audio_f32_path, "wb") as af:
                af.write(audio_bytes)
            del audio_bytes

        if metadata:
            meta_path = os.path.join(tmp_dir, "metadata.txt")
            _write_ffmetadata(metadata, meta_path)

        cmd = _build_ffmpeg_command(
            ffmpeg_exe=ffmpeg_exe,
            width=width,
            height=height,
            fps=frame_rate,
            output_path=tmp_video_path,
            encoder=encoder,
            crf=crf,
            pix_fmt=pix_fmt,
            audio_f32_path=audio_f32_path,
            audio_sr=audio_sr,
            audio_ch=audio_ch,
            kept_frames=kept_frames,
            trim_to_audio=trim_to_audio,
            metadata_path=meta_path,
        )

        pipe = _AsyncFFmpegPipe(cmd, queue_depth=2)
        sink = _GPUUint8StreamSink(shape, keep_start, keep_end, pipe, allow_early_stop=True)
        compact = _should_use_compact_ffn(vae, core, video_lat)

        t_dec_0 = time.perf_counter()
        with torch.no_grad():
            with mm.cuda_device_context(vae.device):
                with pf.pause_malloc_graph():
                    vae.prepare_decode(video_lat.shape)
                z = video_lat.to(device=vae.device, dtype=vae.vae_dtype)
                try:
                    with _compact_decoder_ctx(core.decoder, compact):
                        core.decode(z, output_buffer=sink)
                except _EarlyStopDecode:
                    pass
                del z
        t_dec_s = time.perf_counter() - t_dec_0

        if sink.frames_written != kept_frames:
            raise RuntimeError(
                f"H3 Sol 流式导出帧数不一致: 期望 {kept_frames} 帧，实际写入 {sink.frames_written} 帧。"
            )

        t_flush_0 = time.perf_counter()
        pipe.finish()
        pipe = None
        t_flush_s = time.perf_counter() - t_flush_0

        os.replace(tmp_video_path, output_path)

        if release_decoder_after:
            _release_vae_safely(vae)

        t_total_s = time.perf_counter() - t_start
        LOGGER.info(
            "[H3 Sol Stream] done: %s (%dx%d, %d/%d frames, skip head=%d tail=%d, early_stop=%s, "
            "enc=%s crf=%d, compact=%s) audio=%.2fs decode+pipe=%.2fs flush=%.2fs total=%.2fs",
            os.path.basename(output_path), width, height, sink.frames_written, total_frames,
            sink.frames_skipped_head, sink.frames_skipped_tail, sink.early_stopped,
            encoder, crf, compact, t_audio_s, t_dec_s, t_flush_s, t_total_s,
        )
        return {
            "output_path": output_path,
            "audio": trimmed_audio,
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "kept_frames": kept_frames,
            "skipped_head": sink.frames_skipped_head,
            "skipped_tail": sink.frames_skipped_tail,
            "early_stopped": sink.early_stopped,
            "compact_ffn": compact,
            "streaming_sol": True,
            "audio_s": round(t_audio_s, 3),
            "decode_pipe_s": round(t_dec_s, 3),
            "flush_s": round(t_flush_s, 3),
            "total_s": round(t_total_s, 3),
        }
    except BaseException:
        if pipe is not None:
            pipe.abort()
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _encode_tensor_fallback(
    pixels_thwc: torch.Tensor,
    trimmed_audio: dict[str, Any] | None,
    output_path: str,
    width: int,
    height: int,
    frame_rate: float,
    encoder: str,
    crf: int,
    pix_fmt: str,
    trim_to_audio: bool,
    metadata: dict[str, Any] | None,
    t_start: float,
    t_audio_s: float,
) -> dict[str, Any]:
    ffmpeg_exe = _find_ffmpeg()
    kept_frames = int(pixels_thwc.shape[0])
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="h3_stream_fb_", dir=out_dir)
    audio_f32_path = None
    audio_sr = audio_ch = 0
    meta_path = None
    tmp_video_path = os.path.join(tmp_dir, f"out_{uuid.uuid4().hex}{Path(output_path).suffix or '.mp4'}")
    pipe = None
    try:
        if trimmed_audio is not None:
            wf = trimmed_audio["waveform"]
            audio_sr = int(trimmed_audio["sample_rate"])
            audio_ch = int(wf.shape[1])
            audio_f32_path = os.path.join(tmp_dir, "audio.f32")
            with open(audio_f32_path, "wb") as af:
                af.write(wf.squeeze(0).transpose(0, 1).contiguous().to(dtype=torch.float32, device="cpu").numpy().tobytes())
        if metadata:
            meta_path = os.path.join(tmp_dir, "metadata.txt")
            _write_ffmetadata(metadata, meta_path)
        cmd = _build_ffmpeg_command(
            ffmpeg_exe=ffmpeg_exe, width=width, height=height, fps=frame_rate,
            output_path=tmp_video_path, encoder=encoder, crf=crf, pix_fmt=pix_fmt,
            audio_f32_path=audio_f32_path, audio_sr=audio_sr, audio_ch=audio_ch,
            kept_frames=kept_frames, trim_to_audio=trim_to_audio, metadata_path=meta_path,
        )
        pipe = _AsyncFFmpegPipe(cmd, queue_depth=2)
        for i in range(0, kept_frames, 16):
            chunk = pixels_thwc[i:i + 16]
            u8 = torch.add(torch.mul(chunk.float(), 255.0), 0.5).clamp_(0.0, 255.0).to(torch.uint8).cpu().contiguous()
            pipe.push(u8)
        pipe.finish()
        pipe = None
        os.replace(tmp_video_path, output_path)
        return {
            "output_path": output_path,
            "audio": trimmed_audio,
            "width": width,
            "height": height,
            "total_frames": kept_frames,
            "kept_frames": kept_frames,
            "skipped_head": 0,
            "skipped_tail": 0,
            "early_stopped": False,
            "compact_ffn": False,
            "streaming_sol": False,
            "audio_s": round(t_audio_s, 3),
            "decode_pipe_s": 0.0,
            "flush_s": 0.0,
            "total_s": round(time.perf_counter() - t_start, 3),
        }
    except BaseException:
        if pipe is not None:
            pipe.abort()
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _release_vae_safely(vae: Any) -> None:
    try:
        import comfy.model_management as mm
        patcher = getattr(vae, "patcher", None)
        unload = getattr(mm, "unload_model_and_clones", None)
        if callable(unload) and hasattr(patcher, "clone_base_uuid"):
            if getattr(vae.device, "type", None) == "cuda":
                torch.cuda.synchronize(vae.device)
            unload(patcher, unload_additional_models=False)
            mm.soft_empty_cache()
    except Exception:
        pass


class H3U_SolStreamVideoExport:
    """ComfyUI V1-compatible universal Sol-H3-VAE GPU uint8 streaming video exporter."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 1.0}),
                "filename_prefix": ("STRING", {"default": "H3_Stream/video"}),
                "encoder": (ENCODERS, {"default": ENCODER_LIBX264}),
                "crf": ("INT", {"default": 19, "min": 0, "max": 51, "step": 1}),
                "pix_fmt": (["yuv420p", "yuv420p10le"], {"default": "yuv420p"}),
                "save_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "audio_vae": ("VAE",),
                "audio": ("AUDIO",),
                "trim_frames": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1}),
                "frames_cap": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1}),
                "tail_drop": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
                "match_tail": ("BOOLEAN", {"default": True}),
                "save_metadata": ("BOOLEAN", {"default": False}),
                "trim_to_audio": ("BOOLEAN", {"default": False}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("VHS_FILENAMES", "AUDIO")
    RETURN_NAMES = ("Filenames", "audio")
    FUNCTION = "export"
    OUTPUT_NODE = True
    CATEGORY = "H3/统一版"

    def export(
        self,
        samples,
        vae,
        frame_rate=24.0,
        filename_prefix="H3_Stream/video",
        encoder=ENCODER_LIBX264,
        crf=19,
        pix_fmt="yuv420p",
        save_output=True,
        audio_vae=None,
        audio=None,
        trim_frames=0,
        frames_cap=0,
        tail_drop=0,
        match_tail=True,
        save_metadata=False,
        trim_to_audio=False,
        prompt=None,
        extra_pnginfo=None,
        unique_id=None,
    ):
        from comfy.cli_args import args as comfy_args

        video_lat, audio_lat = _extract_av_latents(samples)
        core = getattr(vae, "first_stage_model", None)
        if core is not None and hasattr(core, "decode_output_shape") and video_lat.ndim == 5:
            sh = core.decode_output_shape(video_lat.shape)
            h, w = int(sh[3]), int(sh[4])
        else:
            h = int(video_lat.shape[-2]) * 16
            w = int(video_lat.shape[-1]) * 16

        has_audio = (audio is not None) or (audio_vae is not None and audio_lat is not None)
        full_path, file_name, subfolder, out_type = _next_output_path(
            filename_prefix, w, h, bool(save_output), has_audio, ext="mp4"
        )

        metadata = None
        if save_metadata and not getattr(comfy_args, "disable_metadata", False):
            metadata = dict(extra_pnginfo or {})
            if prompt is not None:
                metadata["prompt"] = prompt

        info = stream_decode_and_export(
            samples=samples,
            vae=vae,
            output_path=full_path,
            audio_vae=audio_vae,
            audio=audio,
            trim_frames=int(trim_frames or 0),
            frames_cap=int(frames_cap or 0),
            tail_drop=int(tail_drop or 0),
            frame_rate=float(frame_rate),
            match_tail=bool(match_tail),
            encoder=encoder,
            crf=int(crf),
            pix_fmt=pix_fmt,
            trim_to_audio=bool(trim_to_audio),
            metadata=metadata,
            release_decoder_after=True,
        )

        preview = {
            "filename": file_name,
            "subfolder": subfolder,
            "type": out_type,
            "format": "video/h264-mp4",
            "frame_rate": float(frame_rate),
            "fullpath": full_path,
        }
        vhs_filenames = (bool(save_output), [full_path])
        return {
            "ui": {"gifs": [preview]},
            "result": (vhs_filenames, info["audio"]),
        }


NODE_CLASS_MAPPINGS = {
    "H3U_SolStreamVideoExport": H3U_SolStreamVideoExport,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3U_SolStreamVideoExport": "H3 Sol-VAE 边解边压流式直出",
}
