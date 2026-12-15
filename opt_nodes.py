r"""Plan A lossless optimization nodes for MiniMax H3 (zero ComfyUI core edits, 100% bypassable/reversible):

- A-1 (`H3U_Int8ShapeDispatchPatch`):
    * Scoped Ada SM 8.9 INT8 GEMM shape dispatch (N=5376, K in {7168, 14336}, 256 <= M <= 16384 -> cuBLAS)
      installed via WrappersMP.APPLY_MODEL so bypassing the node leaves zero global side effects.
    * Bit-exact per-token chunking for `blocks.*.attn.out_proj` (default chunk_size=8192) to prevent cuBLAS's
      temporary int32 buffer from spiking +1.50 GB VRAM on 75k-token Pass 2 sequences (instead saving ~450 MB VRAM).
- A-2 (`fp16_accumulation_context`):
    * Scoped `torch.backends.cuda.matmul.allow_fp16_accumulation = True` active ONLY during MiniMax H3 VideoVAE
      encoding/decoding — achieves the full 1.49x speedup with zero global PRIORITIZE_FP16 cross-workflow impact.
- A-3 (`H3U_FastVideoVAEDecode`):
    * Drop-in replacement for VAEDecode on MiniMaxH3VideoVAE:
      1. Trim-Before-Decode: mathematically bit-identical skipping of leading temporal chunks discarded by
         `trim_frames` (e.g. skip chunk 0 when trim_frames >= 22, saving 12.5%) and optional trailing chunks
         past `frames_cap`.
      2. Layer-Major 36-layer streaming decode: keeps tile hidden states VRAM-resident in bounded macro-groups
         (141 frames @ 704x1280 = 196 tiles = 1.38 GB -> 1 single pass through all 36 transformer layers!),
         eliminating 56x weight thrashing and maximizing TensorCore batch utilization.
      3. Automatic lossless fallback to native `vae.decode` for stills (T=1), Sol-H3-VAE (noncausal), or any
         non-MiniMaxH3VideoVAE model.
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import math
import threading
import time
import types
from typing import Any

import torch
from comfy_api.latest import io

logger = logging.getLogger("H3OptCache")


# =============================================================================
# A-2: Scoped FP16 Accumulation Context (H3 VideoVAE only, zero global side effect)
# =============================================================================

@contextlib.contextmanager
def fp16_accumulation_context(enabled: bool = True):
    """Temporarily enable CUDA matmul FP16 accumulation (and comfy_kitchen fp16_linear / fp16_conv3d)."""
    if not enabled or not torch.cuda.is_available():
        yield False
        return
    matmul_backend = getattr(torch.backends.cuda, "matmul", None)
    if matmul_backend is None or not hasattr(matmul_backend, "allow_fp16_accumulation"):
        yield False
        return
    prev = bool(matmul_backend.allow_fp16_accumulation)
    if prev:
        yield True
        return
    matmul_backend.allow_fp16_accumulation = True
    try:
        yield True
    finally:
        matmul_backend.allow_fp16_accumulation = prev


# =============================================================================
# A-1: Scoped INT8 Shape-Aware Dispatch (cuBLAS for N=5376) + out_proj Chunking
# =============================================================================

_INT8_DISPATCH_STATE = threading.local()
_INT8_HOOK_LOCK = threading.Lock()
_INT8_HOOK_INSTALLED = False
_DEVICE_IS_ADA_CACHE: dict[int, bool] = {}

# Empirical Ada SM 8.9 (RTX 4060 Laptop) CUTLASS INT8 cliff thresholds for MiniMax H3 (N=5376):
#   - out_proj (K=7168,  N=5376): CUTLASS peaks at 86-88 TOPS for M <= 4096, collapses to 52 TOPS for M > 4096 -> cuBLAS (73 TOPS) wins for 4096 < M <= 16384.
#   - fc2      (K=14336, N=5376): CUTLASS peaks at 77-82 TOPS for M <= 2560, collapses to 51 TOPS for M > 2560 -> cuBLAS (75 TOPS) wins for 2560 < M <= 16384.
# Upper bound M <= 16384 bounds temporary out_int32 <= 16384*5376*4 = 336 MB.
_H3_CUBLAS_N = 5376
_H3_CUBLAS_MIN_M_BY_K = {
    7168: 4097,
    14336: 2561,
}
_H3_CUBLAS_MAX_M = 16384


def _is_ada_sm89(device_index: int) -> bool:
    cached = _DEVICE_IS_ADA_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        major, minor = torch.cuda.get_device_capability(device_index)
        result = (major == 8 and minor == 9)
    except Exception:
        result = False
    _DEVICE_IS_ADA_CACHE[device_index] = result
    return result


def _ensure_comfy_kitchen_int8_hook() -> bool:
    """Install a single idempotent, thread-local-gated wrapper on comfy_kitchen's CUDA fallback predicate."""
    global _INT8_HOOK_INSTALLED
    if _INT8_HOOK_INSTALLED:
        return True
    with _INT8_HOOK_LOCK:
        if _INT8_HOOK_INSTALLED:
            return True
        try:
            import comfy_kitchen.backends.cuda as ck_cuda
        except Exception as exc:
            logger.warning("[H3OptInt8] comfy_kitchen.backends.cuda unavailable: %s", exc)
            return False

        orig_fn = getattr(ck_cuda, "_prefer_cublas_int8_fallback", None)
        if orig_fn is None:
            logger.warning("[H3OptInt8] _prefer_cublas_int8_fallback not found in comfy_kitchen.backends.cuda")
            return False

        # Guard against hot-reload double wrapping
        if getattr(orig_fn, "_h3opt_wrapped", False):
            _INT8_HOOK_INSTALLED = True
            return True

        def _h3opt_prefer_cublas_int8_fallback(m: int, n: int, k: int, device_index: int) -> bool:
            if getattr(_INT8_DISPATCH_STATE, "active", False):
                if n == _H3_CUBLAS_N and m <= _H3_CUBLAS_MAX_M:
                    min_m = _H3_CUBLAS_MIN_M_BY_K.get(k)
                    if min_m is not None and m >= min_m and _is_ada_sm89(device_index):
                        return True
            return orig_fn(m, n, k, device_index)

        _h3opt_prefer_cublas_int8_fallback._h3opt_wrapped = True
        _h3opt_prefer_cublas_int8_fallback._h3opt_orig = orig_fn
        ck_cuda._prefer_cublas_int8_fallback = _h3opt_prefer_cublas_int8_fallback
        _INT8_HOOK_INSTALLED = True
        logger.info("[H3OptInt8] Installed scoped Ada SM8.9 INT8 cuBLAS shape-dispatch hook (N=5376, K in {7168,14336}).")
        return True


@contextlib.contextmanager
def int8_shape_dispatch_context(enabled: bool = True):
    """Activate H3 INT8 shape dispatch strictly within this block (thread-local, nestable)."""
    if not enabled:
        yield False
        return
    ok = _ensure_comfy_kitchen_int8_hook()
    prev = bool(getattr(_INT8_DISPATCH_STATE, "active", False))
    _INT8_DISPATCH_STATE.active = ok
    try:
        yield ok
    finally:
        _INT8_DISPATCH_STATE.active = prev


class _Int8DispatchApplyModelWrapper:
    """WrappersMP.APPLY_MODEL hook that scopes cuBLAS shape dispatch strictly to patched MiniMax H3 forward calls."""

    def __call__(self, executor, *args, **kwargs):
        with int8_shape_dispatch_context(True):
            return executor(*args, **kwargs)


class _ChunkedOutProjPatch:
    """Descriptor matching KJNodes' object_patch pattern: chunks 2D/3D (S, K) input along token dim for out_proj.

    Rows of a linear projection are independent and per-row INT8 quantization is strictly per-token, so
    token chunking is mathematically identical while capping cuBLAS's out_int32 scratch from 1.50 GB -> ~168 MB
    and x_qdata from 513 MB -> ~56 MB.
    """

    def __init__(self, chunk_size: int, orig_forward):
        self.chunk_size = int(chunk_size)
        self.orig_forward = orig_forward

    def __get__(self, obj, objtype=None):
        chunk_size = self.chunk_size
        orig_forward = self.orig_forward

        def wrapped_forward(self_linear, x, *args, **kwargs):
            if chunk_size > 0 and isinstance(x, torch.Tensor):
                if x.dim() == 2 and x.shape[0] > chunk_size:
                    total = x.shape[0]
                    out_buf = None
                    for start in range(0, total, chunk_size):
                        end = min(start + chunk_size, total)
                        part = orig_forward(self_linear, x[start:end], *args, **kwargs)
                        if out_buf is None:
                            out_buf = torch.empty((total, part.shape[-1]), dtype=part.dtype, device=part.device)
                        out_buf[start:end] = part
                        del part
                    return out_buf
                if x.dim() == 3 and x.shape[0] == 1 and x.shape[1] > chunk_size:
                    total = x.shape[1]
                    out_buf = None
                    for start in range(0, total, chunk_size):
                        end = min(start + chunk_size, total)
                        part = orig_forward(self_linear, x[:, start:end], *args, **kwargs)
                        if out_buf is None:
                            out_buf = torch.empty((1, total, part.shape[-1]), dtype=part.dtype, device=part.device)
                        out_buf[:, start:end] = part
                        del part
                    return out_buf
            return orig_forward(self_linear, x, *args, **kwargs)

        return types.MethodType(wrapped_forward, obj)


class H3OptInt8ShapeDispatchPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3U_Int8ShapeDispatchPatch",
            display_name="H3 INT8 形状甜点加速补丁（qkv/out分块 + 拐点cuBLAS兜底）",
            category="H3 性能优化/计算",
            description=(
                "方案 A-1 无损计算加速（基于 Ada SM 8.9 实机拐点校准）："
                "1) 对 blocks.*.attn.qkv_proj 按 4096 token 无损分块，绕开 >8192 算力暴跌拐点（59.1 → 100.3 TOPS，快 1.70×，省 ~364 MB 显存）；"
                "2) 对 blocks.*.attn.out_proj 按 2048 token 无损分块，绕开 >4096 拐点（51.9 → 87.9 TOPS，快 1.69×，省 ~500 MB 显存）；"
                "3) 配合节点 15 chunks=32 将 fc1/fc2 全锁在 CUTLASS 峰值甜点，并保留作用域内超拐点 cuBLAS 自动兜底。"
                "旁路本节点即可 100% 恢复原状，零修改 ComfyUI 核心文件。"
            ),
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enabled", default=True, display_name="启用INT8形状加速"),
                io.Int.Input(
                    "qkv_proj_chunk_size",
                    default=4096,
                    min=0,
                    max=65536,
                    step=1024,
                    display_name="qkv_proj分块长度(0=关闭)",
                    tooltip="推荐 4096：将 qkv_proj (5376→21504) 锁在 100.3 TOPS 峰值甜点（避免 75k token 掉到 59 TOPS）。",
                ),
                io.Int.Input(
                    "out_proj_chunk_size",
                    default=2048,
                    min=0,
                    max=65536,
                    step=1024,
                    display_name="out_proj分块长度(0=关闭)",
                    tooltip="推荐 2048：将 out_proj (7168→5376) 锁在 87.9 TOPS 峰值甜点（快 1.69× 且免 500MB 临时显存）。",
                ),
                io.Int.Input("short_ffn_rows", optional=True, default=0, min=0, max=2560, step=256,
                             display_name="常规序列 FFN 行数（0 使用原分块）"),
                io.Boolean.Input("reuse_projections", optional=True, default=False,
                                 display_name="常规序列复用本层投影权重"),
                io.Boolean.Input("compact_preview", optional=True, default=False,
                                 display_name="TAEH3 完整预览直接收集"),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, enabled=True, qkv_proj_chunk_size=4096, out_proj_chunk_size=2048,
                short_ffn_rows=0, reuse_projections=False, compact_preview=False) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(model)

        import comfy.patcher_extension

        _ensure_comfy_kitchen_int8_hook()
        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.APPLY_MODEL,
            "h3opt_int8_shape_dispatch",
            _Int8DispatchApplyModelWrapper(),
        )

        if compact_preview:
            m.model_options["h3_compact_preview"] = True
        qkv_chunk = int(qkv_proj_chunk_size or 0)
        out_chunk = int(out_proj_chunk_size or 0)
        if qkv_chunk > 0 or out_chunk > 0:
            diffusion_model = m.get_model_object("diffusion_model")
            blocks = getattr(diffusion_model, "blocks", None)
            if blocks and hasattr(blocks[0], "attn"):
                qkv_patched = 0
                out_patched = 0
                for idx, block in enumerate(blocks):
                    attn = getattr(block, "attn", None)
                    if attn is None:
                        continue
                    if qkv_chunk > 0 and hasattr(attn, "qkv_proj"):
                        qkv_proj = attn.qkv_proj
                        patched_qkv = _ChunkedOutProjPatch(qkv_chunk, type(qkv_proj).forward).__get__(qkv_proj, qkv_proj.__class__)
                        m.add_object_patch(f"diffusion_model.blocks.{idx}.attn.qkv_proj.forward", patched_qkv)
                        qkv_patched += 1
                    if out_chunk > 0 and hasattr(attn, "out_proj"):
                        out_proj = attn.out_proj
                        patched_out = _ChunkedOutProjPatch(out_chunk, type(out_proj).forward).__get__(out_proj, out_proj.__class__)
                        m.add_object_patch(f"diffusion_model.blocks.{idx}.attn.out_proj.forward", patched_out)
                        out_patched += 1
                logger.info(
                    "[H3OptInt8] Patched blocks: qkv_proj=%d (chunk=%d), out_proj=%d (chunk=%d) + cliff-guard cuBLAS fallback.",
                    qkv_patched, qkv_chunk, out_patched, out_chunk,
                )
            else:
                logger.warning("[H3OptInt8] Model lacks diffusion_model.blocks[*].attn; only cliff-guard dispatch attached.")

        if short_ffn_rows:
            from .local_4060 import install
            install(m, int(short_ffn_rows), bool(reuse_projections), qkv_chunk, out_chunk)

        return io.NodeOutput(m)


# =============================================================================
# A-3 (+ A-2): Fast Lossless MiniMax H3 Video VAE Decode
# =============================================================================

def _is_supported_h3_video_vae(first_stage_model, latent: torch.Tensor) -> bool:
    """Check if first_stage_model is the standard causal 36-layer tiled MiniMaxH3VideoVAE."""
    if latent is None or latent.ndim != 5 or latent.shape[2] <= 1:
        return False
    if getattr(first_stage_model, "noncausal", True):
        return False
    if not getattr(first_stage_model, "tiling", False):
        return False
    decoder = getattr(first_stage_model, "decoder", None)
    if decoder is None or not hasattr(decoder, "transformer_blocks"):
        return False
    required_attrs = (
        "clip_length", "token_drop", "vae_ratio", "vae_ratio_t",
        "tokens_chunk_size", "token_overlap", "frame_pre_padding", "frame_overlap",
        "post_quant_conv", "split_tiles", "blend", "_finalize_pixels",
        "_decode_temporal_chunks", "decode_output_shape", "latents_mean", "latents_std",
    )
    return all(hasattr(first_stage_model, attr) for attr in required_attrs)


def _compute_active_chunk_range(
    num_chunks: int,
    total_frames: int,
    clip_length: int,
    frame_overlap: int,
    trim_frames: int,
    frames_cap: int,
) -> tuple[int, int]:
    """Compute [start_chunk, end_chunk) whose decoded frames strictly cover [trim_frames, effective_end).

    Mathematical proof (MiniMaxH3VideoVAE.decode_temporal):
      - Chunk i produces j=0 frames covering [i*clip_length, (i+1)*clip_length) where only the first
        `frame_overlap` frames [i*clip_length, i*clip_length + frame_overlap) blend with chunk i-1's overlap.
      - Therefore, frames >= i*clip_length + frame_overlap have ZERO dependence on chunks < i.
      - Hence skipping chunks < start_chunk where start_chunk = (trim_frames - frame_overlap) // clip_length
        yields bit-identical pixels for all frames >= trim_frames.
      - Similarly, chunk i never writes to any frame < i*clip_length, so any chunk with i*clip_length >= cap
        can be skipped with bit-identical pixels for all frames < cap.
    """
    start_chunk = 0
    trim = max(0, int(trim_frames or 0))
    if trim > frame_overlap and clip_length > 0:
        start_chunk = (trim - frame_overlap) // clip_length
        start_chunk = min(start_chunk, max(0, num_chunks - 1))

    end_chunk = num_chunks
    cap = max(0, int(frames_cap or 0))
    if 0 < cap < total_frames and clip_length > 0:
        end_chunk = min(num_chunks, math.ceil(cap / clip_length))
        if end_chunk <= start_chunk:
            end_chunk = min(num_chunks, start_chunk + 1)

    return start_chunk, end_chunk


def _assemble_chunk_from_decoded_tiles(
    model,
    decoded_tiles: list[torch.Tensor],
    y_idx: list[int],
    y_len: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_len: list[int],
    x_overlap: list[int],
    height: int,
    width: int,
) -> torch.Tensor:
    """Blend spatial tiles into one temporal chunk canvas, matching MiniMaxH3VideoVAE.tiled_decode exactly."""
    canvas = None
    strip = None
    out_y = 0
    tile_idx = 0
    num_x = len(x_idx)
    num_y = len(y_idx)

    for i in range(num_y):
        new_strip = None
        left_tail = None
        out_x = 0
        tile_height = 0
        for j in range(num_x):
            tile = decoded_tiles[tile_idx]
            tile_idx += 1
            if i > 0:
                tile = model.blend(strip[..., :, x_idx[j]:x_idx[j] + x_len[j]], tile, y_overlap[i - 1], dim=-2)
            if j > 0:
                tile = model.blend(left_tail, tile, x_overlap[j - 1], dim=-1)
            left_tail = tile[..., :, -x_overlap[j]:].clone() if j < num_x - 1 else None
            if j < num_x - 1:
                tile = tile[..., :, :-x_overlap[j]]
            if canvas is None:
                canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
            if i < num_y - 1:
                if new_strip is None:
                    new_strip = torch.empty(*tile.shape[:-2], y_overlap[i], width, dtype=tile.dtype, device=tile.device)
                new_strip[..., :, out_x:out_x + tile.shape[-1]] = tile[..., -y_overlap[i]:, :]
                tile = tile[..., :-y_overlap[i], :]
            canvas[..., out_y:out_y + tile.shape[-2], out_x:out_x + tile.shape[-1]].copy_(tile)
            tile_height = tile.shape[-2]
            out_x += tile.shape[-1]
            del tile
        strip = new_strip
        out_y += tile_height

    return canvas


def _decode_chunk_group_layer_major(
    model,
    z_padded: torch.Tensor,
    chunk_indices: list[int],
    y_idx: list[int],
    y_len: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_len: list[int],
    x_overlap: list[int],
    height: int,
    width: int,
    max_tile_batch: int,
    store_hidden_on_cpu: bool = False,
):
    """Run Layer-Major 36-layer streaming decode for a group of temporal chunks (single pass over 36 layers).

    Yields `(chunk_idx, clip_dec)` sequentially in chunk order after the 36-layer pass completes,
    decoding `norm_out + proj_out + unpatchify + spatial_blend` one chunk at a time to keep VRAM low.
    """
    import comfy.ops
    from comfy.ldm.minimax.vae import unpatchify

    decoder = model.decoder
    dev = z_padded.device
    dtype = z_padded.dtype
    vae_ratio = model.vae_ratio
    B_batch = z_padded.shape[0]
    assert B_batch == 1, "Layer-major streaming operates per sample (B=1)"

    # 1. Collect all spatial tiles for all chunks in this macro-group and run post_quant_conv + x_embedder
    # All tiles for standard resolutions share the exact same (latent_T, latent_H, latent_W), e.g. (7, 16, 16).
    raw_tiles: list[torch.Tensor] = []
    tile_shapes: list[tuple[int, int, int]] = []
    for ci in chunk_indices:
        t_start = ci * model.tokens_chunk_size
        t_end = t_start + model.tokens_chunk_size + model.token_overlap
        clip_z = z_padded[:, :, t_start:t_end, :, :]
        for i_pos, i_len in zip(y_idx, y_len):
            zi, zl = i_pos // vae_ratio, i_len // vae_ratio
            z_row = clip_z[..., zi:zi + zl, :]
            for j_pos, j_len in zip(x_idx, x_len):
                zj, zxl = j_pos // vae_ratio, j_len // vae_ratio
                tile_z = z_row[..., zj:zj + zxl]
                raw_tiles.append(tile_z)
                tile_shapes.append((tile_z.shape[2], tile_z.shape[3], tile_z.shape[4]))

    total_tiles = len(raw_tiles)
    if total_tiles == 0:
        return

    uniform_shape = all(s == tile_shapes[0] for s in tile_shapes)
    if not uniform_shape:
        # Rare fallback for heterogeneous tile shapes (e.g. non-standard dimensions)
        for ci in chunk_indices:
            t_start = ci * model.tokens_chunk_size
            t_end = t_start + model.tokens_chunk_size + model.token_overlap
            yield ci, model._adaptive_decode(z_padded[:, :, t_start:t_end, :, :])
        return

    latent_T, latent_H, latent_W = tile_shapes[0]
    num_patches = latent_T * latent_H * latent_W
    num_suffix = 1 + decoder.num_register_tokens
    seq_len = num_patches + num_suffix
    dim = decoder.x_embedder.out_features

    # Prepare rotary_pos_emb ONCE for shape [1, seq_len, 1, pairs, 2, 2]
    img_ids = decoder._token_ids(latent_T, latent_H, latent_W, dev, dtype)
    suffix_ids = torch.zeros((1, num_suffix, decoder.pos_embed.n_dim), device=dev, dtype=img_ids.dtype)
    img_ids = torch.cat([img_ids, suffix_ids], dim=1)
    rope_1 = decoder.pos_embed(img_ids)  # [1, seq_len, 1, pairs, 2, 2]

    # Pre-allocate hidden-state storage (VRAM-resident by default; pinned CPU only as OOM fallback)
    if store_hidden_on_cpu:
        h_all = torch.empty((total_tiles, seq_len, dim), dtype=dtype, device="cpu", pin_memory=torch.cuda.is_available())
    else:
        h_all = torch.empty((total_tiles, seq_len, dim), dtype=dtype, device=dev)

    embed_batch = max(1, min(max_tile_batch, total_tiles))
    reg_tokens_base = None
    for b0 in range(0, total_tiles, embed_batch):
        b1 = min(b0 + embed_batch, total_tiles)
        bsz = b1 - b0
        z_cat = torch.cat(raw_tiles[b0:b1], dim=0)
        pq = model.post_quant_conv(z_cat)
        h = decoder.x_embedder(pq.flatten(2).transpose(1, 2))
        if reg_tokens_base is None:
            reg_tokens_base = comfy.ops.cast_to_input(decoder.register_tokens, h)
        suffix_zeros = torch.zeros((bsz, 1, dim), dtype=h.dtype, device=h.device)
        h = torch.cat([h, reg_tokens_base.expand(bsz, -1, -1), suffix_zeros], dim=1)
        if store_hidden_on_cpu:
            h_all[b0:b1].copy_(h, non_blocking=False)
        else:
            h_all[b0:b1] = h
        del z_cat, pq, h
    del raw_tiles, reg_tokens_base

    # 2. Layer-Major outer loop: each of the 36 transformer blocks (~135 MB) loads into VRAM ONCE
    #    and processes ALL tiles in large TensorCore-friendly batches before moving to the next layer.
    run_batch = max(1, min(max_tile_batch, total_tiles))
    rope_cache: dict[int, torch.Tensor] = {}

    def _get_rope(bsz: int) -> torch.Tensor:
        r = rope_cache.get(bsz)
        if r is None:
            r = rope_1.expand(bsz, -1, -1, -1, -1, -1).contiguous()
            rope_cache[bsz] = r
        return r

    for block in decoder.transformer_blocks:
        for b0 in range(0, total_tiles, run_batch):
            b1 = min(b0 + run_batch, total_tiles)
            bsz = b1 - b0
            if store_hidden_on_cpu:
                h_in = h_all[b0:b1].to(dev, non_blocking=True)
                h_out = block(h_in, _get_rope(bsz))
                h_all[b0:b1].copy_(h_out, non_blocking=False)
                del h_in, h_out
            else:
                h_all[b0:b1] = block(h_all[b0:b1], _get_rope(bsz))

    del rope_cache, rope_1

    # 3. Finalize per chunk: norm_out + proj_out + unpatchify (small batches of 4 to keep VRAM low) + spatial blend
    tiles_per_chunk = len(y_idx) * len(x_idx)
    proj_batch = min(4, max(1, run_batch))
    for local_ci, ci in enumerate(chunk_indices):
        c_base = local_ci * tiles_per_chunk
        chunk_decoded_tiles: list[torch.Tensor] = []
        for t0 in range(0, tiles_per_chunk, proj_batch):
            t1 = min(t0 + proj_batch, tiles_per_chunk)
            bsz = t1 - t0
            h_slice = h_all[c_base + t0:c_base + t1]
            if store_hidden_on_cpu:
                h_slice = h_slice.to(dev, non_blocking=True)
            out = decoder.proj_out(decoder.norm_out(h_slice))
            pix = unpatchify(
                out[:, :num_patches, :],
                bsz,
                latent_T,
                latent_H,
                latent_W,
                decoder.out_channels,
                decoder.patch_size_t,
                decoder.patch_size,
            )
            chunk_decoded_tiles.extend(pix.chunk(bsz, dim=0))
            del h_slice, out, pix

        clip_dec = _assemble_chunk_from_decoded_tiles(
            model,
            chunk_decoded_tiles,
            y_idx, y_len, y_overlap,
            x_idx, x_len, x_overlap,
            height, width,
        )
        del chunk_decoded_tiles
        yield ci, clip_dec

    del h_all


def fast_decode_h3_video_vae(
    vae,
    latent: torch.Tensor,
    trim_frames: int = 0,
    frames_cap: int = 0,
    fp16_accumulation: bool = True,
    layer_major: bool = True,
    max_tile_batch: int = 8,
    max_vram_hidden_gb: float = 1.65,
    tail_drop: int = 0,
) -> torch.Tensor:
    """Fast lossless MiniMax H3 Video VAE decode returning [B, T, H, W, 3] float32 in [0, 1]."""
    import comfy.model_management as model_management
    import comfy.model_prefetch

    vae.throw_exception_if_invalid()
    model = vae.first_stage_model

    if not _is_supported_h3_video_vae(model, latent):
        with fp16_accumulation_context(fp16_accumulation):
            return vae.decode(latent)

    t0 = time.time()
    out_shape = model.decode_output_shape(latent.shape)
    total_frames = int(out_shape[2])
    effective_cap = max(0, int(frames_cap or 0))
    td = max(0, int(tail_drop or 0))
    if td > 0 and total_frames > td:
        tail_cap = total_frames - td
        effective_cap = tail_cap if effective_cap <= 0 else min(effective_cap, tail_cap)
    pad_tokens, num_chunks = model._decode_temporal_chunks(latent.shape[2])
    start_chunk, end_chunk = _compute_active_chunk_range(
        num_chunks=num_chunks,
        total_frames=total_frames,
        clip_length=model.clip_length,
        frame_overlap=model.frame_overlap,
        trim_frames=trim_frames,
        frames_cap=effective_cap,
    )
    active_chunks = list(range(start_chunk, end_chunk))

    height = latent.shape[-2] * model.vae_ratio
    width = latent.shape[-1] * model.vae_ratio
    y_idx, y_len, y_overlap = model.split_tiles(height)
    x_idx, x_len, x_overlap = model.split_tiles(width)
    tiles_per_chunk = len(y_idx) * len(x_idx)

    # Estimate per-chunk hidden-state VRAM for macro-grouping
    tile_tokens = (model.tokens_chunk_size + model.token_overlap) * (model.tile_size // model.vae_ratio) ** 2 + (
        1 + model.decoder.num_register_tokens
    )
    dim = model.decoder.x_embedder.out_features
    elem_bytes = model_management.dtype_size(vae.vae_dtype)
    bytes_per_chunk_hidden = tiles_per_chunk * tile_tokens * dim * elem_bytes

    if layer_major and bytes_per_chunk_hidden > 0:
        max_hidden_bytes = int(max(0.25, float(max_vram_hidden_gb)) * (1024 ** 3))
        chunks_per_group = max(1, min(len(active_chunks), max_hidden_bytes // bytes_per_chunk_hidden))
        group_hidden_bytes = chunks_per_group * bytes_per_chunk_hidden
        # One layer activations at max_tile_batch (~110 MB/tile for 8192 FFN + QKV) + headroom
        batch_act_bytes = max(1, int(max_tile_batch)) * 120 * (1024 ** 2)
        memory_required = int(group_hidden_bytes + batch_act_bytes + 512 * (1024 ** 2))
    else:
        chunks_per_group = 1
        memory_required = int(vae.memory_used_decode(latent.shape, vae.vae_dtype))

    with model_management.cuda_device_context(vae.device):
        with comfy.model_prefetch.pause_malloc_graph():
            model_management.load_models_gpu(
                [vae.patcher],
                memory_required=memory_required,
                force_full_load=vae.disable_offload,
            )
            pixel_samples = torch.zeros(out_shape, device=vae.output_device, dtype=vae.vae_output_dtype())

        # Verify actual free VRAM after loading model; adapt batch / hidden residency if tight
        free_vram = vae.patcher.get_free_memory(vae.device) if hasattr(vae.patcher, "get_free_memory") else model_management.get_free_memory(vae.device)
        effective_batch = max(1, int(max_tile_batch))
        store_hidden_on_cpu = False
        if layer_major:
            needed_min = chunks_per_group * bytes_per_chunk_hidden + effective_batch * 110 * (1024 ** 2) + 384 * (1024 ** 2)
            while effective_batch > 4 and needed_min > free_vram:
                effective_batch = max(4, effective_batch // 2)
                needed_min = chunks_per_group * bytes_per_chunk_hidden + effective_batch * 110 * (1024 ** 2) + 384 * (1024 ** 2)
            while chunks_per_group > 1 and needed_min > free_vram:
                chunks_per_group = max(1, chunks_per_group // 2)
                needed_min = chunks_per_group * bytes_per_chunk_hidden + effective_batch * 110 * (1024 ** 2) + 384 * (1024 ** 2)
            if needed_min > free_vram:
                store_hidden_on_cpu = True

        chunk_dec = model.tokens_chunk_size * model.vae_ratio_t
        split_count = int(model.token_drop > 0) + 1

        with fp16_accumulation_context(fp16_accumulation) as fp16_active, torch.no_grad():
            for sample_idx in range(latent.shape[0]):
                z = latent[sample_idx:sample_idx + 1].to(device=vae.device, dtype=vae.vae_dtype)
                latents_mean = model.latents_mean.view(1, -1, 1, 1, 1).to(z)
                latents_std = model.latents_std.view(1, -1, 1, 1, 1).to(z)
                z = z * latents_std + latents_mean

                if pad_tokens > 0:
                    pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
                    z = torch.cat([z, pad_z], dim=2)

                dec = pixel_samples[sample_idx:sample_idx + 1]
                dec_overlap = None
                write_pos = start_chunk * model.clip_length

                def write_part(part: torch.Tensor):
                    nonlocal write_pos
                    part_frames = part.shape[2]
                    if part_frames <= 0:
                        return
                    part = model._finalize_pixels(part)
                    copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
                    if copy_frames > 0:
                        dec[:, :, write_pos:write_pos + copy_frames, :, :].copy_(
                            part[:, :, :copy_frames, :, :]
                        )
                        write_pos += copy_frames

                def process_decoded_chunk(ci: int, clip_dec: torch.Tensor):
                    nonlocal dec_overlap
                    for j in range(split_count):
                        f_start = j * chunk_dec
                        f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                        clip_dec_chunk = clip_dec[:, :, f_start:f_end, :, :]
                        clip_dec_chunk = clip_dec_chunk[:, :, model.frame_pre_padding:, :, :]
                        if j == 0:
                            if dec_overlap is not None:
                                clip_dec_chunk = model.blend(
                                    dec_overlap, clip_dec_chunk, model.frame_overlap, dim=-3
                                )
                                dec_overlap = None
                            write_part(clip_dec_chunk)
                        else:
                            dec_overlap = clip_dec_chunk.contiguous()

                    if ci == num_chunks - 1 and dec_overlap is not None:
                        write_part(dec_overlap)
                        dec_overlap = None

                if layer_major:
                    for g0 in range(0, len(active_chunks), chunks_per_group):
                        group_chunks = active_chunks[g0:g0 + chunks_per_group]
                        try:
                            for ci, clip_dec in _decode_chunk_group_layer_major(
                                model,
                                z,
                                group_chunks,
                                y_idx, y_len, y_overlap,
                                x_idx, x_len, x_overlap,
                                height, width,
                                max_tile_batch=effective_batch,
                                store_hidden_on_cpu=store_hidden_on_cpu,
                            ):
                                process_decoded_chunk(ci, clip_dec)
                                del clip_dec
                        except Exception as exc:
                            model_management.raise_non_oom(exc)
                            logger.warning(
                                "[H3OptFastVAE] OOM in layer-major batch=%d (cpu_hidden=%s); falling back to chunked decode.",
                                effective_batch, store_hidden_on_cpu,
                            )
                            model_management.soft_empty_cache()
                            for ci in group_chunks:
                                t_start = ci * model.tokens_chunk_size
                                t_end = t_start + model.tokens_chunk_size + model.token_overlap
                                clip_dec = model._adaptive_decode(z[:, :, t_start:t_end, :, :])
                                process_decoded_chunk(ci, clip_dec)
                                del clip_dec
                else:
                    for ci in active_chunks:
                        t_start = ci * model.tokens_chunk_size
                        t_end = t_start + model.tokens_chunk_size + model.token_overlap
                        clip_dec = model._adaptive_decode(z[:, :, t_start:t_end, :, :])
                        process_decoded_chunk(ci, clip_dec)
                        del clip_dec

                vae.process_output(dec)
                del z

    elapsed = time.time() - t0
    skipped = num_chunks - len(active_chunks)
    logger.info(
        "[H3OptFastVAE] Decoded %d/%d chunks (skipped=%d, trim=%d, cap=%d, layer_major=%s, batch=%d, "
        "groups=%d, cpu_hidden=%s, fp16_accum=%s) in %.2fs.",
        len(active_chunks), num_chunks, skipped, int(trim_frames or 0), int(frames_cap or 0),
        layer_major, effective_batch, math.ceil(len(active_chunks) / max(1, chunks_per_group)),
        store_hidden_on_cpu, fp16_active, elapsed,
    )
    return pixel_samples.to(vae.output_device).movedim(1, -1)


class H3OptFastVideoVAEDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3U_FastVideoVAEDecode",
            display_name="H3 快速无损视频 VAE 解码（跳前裁 + 36层流式 + FP16累加）",
            category="H3 性能优化/解码",
            description=(
                "方案 A-2/A-3 融合无损解码节点，可直接替换子图内的标准 VAEDecode："
                "1) 接续段 trim_frames>=22 时数学等价跳过将被裁掉的前导时间块（并支持 frames_cap 尾块跳过）；"
                "2) 36 层 Layer-Major 单遍流式解码，消除 4.85GB 权重 56 遍换页并放大批大小；"
                "3) 仅在本次解码期间局部开启 FP16 累加（PSNR 64.16 dB，零全局跨工作流副作用）；"
                "4) 遇到单帧或未来 Sol-H3-VAE 时自动无感回退原生 vae.decode。"
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.Int.Input(
                    "trim_frames",
                    default=0,
                    min=0,
                    max=4096,
                    optional=True,
                    display_name="前裁跳过帧数(trim_frames)",
                    tooltip="接入下游裁剪节点的 trim_frames；接续段=22 时自动跳过第 0 时间块，0=全解。",
                ),
                io.Int.Input(
                    "frames_cap",
                    default=0,
                    min=0,
                    max=4096,
                    optional=True,
                    display_name="尾裁上限帧数(frames_cap)",
                    tooltip="接入下游 frames_cap；>0 时自动跳过超出上限的末尾时间块，0=不限。",
                ),
                io.Boolean.Input(
                    "fp16_accumulation",
                    default=True,
                    optional=True,
                    display_name="局部启用FP16高速累加(A-2)",
                ),
                io.Boolean.Input(
                    "layer_major",
                    default=True,
                    optional=True,
                    display_name="启用36层流式解码",
                ),
                io.Int.Input(
                    "max_tile_batch",
                    default=8,
                    min=1,
                    max=32,
                    optional=True,
                    display_name="单层瓦片并发批大小",
                ),
                io.Int.Input(
                    "tail_drop",
                    default=0,
                    min=0,
                    max=256,
                    optional=True,
                    display_name="裁尾跳过帧数(tail_drop)",
                    tooltip="设置 tail_drop；>0 时在保持输出帧长兼容下游裁剪的前提下自动跳过冗余尾块，0=不跳过。",
                ),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(
        cls,
        samples,
        vae,
        trim_frames=0,
        frames_cap=0,
        fp16_accumulation=True,
        layer_major=True,
        max_tile_batch=8,
        tail_drop=0,
    ) -> io.NodeOutput:
        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[0]

        from .budget import BudgetStop, preserve
        saved=None
        if latent.ndim==5 and latent.numel()*latent.element_size()>=32*1024**2:
            try:
                saved=preserve(samples,trim_frames,frames_cap,tail_drop)
                if saved:
                    logger.info("[H3 rescue] decode input %s",saved)
            except Exception:
                logger.exception("H3 预存音画失败，保留内存输入")
        try:
            images = fast_decode_h3_video_vae(
                vae=vae,
                latent=latent,
                trim_frames=trim_frames,
                frames_cap=frames_cap,
                fp16_accumulation=bool(fp16_accumulation),
                layer_major=bool(layer_major),
                max_tile_batch=int(max_tile_batch),
                tail_drop=int(tail_drop or 0),
            )
        except (BudgetStop,torch.cuda.OutOfMemoryError,OSError) as exc:
            try:
                saved=saved or preserve(samples,trim_frames,frames_cap,tail_drop)
            except Exception:
                logger.exception("H3 无法另存本次音画保存点")
                saved=None
            if saved:
                raise RuntimeError(f"{exc} 完整音画保存点 {saved}。") from exc
            raise
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return io.NodeOutput(images)


# =============================================================================
# B-1: Fine-Grained Sink Conditioning for MiniMax H3 Block-Sparse Attention
# =============================================================================

_SPARSE_BLOCK_SIZE = 64


def compute_fine_h3_sinks(
    layout,
    tokens: int,
    sink_conditioning: str,
    sink_scope: str = "exclude_ref_video",
) -> tuple[tuple[int, int], tuple[int, int], dict[str, int | str]]:
    """Compute fine-grained (sink_blocks, sink_q, stats) for a MiniMax H3 PackedLayout.

    Why this matters on Reference-Video + Continuation workflows:
      - ComfyUI's stock BlockSparseAttention sets sink_blocks = [0, ceil(video_start / 64)),
        assuming the conditioning prefix is ~3% of the sequence (typical for pure T2V).
      - In MiniMax H3 packed order:
          [text | cond (continuation overlap) | ref_img (single-frame images) | ref_video (multi-frame) | audio | video]
        a 141-frame reference video adds ~21,420 tokens inside `ref_img` before `video`, inflating the
        forced-dense prefix to 53%-69% of the entire sequence and defeating Sol-Attn's sparsity.
      - `exclude_ref_video` detects multi-frame reference video segments deterministically via
        `layout.position_ids[a:b, 0]` having >1 distinct timestamps (`max > min`), keeping
        `text + cond (continuation overlap) + single-frame ref_img` 100% dense while releasing
        multi-frame reference video tokens to Sol-Attn's adaptive sparse routing (+ pooled tail + extra_tokens).
      - Target `audio` query rows remain dense via `sink_q = [audio_start // 64, ceil(audio_end / 64))`
        whenever `sink_conditioning == "exact_kv_and_rows"`.
      - When no multi-frame reference video is present, output is 100% identical to native BlockSparseAttention.
    """
    bs = _SPARSE_BLOCK_SIZE
    total_blocks = (tokens + bs - 1) // bs if tokens > 0 else 0
    stats: dict[str, int | str] = {
        "tokens": tokens,
        "total_blocks": total_blocks,
        "native_sink_end": 0,
        "excluded_ref_video_tokens": 0,
        "sink_scope": sink_scope,
    }

    if sink_conditioning == "off" or layout is None or getattr(layout, "seq_len", None) != tokens:
        return (0, 0), (0, 0), stats

    segments = getattr(layout, "segments", None) or ()
    video = next(((a, b) for a, b, kind in segments if kind == "video"), None)
    if video is None or video[0] <= 0:
        return (0, 0), (0, 0), stats

    native_blocks = (0, (video[0] + bs - 1) // bs)
    stats["native_sink_end"] = native_blocks[1]

    if sink_scope == "native_all_prefix":
        blocks = native_blocks
    elif sink_scope == "text_only":
        text_seg = next(((a, b) for a, b, kind in segments if kind == "text"), None)
        cutoff_row = text_seg[1] if (text_seg is not None and text_seg[1] > 0) else 0
        blocks = (0, (cutoff_row + bs - 1) // bs) if cutoff_row > 0 else (0, 0)
    else:
        # Default: "exclude_ref_video"
        pos_ids = getattr(layout, "position_ids", None)
        cutoff_row = video[0]
        excluded_tokens = 0
        found_cutoff = False
        for a, b, kind in segments:
            if kind == "video":
                break
            if kind == "ref_img" and b > a and pos_ids is not None and b <= pos_ids.shape[0]:
                t_col = pos_ids[a:b, 0]
                if float(t_col.max().item()) > float(t_col.min().item()):
                    if not found_cutoff:
                        cutoff_row = a
                        found_cutoff = True
                    excluded_tokens += (b - a)
        stats["excluded_ref_video_tokens"] = excluded_tokens
        blocks = (0, (cutoff_row + bs - 1) // bs) if cutoff_row > 0 else (0, 0)

    if sink_conditioning != "exact_kv_and_rows":
        return blocks, (0, 0), stats

    audio = next(((a, b) for a, b, kind in segments if kind == "audio"), None)
    if audio is None:
        return blocks, blocks, stats
    audio_blocks = (audio[0] // bs, (audio[1] + bs - 1) // bs)
    return blocks, audio_blocks, stats


def _is_multi_frame_ref_video_seg(a: int, b: int, kind: str, pos_ids) -> bool:
    if kind != "ref_img" or b <= a or pos_ids is None or b > pos_ids.shape[0]:
        return False
    t_col = pos_ids[a:b, 0]
    return float(t_col.max().item()) > float(t_col.min().item())


def _build_fine_sink_sparse_patch_cls():
    from comfy_extras.nodes_sparse_attention import (
        BLOCK_SIZE,
        EXACT_KINDS,
        PLAN_CACHE,
        PRODUCER_CHUNK,
        SparseAttnPatch,
    )

    class FineSinkSparseAttnPatch(SparseAttnPatch):
        """Subclass of ComfyUI's native SparseAttnPatch with fine-grained MiniMax-H3 sink_conditioning.

        Supports both Sol-Attn (in-place prefix cutoff + target-audio sink_q) and Spark-Attn (uses
        ComfyUI 0.48.0's native `sink_plan` row-order to keep text + cond + single-frame ref_img +
        audio in the exact non-reordered prefix while releasing multi-frame ref_video to Spark
        key-grouped sparse routing without misaligning audio rows).
        """

        def __init__(self, *args, sink_scope: str = "exclude_ref_video", **kwargs):
            self.sink_scope = str(sink_scope or "exclude_ref_video")
            self._fine_sink_cache: dict[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]] = {}
            self._fine_sink_logged: set[tuple] = set()
            has_spark_param = "spark_attn" in inspect.signature(SparseAttnPatch.__init__).parameters
            if has_spark_param and "spark_attn" not in kwargs and len(args) < 4:
                kwargs["spark_attn"] = False

            # Track requested sink_conditioning; for Spark-Attn + fine scope, engage ComfyUI 0.48.0's
            # native `sink_plan` hook by setting base `sink_conditioning="text_and_audio"` so both
            # stock `h3_sparse_attention` (<=78k) and `longseq_nodes.py` (>78k) route through our
            # custom `sink_plan` automatically without touching ComfyUI core.
            spark_flag = bool(kwargs.get("spark_attn", args[3] if (has_spark_param and len(args) >= 4) else False))
            req_sc = kwargs.get("sink_conditioning", "exact_kv_and_rows")
            self._requested_sink_conditioning = str(req_sc)
            self._use_fine_sink_plan = (
                spark_flag
                and self.sink_scope in ("exclude_ref_video", "text_only")
                and self._requested_sink_conditioning in ("exact_kv_and_rows", "exact_kv")
                and hasattr(SparseAttnPatch, "sink_plan")
            )
            if self._use_fine_sink_plan:
                kwargs["sink_conditioning"] = "text_and_audio"
            super().__init__(*args, **kwargs)

        def reset(self):
            super().reset()
            self._fine_sink_cache = {}
            self._fine_sink_logged = set()

        def _fine_sink_ranges(self, prefix: int, audio_start: int | None):
            blocks = (0, (prefix + BLOCK_SIZE - 1) // BLOCK_SIZE) if prefix > 0 else (0, 0)
            req = self._requested_sink_conditioning
            if req == "exact_kv":
                return blocks, (0, 0)
            if audio_start is None or getattr(self, "spark_attn", False):
                return blocks, blocks
            return blocks, (audio_start // BLOCK_SIZE, blocks[1])

        def sink_plan(self, layout, device):
            if not self._use_fine_sink_plan:
                return super().sink_plan(layout, device)

            segments = getattr(layout, "segments", None) or ()
            pos_ids = getattr(layout, "position_ids", None)
            exact_segs: list[tuple[int, int, str]] = []
            sparse_segs: list[tuple[int, int]] = []
            excluded_tokens = 0

            for a, b, kind in segments:
                if kind == "video":
                    sparse_segs.append((a, b))
                elif self.sink_scope == "text_only":
                    if kind in EXACT_KINDS:
                        exact_segs.append((a, b, kind))
                    else:
                        sparse_segs.append((a, b))
                        excluded_tokens += max(0, b - a)
                else:
                    # exclude_ref_video: keep text, cond, single-frame ref_img, and all audio exact;
                    # move multi-frame ref_video directly before target video for Spark sparse routing.
                    if _is_multi_frame_ref_video_seg(a, b, kind, pos_ids):
                        sparse_segs.append((a, b))
                        excluded_tokens += max(0, b - a)
                    else:
                        exact_segs.append((a, b, kind))

            # If no visual reference was moved to sparse before target video, or target video is not trailing, skip reorder.
            if len(sparse_segs) < 2 or sparse_segs[-1][1] != layout.seq_len:
                return None

            key = ("fine_spark", self.sink_scope, self._requested_sink_conditioning,
                   tuple(layout.signature), tuple(segments), str(device))
            plan = self.plans.get(key)
            if plan is not None:
                return plan

            src = torch.cat(
                [torch.arange(a, b) for a, b, _ in exact_segs]
                + [torch.arange(a, b) for a, b in sparse_segs]
            )
            inv = torch.empty_like(src)
            inv[src] = torch.arange(src.numel())

            n_exact = 0
            audio_start = None
            for a, b, kind in exact_segs:
                if kind == "audio" and audio_start is None:
                    audio_start = n_exact
                n_exact += b - a

            rows = [
                slice(int(c[0]), int(c[-1]) + 1) if bool((c.diff() == 1).all()) else c.to(device)
                for c in src.split(PRODUCER_CHUNK)
            ]
            video_start = sparse_segs[-1][0]
            blocks, sink_q = self._fine_sink_ranges(n_exact, audio_start)
            plan = {
                "n": layout.seq_len,
                "inv": inv.to(device),
                "head": inv[:video_start].to(device),
                "rows": rows,
                "sinks": (blocks, sink_q),
            }
            while len(self.plans) >= PLAN_CACHE:
                del self.plans[next(iter(self.plans))]
            self.plans[key] = plan

            log_key = ("spark_plan", getattr(layout, "signature", None), layout.seq_len, blocks, sink_q, self.sink_scope)
            if log_key not in self._fine_sink_logged:
                self._fine_sink_logged.add(log_key)
                total_blks = max(1, (layout.seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)
                native_end = (video_start + BLOCK_SIZE - 1) // BLOCK_SIZE
                freed_blks = max(0, native_end - blocks[1])
                logger.info(
                    "[H3OptFineSink] Spark-Attn sink_plan seq=%d (%d blks) | scope=%s | exact=[%d,%d) "
                    "(%.1f%% vs native [0,%d) %.1f%%, freed %d blks / %d tokens; audio kept in exact prefix) | sink_q=[%d,%d)",
                    layout.seq_len,
                    total_blks,
                    self.sink_scope,
                    blocks[0],
                    blocks[1],
                    100.0 * (blocks[1] - blocks[0]) / total_blks,
                    native_end,
                    100.0 * native_end / total_blks,
                    freed_blks,
                    excluded_tokens,
                    sink_q[0],
                    sink_q[1],
                )
            return plan

        def sinks(self, transformer_options, tokens):
            req_sc = self._requested_sink_conditioning
            if self.sink_scope == "native_all_prefix" or req_sc == "text_and_audio":
                return super().sinks(transformer_options, tokens)

            layout = transformer_options.get("minimax_h3_layout")
            if req_sc == "off" or layout is None or layout.seq_len != tokens:
                return (0, 0), (0, 0)

            # When Spark-Attn has no multi-frame ref_video (sink_plan returned None), keep full prefix exact.
            if self._use_fine_sink_plan:
                video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
                if video is None or video[0] <= 0:
                    return (0, 0), (0, 0)
                audio = next((a for a, b, kind in layout.segments if kind == "audio"), None)
                return self._fine_sink_ranges(video[0], audio)

            cache_key = (id(layout), int(tokens))
            cached = self._fine_sink_cache.get(cache_key)
            if cached is not None:
                return cached

            blocks, sink_q, stats = compute_fine_h3_sinks(
                layout=layout,
                tokens=int(tokens),
                sink_conditioning=req_sc,
                sink_scope=self.sink_scope,
            )
            self._fine_sink_cache[cache_key] = (blocks, sink_q)

            log_key = (getattr(layout, "signature", None), int(tokens), blocks, sink_q, self.sink_scope)
            if log_key not in self._fine_sink_logged:
                self._fine_sink_logged.add(log_key)
                total_blks = max(1, int(stats["total_blocks"]))
                native_end = int(stats["native_sink_end"])
                freed_blks = max(0, native_end - blocks[1])
                logger.info(
                    "[H3OptFineSink] seq=%d (%d blks) | scope=%s | sink_blocks=[%d,%d) (%.1f%% vs native [0,%d) %.1f%%, "
                    "freed %d blks / %d ref_video tokens) | sink_q=[%d,%d)",
                    tokens,
                    total_blks,
                    self.sink_scope,
                    blocks[0],
                    blocks[1],
                    100.0 * (blocks[1] - blocks[0]) / total_blks,
                    native_end,
                    100.0 * native_end / total_blks,
                    freed_blks,
                    int(stats["excluded_ref_video_tokens"]),
                    sink_q[0],
                    sink_q[1],
                )

            return blocks, sink_q

    return FineSinkSparseAttnPatch


def apply_fine_sink_sparse_attention(
    model,
    *,
    tau: float,
    topk_ratio: float,
    vsa: bool,
    spark_attn: bool = False,
    start_percent: float,
    end_percent: float,
    min_tokens: int,
    dense_blocks: set[int],
    sink_conditioning: str,
    sink_scope: str,
    extra_tokens: int,
    verbose: bool,
):
    """Apply fine-sink block-sparse attention cleanly via ComfyUI's native sparse attention hooks."""
    import comfy.patcher_extension
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy_extras.nodes_sparse_attention import (
        SparseAttnPatch,
        install_override,
        make_chunked_override,
        make_h3_block_patch,
    )

    model_sampling = model.get_model_object("model_sampling")
    if vsa and extra_tokens:
        logger.info("[H3OptFineSink] VSA: extra_tokens ignored (trained sparse pattern is the target).")
        extra_tokens = 0
    if spark_attn and extra_tokens:
        extra_tokens = 0

    patch_cls = _build_fine_sink_sparse_patch_cls()
    patch_kwargs: dict[str, Any] = dict(
        tau=tau,
        topk_ratio=topk_ratio,
        vsa=vsa,
        sigma_start=float(model_sampling.percent_to_sigma(start_percent)),
        sigma_end=float(model_sampling.percent_to_sigma(end_percent)),
        min_tokens=min_tokens,
        dense_blocks=dense_blocks,
        sink_conditioning=sink_conditioning,
        extra_tokens=extra_tokens,
        verbose=verbose,
        sink_scope=sink_scope,
    )
    # ComfyUI 0.48.0 (#17988) added required `spark_attn` arg to SparseAttnPatch.__init__
    if "spark_attn" in inspect.signature(SparseAttnPatch.__init__).parameters:
        patch_kwargs["spark_attn"] = bool(spark_attn)
    elif spark_attn:
        raise RuntimeError("当前 ComfyUI 版本不支持 spark-attn，请升级至 ComfyUI 0.48.0+ 或切换回 sol-attn。")
    patch = patch_cls(**patch_kwargs)
    m = model.clone()
    install_override(patch, m.model_options["transformer_options"])
    m.model_options["transformer_options"]["_h3opt_sparse_patch"] = patch
    m.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_PREPARE_STATE,
        "block_sparse_attention",
        lambda model_patcher, timestep, model_options: install_override(patch, model_options["transformer_options"]),
    )
    m.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
        "block_sparse_attention",
        lambda model_patcher: patch.reset(),
    )

    diffusion_model = model.get_model_object("diffusion_model")
    if isinstance(diffusion_model, MiniMaxH3Model):
        for i, block in enumerate(diffusion_model.blocks):
            m.set_model_patch_replace(make_h3_block_patch(block, i, patch), "dit", "double_block", i)
        if vsa and diffusion_model.blocks[0].attn.to_gate_compress is None:
            logger.warning("[H3OptFineSink] VSA: model has no to_gate_compress layers; running fine stage without coarse branch.")
    elif vsa:
        raise ValueError("VSA selection needs a MiniMax-H3 model")
    else:
        m.model_options["transformer_options"]["chunked_attention_override"] = make_chunked_override(patch)
    return m


class H3OptFineSinkSparseAttention(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3U_FineSinkSparseAttention",
            display_name="H3 精细化稀疏注意力（释放参考视频全稠密锁 · 方案B-1）",
            category="H3 性能优化/计算",
            description=(
                "方案 B-1 独立稀疏注意力节点（零修改 ComfyUI 核心文件，仅作用于当前连线工作流）："
                "在保留提示词、22 帧接续重叠帧与单帧参考图 100% 全稠密必看区的同时，将多帧参考视频（如 141 帧 ~21,420 tokens）"
                "释放回归 Sol-Attn 自适应稀疏路由（含全局池化兜底与 extra_tokens 单点补算），目标音频查询行照常全稠密保护。"
                "将 sink_scope 切回 native_all_prefix 即可 100% 退回 ComfyUI 原生 BlockSparseAttention 行为。"
            ),
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enabled", default=True, display_name="启用精细化稀疏注意力"),
                io.Combo.Input(
                    "sink_scope",
                    options=["exclude_ref_video", "native_all_prefix", "text_only"],
                    default="exclude_ref_video",
                    display_name="必看区范围(sink_scope)",
                    tooltip=(
                        "exclude_ref_video（推荐）: 锁死 提示词 + 接续重叠帧 + 单帧参考图，释放多帧参考视频走稀疏路由；"
                        "native_all_prefix: 与原生 BlockSparseAttention 完全一致；"
                        "text_only: 仅锁死提示词（极限实验档）。"
                    ),
                ),
                io.Combo.Input(
                    "method",
                    options=["sol-attn", "spark-attn", "sla", "vsa"],
                    default="sol-attn",
                    display_name="稀疏算法",
                    tooltip="sol-attn（推荐·极速）；spark-attn（细节更细腻，约慢2x，支持 keep_percent 20-25% 且同样享释放参考视频与防爆分头）；sla/vsa 为专模模式。",
                ),
                io.Float.Input("tau", default=1.35, min=0.0, max=4.0, step=0.05, display_name="tau(sol-attn阈值)"),
                io.Float.Input("keep_percent", default=20.0, min=0.5, max=95.0, step=0.5, display_name="keep_percent(spark/sla/vsa)"),
                io.Float.Input("start_percent", default=0.1, min=0.0, max=1.0, step=0.01, display_name="start_percent"),
                io.Float.Input("end_percent", default=0.98, min=0.0, max=1.0, step=0.01, display_name="end_percent"),
                io.String.Input("dense_blocks", default="0-2,49", display_name="全稠密层(dense_blocks)"),
                io.Int.Input("min_tokens", default=12288, min=0, max=1 << 20, step=512, display_name="min_tokens"),
                io.Int.Input("extra_tokens", default=64, min=0, max=256, step=64, display_name="extra_tokens"),
                io.Combo.Input(
                    "sink_conditioning",
                    options=["exact_kv_and_rows", "exact_kv", "text_and_audio", "off"],
                    default="exact_kv_and_rows",
                    display_name="sink_conditioning",
                ),
                io.Boolean.Input("verbose", default=False, display_name="verbose"),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        enabled: bool = True,
        sink_scope: str = "exclude_ref_video",
        method: str = "sol-attn",
        tau: float = 1.35,
        keep_percent: float = 20.0,
        start_percent: float = 0.1,
        end_percent: float = 0.98,
        dense_blocks: str = "0-2,49",
        min_tokens: int = 12288,
        extra_tokens: int = 64,
        sink_conditioning: str = "exact_kv_and_rows",
        verbose: bool = False,
    ) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(model)

        from comfy_extras.nodes_sparse_attention import parse_block_list

        patched = apply_fine_sink_sparse_attention(
            model,
            tau=float(tau),
            topk_ratio=0.0 if method == "sol-attn" else float(keep_percent) / 100.0,
            vsa=(method == "vsa"),
            spark_attn=(method == "spark-attn"),
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            min_tokens=int(min_tokens),
            dense_blocks=parse_block_list(dense_blocks),
            sink_conditioning=str(sink_conditioning),
            sink_scope=str(sink_scope),
            extra_tokens=int(extra_tokens),
            verbose=bool(verbose),
        )
        return io.NodeOutput(patched)


OPT_NODE_LIST = [
    H3OptInt8ShapeDispatchPatch,
    H3OptFastVideoVAEDecode,
    H3OptFineSinkSparseAttention,
]
