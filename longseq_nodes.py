r"""Long-sequence (15s+ / 100k+ tokens) lossless low-VRAM attention & FinalLayer node for MiniMax H3.

Designed as an opt-in, 100% switchable node (`H3U_LongSeqHeadChunkPatch`):
  - When `enabled=False` (default) or bypassed: returns `model` untouched (zero patches, zero overhead).
  - When `enabled=True` and `auto_threshold_enabled=True` (default): only engages when `seq_len > min_tokens`
    (default 78,000), leaving Pass 1 (~53k) and standard 5-6s clips (<=75k) on the untouched fast path while
    automatically protecting Pass 2 (15s @ 704x1280 = 104,103 tokens) from 8 GB VRAM OOM.
  - When `enabled=True` and `auto_threshold_enabled=False`: engages unconditionally at any sequence length.

Why 8 GB GPUs OOM at ~104k tokens without this patch:
  1. Dense blocks (e.g. `dense_blocks="0-2,49"` and dense steps): even with `MiniMaxLowVRAMAttention`,
     full `[S, 21504]` bf16 QKV (4.17 GiB) is materialized before head-chunking, plus `x` (1.04 GiB) +
     `h` (1.04 GiB) + `out` (1.39 GiB) -> >7.35 GiB peak.
  2. Sparse blocks (`sol_attn_chunked`, `H=56, token_aug=64`): workspace alone is 3.43 GiB, plus unfreed
     `h` (1.04 GiB) + `x` (1.04 GiB) + `out` (1.39 GiB) -> ~7.40 GiB peak.

How this patch solves both walls losslessly (~3.6-4.1 GiB peak at 104k tokens):
  1. On-the-fly chunked `norm1 + _mod_scale_shift`: eliminates the full 1.04 GiB `h` buffer entirely.
  2. Head-grouped `qkv_proj` weight row slicing (zero extra GEMM FLOPs; supports `TensorWiseINT8Layout`,
     plain BF16/FP16, runtime LoRA via `CastBiasWeightContext`, and exotic quant fallback):
       - Dense blocks: projects `dense_head_chunks` groups (default 8 -> 7 heads = 0.52 GiB QKV) and runs
         the exact active dense backend (KJNodes SM89 `_sageattn_int8_fp8_nhd` or `optimized_attention`).
       - Sparse blocks: runs `sol_attn_chunked` per `sparse_head_chunks` group (default 4 -> 14 heads =
         0.86 GiB workspace), preserving `extra_tokens=64` and `H3U_FineSinkSparseAttention`'s `sink_scope`.
  3. Optional `FinalLayer` token chunking (`chunk_final_layer=True`): bounds FP32 modulation scratch to ~170 MiB.
"""
from __future__ import annotations

from .tiles import active, Stripes
import contextlib
import dataclasses
import logging
import sys
import types
from typing import Any

import torch
import torch.nn.functional as F
from comfy_api.latest import io

logger = logging.getLogger("H3OptCache")

_DEFAULT_TOKEN_CHUNK = 4096
_DEFAULT_OUT_PROJ_TOKEN_CHUNK = 2048
_DEFAULT_FFN_TOKEN_CHUNK = 2560
_FINAL_LAYER_TOKEN_CHUNK = 8192


def _split_head_ranges(total_heads: int, num_chunks: int) -> list[tuple[int, int]]:
    """Split [0, total_heads) into `num_chunks` balanced contiguous [hs, he) ranges."""
    n = max(1, min(int(num_chunks), int(total_heads)))
    base = total_heads // n
    rem = total_heads % n
    ranges: list[tuple[int, int]] = []
    hs = 0
    for i in range(n):
        sz = base + (1 if i < rem else 0)
        ranges.append((hs, hs + sz))
        hs += sz
    return ranges


def _mod_scale_shift_chunk(
    x_chunk: torch.Tensor,
    norm_module,
    start: int,
    end: int,
    shift: torch.Tensor,
    scale: torch.Tensor,
    mod_segments,
) -> torch.Tensor:
    """Bit-identical equivalent of `_mod_scale_shift(norm(x), shift, scale, mod_segments)[start:end]`."""
    from comfy.ldm.minimax.model import _mod_row

    h_chunk = norm_module(x_chunk)
    for a, b, row in mod_segments:
        ov_a = a if a > start else start
        ov_b = b if b < end else end
        if ov_a >= ov_b:
            continue
        la = ov_a - start
        lb = ov_b - start
        if isinstance(row, torch.Tensor):
            sub_row = row[ov_a - a : ov_b - a]
        else:
            sub_row = row
        h_chunk[la:lb].mul_(1.0 + _mod_row(scale, sub_row, h_chunk.dtype)).add_(
            _mod_row(shift, sub_row, h_chunk.dtype)
        )
    return h_chunk


def _mod_gate_slice(
    x: torch.Tensor,
    start: int,
    end: int,
    gate: torch.Tensor,
    other_chunk: torch.Tensor,
    mod_segments,
) -> None:
    """Bit-identical slice equivalent of `_mod_gate(x, gate, other, mod_segments)` on rows [start:end)."""
    from comfy.ldm.minimax.model import _mod_row

    for a, b, row in mod_segments:
        ov_a = a if a > start else start
        ov_b = b if b < end else end
        if ov_a >= ov_b:
            continue
        la = ov_a - start
        lb = ov_b - start
        if isinstance(row, torch.Tensor):
            sub_row = row[ov_a - a : ov_b - a]
        else:
            sub_row = row
        x[ov_a:ov_b].addcmul_(other_chunk[la:lb], _mod_row(gate, sub_row, x.dtype))


def _run_streaming_inplace_out_proj(
    block,
    x: torch.Tensor,
    attn_raw_out: torch.Tensor,
    gate_msa: torch.Tensor,
    mod_segments,
    token_chunk: int = _DEFAULT_OUT_PROJ_TOKEN_CHUNK,
) -> torch.Tensor:
    """Bit-identical streaming in-place `out_proj` + gated residual add: eliminates full `attn_out` buffer.

    Resolves `attn.out_proj` weight ONCE per block (zero per-chunk CastBiasWeightContext overhead;
    works with DynamicVRAM, INT8 ConvRot, and runtime LoRA) and locks `out_proj` (K=7168, N=5376)
    into RTX 4060's CUTLASS sweet spot (M <= 2048). Saves 1.04 GiB @ 104k / 1.36 GiB @ 136k.
    """
    s = int(x.shape[0])
    if s <= 0:
        return x
    step = max(256, int(token_chunk))
    out_proj = block.attn.out_proj

    with _resolve_linear_weight_context(out_proj, attn_raw_out[:1]) as (w, b, pre_scale):
        for start in range(0, s, step):
            end = min(start + step, s)
            o_c = attn_raw_out[start:end]
            if pre_scale is not None:
                o_c = o_c * pre_scale
            y_c = F.linear(o_c, w, b)
            _mod_gate_slice(x, start, end, gate_msa, y_c, mod_segments)
            del y_c
    return x


def _run_streaming_inplace_ffn(
    block,
    x: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    gate_mlp: torch.Tensor,
    mod_segments,
    token_chunk: int = _DEFAULT_FFN_TOKEN_CHUNK,
    fuse_tail: bool = False,
) -> torch.Tensor:
    """Bit-identical streaming in-place FFN: eliminates full `h` and `mlp_out` buffers (saves 2*x VRAM).

    Resolves `fc1`/`fc2` weights ONCE per block (zero per-chunk CastBiasWeightContext overhead), keeps
    ComfyUI's fused INT8 SwiGLU (`comfy.ops.linear_input_act_`), and locks `fc2` (K=14336, N=5376) into
    RTX 4060's CUTLASS sweet spot (M <= 2560).
    """
    import comfy.ops

    s = int(x.shape[0])
    step = max(256, int(token_chunk))
    mlp = block.mlp
    fc1 = mlp.fc1
    fc2 = mlp.fc2

    with _resolve_linear_weight_context(fc1, x[:1]) as (w1, b1, pre1):
        with _resolve_linear_weight_context(fc2, x[:1]) as (w2, b2, pre2):
            if fuse_tail and pre1 is None and pre2 is None:
                from .fusions import affine
                tail=mod_segments[-1][0]
                use_affine=active.get().compute_plan.affine
                scale,shift,gain=(v[0].to(x.dtype) for v in (scale_mlp,shift_mlp,gate_mlp))
            else:
                tail=s
            for start in range(0, s, step):
                end = min(start + step, s)
                if start>=tail and end-start==step:
                    if use_affine:
                        h=affine(block.norm2(x[start:end]),scale,shift)
                    else:
                        h=_mod_scale_shift_chunk(x[start:end],block.norm2,start,end,shift_mlp,scale_mlp,mod_segments)
                    up=F.linear(h,w1,b1)
                    del h
                    y=comfy.ops.linear_input_act_(up,w2,b2,"swiglu",residual=x[start:end],residual_scale=gain)
                    x[start:end].copy_(y)
                    del up,y
                    continue
                h_c = _mod_scale_shift_chunk(
                    x[start:end], block.norm2, start, end, shift_mlp, scale_mlp, mod_segments
                )
                if pre1 is not None:
                    h_c = h_c * pre1
                fc1_out = F.linear(h_c, w1, b1)
                del h_c
                if pre2 is not None:
                    a1, a2 = fc1_out.chunk(2, dim=-1)
                    act_out = (F.silu(a1) * a2) * pre2
                    del fc1_out, a1, a2
                    mlp_c = F.linear(act_out, w2, b2)
                    del act_out
                else:
                    mlp_c = comfy.ops.linear_input_act_(fc1_out, w2, b2, "swiglu")
                    del fc1_out
                _mod_gate_slice(x, start, end, gate_mlp, mlp_c, mod_segments)
                del mlp_c
    return x


@contextlib.contextmanager
def _resolve_linear_weight_context(linear_mod, sample_x: torch.Tensor):
    """Resolve `(weight, bias, pre_quant_scale)` following ComfyUI `MixedPrecisionOp.Linear` semantics exactly.

    Preserves:
      - DynamicVRAM (`aimdo`) staging & uncast on exit
      - Native INT8 `QuantizedTensor` fast path (`weight_only_quant` for `int8_tensorwise`)
      - Runtime LoRA patches (`weight_function` / `bias_function`)
      - Plain `nn.Linear` modules (for unit tests or non-cast layers)
    """
    pre_quant_scale = getattr(linear_mod, "pre_quant_scale", None)
    if pre_quant_scale is not None:
        import comfy.model_management as mm

        pre_quant_scale = mm.cast_to_device(pre_quant_scale, sample_x.device, sample_x.dtype)

    if not hasattr(linear_mod, "comfy_cast_weights") and not hasattr(linear_mod, "layout_type"):
        yield linear_mod.weight, getattr(linear_mod, "bias", None), pre_quant_scale
        return

    import comfy.ops
    import comfy.quant_ops as qo
    from comfy.quant_ops import QuantizedTensor

    dtype = sample_x.dtype
    device = sample_x.device

    use_quantized = (
        getattr(linear_mod, "layout_type", None) is not None
        and not getattr(linear_mod, "_full_precision_mm", False)
        and not getattr(linear_mod, "comfy_force_cast_weights", False)
        and len(getattr(linear_mod, "weight_function", ())) == 0
        and len(getattr(linear_mod, "bias_function", ())) == 0
    )
    quant_format = getattr(linear_mod, "quant_format", None)
    quantize_input = qo.QUANT_ALGOS.get(quant_format, {}).get("quantize_input", True)
    raw_weight = getattr(linear_mod, "weight", None)
    weight_only_quant = use_quantized and (not quantize_input) and isinstance(raw_weight, QuantizedTensor)

    if weight_only_quant:
        with comfy.ops.CastBiasWeightContext(
            linear_mod,
            input=None,
            dtype=raw_weight.dtype,
            device=device,
            bias_dtype=dtype,
            offloadable=True,
            compute_dtype=dtype,
            want_requant=True,
        ) as (weight, bias):
            weight = weight.to(dtype=dtype)
            yield weight, bias, pre_quant_scale
        return

    with comfy.ops.CastBiasWeightContext(
        linear_mod,
        sample_x,
        offloadable=True,
        compute_dtype=dtype,
        want_requant=False,
    ) as (weight, bias):
        if getattr(linear_mod, "_full_precision_mm", False) and isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        yield weight, bias, pre_quant_scale


def _slice_qkv_head_group_weight(
    weight,
    bias: torch.Tensor | None,
    inner: int,
    hs: int,
    he: int,
    head_dim: int,
):
    """Build fused `[3 * (he - hs) * head_dim, hidden]` QKV weight/bias for heads `[hs, he)`.

    Row-independent across output channels: exact for `TensorWiseINT8Layout` (including per-channel
    scales & ConvRot along K) and plain float tensors; dequantizes cleanly for exotic quantized layouts.
    """
    q0, q1 = hs * head_dim, he * head_dim
    k0, k1 = inner + q0, inner + q1
    v0, v1 = 2 * inner + q0, 2 * inner + q1

    sub_bias = None
    if bias is not None:
        sub_bias = torch.cat((bias[q0:q1], bias[k0:k1], bias[v0:v1]), dim=0)

    try:
        from comfy_kitchen.tensor.base import QuantizedTensor
    except Exception:
        QuantizedTensor = None

    if QuantizedTensor is not None and isinstance(weight, QuantizedTensor):
        params = weight._params
        if (
            weight._layout_cls == "TensorWiseINT8Layout"
            and not getattr(params, "tiled", False)
            and not getattr(params, "transposed", False)
        ):
            qdata = weight._qdata
            sub_qdata = torch.cat((qdata[q0:q1], qdata[k0:k1], qdata[v0:v1]), dim=0)
            scale = params.scale
            if isinstance(scale, torch.Tensor) and scale.ndim >= 1 and scale.shape[0] == 3 * inner:
                sub_scale = torch.cat((scale[q0:q1], scale[k0:k1], scale[v0:v1]), dim=0)
            else:
                sub_scale = scale
            sub_params = dataclasses.replace(params, scale=sub_scale, orig_shape=tuple(sub_qdata.shape))
            return QuantizedTensor(sub_qdata, weight._layout_cls, sub_params), sub_bias

        # Safe fallback for non-INT8 exotic quantized layouts (e.g. FP8 / NVFP4 / W4A4 / tiled)
        w_dense = weight.dequantize()
        sub_w = torch.cat((w_dense[q0:q1], w_dense[k0:k1], w_dense[v0:v1]), dim=0)
        del w_dense
        return sub_w, sub_bias

    sub_w = torch.cat((weight[q0:q1], weight[k0:k1], weight[v0:v1]), dim=0)
    return sub_w, sub_bias


def _detect_kj_sageattn_helper(attn):
    """If `attn.forward` is KJNodes' `minimax_sageattn_forward`, return its `_sageattn_int8_fp8_nhd`."""
    fwd = getattr(attn, "forward", None)
    fn = getattr(fwd, "__func__", fwd)
    if fn is None or getattr(fn, "__name__", "") != "minimax_sageattn_forward":
        return None
    mod = sys.modules.get(getattr(fn, "__module__", ""))
    if mod is None:
        return None
    return getattr(mod, "_sageattn_int8_fp8_nhd", None)


def _can_use_ck_int8_prequant(attn, transformer_options: dict | None, device: torch.device, dtype: torch.dtype) -> bool:
    """Return True iff dense attention strictly resolves to ComfyUI's `attention_comfy_kitchen_int8`.

    Unwraps only ComfyUI's known transparent `nodes_sparse_attention.make_attention_override` wrapper
    (which strips `.container_function` when layered over `ModelAttentionBackend`), so we can reclaim
    `prequantize_int8_attention` early BF16 Q/K/V release without EVER bypassing third-party hooks or
    non-Comfy-Kitchen backends (PyTorch / Sage / Flash / custom overrides).
    """
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        import comfy_kitchen
        import comfy.ldm.modules.attention as attn_mod
    except Exception:
        return False

    if not (
        hasattr(comfy_kitchen, "prequantize_int8_attention")
        and hasattr(comfy_kitchen, "int8_attention_from_prequantized")
        and comfy_kitchen.int8_attention_is_available(device)
    ):
        return False

    ck_fn = getattr(attn_mod, "attention_comfy_kitchen_int8", None)
    ck_container_fn = getattr(attn_mod, "_attention_comfy_kitchen_int8_containers", None)
    if ck_fn is None or ck_container_fn is None:
        return False

    override = (transformer_options or {}).get("optimized_attention_override")
    for _ in range(8):
        if override is None:
            break
        if getattr(override, "container_function", None) is ck_container_fn:
            return True
        # Safely unwrap ONLY ComfyUI's own SparseAttnPatch transparent wrapper
        if (
            getattr(override, "__name__", "") == "override"
            and getattr(override, "__module__", "") == "comfy_extras.nodes_sparse_attention"
        ):
            code = getattr(override, "__code__", None)
            closure = getattr(override, "__closure__", None)
            if code is None or closure is None or "previous" not in code.co_freevars:
                return False
            prev_idx = code.co_freevars.index("previous")
            try:
                override = closure[prev_idx].cell_contents
            except ValueError:
                return False
            continue
        # Any unknown / custom attention override -> never bypass
        return False
    else:
        return False

    pref = getattr(attn, "comfy_attention", None)
    pref_fn = getattr(pref, "function", None) if pref is not None else None
    if pref_fn is not None:
        return pref_fn is ck_fn
    return getattr(attn_mod, "optimized_attention", None) is ck_fn


def _find_sparse_patch(transformer_options: dict, existing_dit_patches: dict):
    """Locate the active `SparseAttnPatch` (either from `H3U_FineSinkSparseAttention` or stock `BlockSparseAttention`)."""
    patch = transformer_options.get("_h3opt_sparse_patch")
    if patch is not None:
        return patch
    if not existing_dit_patches:
        return None
    try:
        from comfy_extras.nodes_sparse_attention import SparseAttnPatch
    except Exception:
        return None
    for key, fn in existing_dit_patches.items():
        if not (isinstance(key, tuple) and len(key) == 2 and key[0] == "double_block"):
            continue
        closure = getattr(fn, "__closure__", None) or ()
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, SparseAttnPatch):
                return val
    return None


def _run_head_chunked_dense_attention(
    block,
    x: torch.Tensor,
    shift_msa: torch.Tensor,
    scale_msa: torch.Tensor,
    mod_segments,
    rope_freqs: torch.Tensor | None,
    transformer_options: dict,
    head_chunks: int,
    token_chunk: int,
    apply_out_proj: bool = True,
) -> torch.Tensor:
    """Exact dense attention with streaming chunked norm1 + head-grouped QKV projection (never builds 4.17 GiB QKV)."""
    import comfy.model_management as mm
    import comfy.quant_ops
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    attn = block.attn
    s = x.shape[0]
    heads = attn.heads
    head_dim = attn.head_dim
    inner = heads * head_dim
    device = x.device
    dtype = x.dtype

    sage_fn = _detect_kj_sageattn_helper(attn)
    use_ck_prequant = (sage_fn is None) and _can_use_ck_int8_prequant(attn, transformer_options, device, dtype)
    qw = mm.cast_to(attn.q_norm.weight, device=device) if rope_freqs is not None else None
    kw = mm.cast_to(attn.k_norm.weight, device=device) if rope_freqs is not None else None
    rot = rope_freqs.shape[-3] * 2 if rope_freqs is not None else 0

    stripes = getattr(active.get(), "stripes", None) if not apply_out_proj else None
    if stripes:
        out = stripes(s, x)
    else:
        out = torch.empty((s, inner), dtype=dtype, device=device)
        out_nhd = out.view(1, s, heads, head_dim)
    head_ranges = _split_head_ranges(heads, head_chunks)

    with _resolve_linear_weight_context(attn.qkv_proj, x[:1]) as (w_full, b_full, pre_quant_scale):
        for hs, he in head_ranges:
            g_heads = he - hs
            g_dim = g_heads * head_dim
            w_g, b_g = _slice_qkv_head_group_weight(w_full, b_full, inner, hs, he, head_dim)

            q_g = torch.empty((1, s, g_heads, head_dim), dtype=dtype, device=device)
            k_g = torch.empty((1, s, g_heads, head_dim), dtype=dtype, device=device)
            v_g = torch.empty((1, s, g_heads, head_dim), dtype=dtype, device=device)

            for start in range(0, s, token_chunk):
                end = min(start + token_chunk, s)
                h_chunk = _mod_scale_shift_chunk(
                    x[start:end], block.norm1, start, end, shift_msa, scale_msa, mod_segments
                )
                if pre_quant_scale is not None:
                    h_chunk = h_chunk * pre_quant_scale
                qkv_c = F.linear(h_chunk, w_g, b_g)
                del h_chunk
                qc, kc, vc = qkv_c.split(g_dim, dim=-1)
                q_g[0, start:end] = qc.view(end - start, g_heads, head_dim)
                k_g[0, start:end] = kc.view(end - start, g_heads, head_dim)
                v_g[0, start:end] = vc.view(end - start, g_heads, head_dim)
                del qkv_c, qc, kc, vc

            del w_g, b_g

            if rope_freqs is not None:
                if mm.in_training:
                    q_g, k_g = comfy.quant_ops.ck.rms_rope_split_half(
                        q_g, k_g, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot
                    )
                else:
                    comfy.quant_ops.ck.rms_rope_split_half_(
                        q_g, k_g, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot
                    )
            else:
                q_g = attn.q_norm(q_g)
                k_g = attn.k_norm(k_g)

            if sage_fn is not None:
                qkv_list = [q_g, k_g, v_g]
                del q_g, k_g, v_g
                o_g = sage_fn(qkv_list, dtype)
                if stripes:
                    out.save(hs, he, o_g)
                else:
                    out_nhd[:, :, hs:he] = o_g
                del o_g
            elif use_ck_prequant:
                import comfy_kitchen

                pq = comfy_kitchen.prequantize_int8_attention(
                    q_g.transpose(1, 2),
                    k_g.transpose(1, 2),
                    v_g.transpose(1, 2),
                )
                del q_g, k_g, v_g
                o_g = comfy_kitchen.int8_attention_from_prequantized(pq)
                del pq
                if stripes:
                    out.save(hs, he, o_g.transpose(1, 2))
                else:
                    out_nhd[:, :, hs:he] = o_g.transpose(1, 2)
                del o_g
            else:
                qh = AttentionTensorContainer(q_g.transpose(1, 2))
                kh = AttentionTensorContainer(k_g.transpose(1, 2))
                vh = AttentionTensorContainer(v_g.transpose(1, 2))
                del q_g, k_g, v_g
                o_g = optimized_attention(
                    qh,
                    kh,
                    vh,
                    g_heads,
                    preferred_attention=getattr(attn, "comfy_attention", None),
                    mask=None,
                    skip_reshape=True,
                    transformer_options=transformer_options,
                )
                del qh, kh, vh
                if stripes:
                    out.save(hs, he, o_g.squeeze(0))
                else:
                    out[:, hs * head_dim : he * head_dim] = o_g.squeeze(0)
                del o_g

    return attn.out_proj(out) if apply_out_proj else out


def _run_head_chunked_sparse_attention(
    block,
    x: torch.Tensor,
    shift_msa: torch.Tensor,
    scale_msa: torch.Tensor,
    mod_segments,
    rope_freqs: torch.Tensor,
    transformer_options: dict,
    sparse_patch,
    block_index: int,
    head_chunks: int,
    token_chunk: int,
    apply_out_proj: bool = True,
) -> torch.Tensor:
    """Head-grouped `sol_attn_chunked` with streaming norm1 (keeps `extra_tokens=64` & `sink_scope` 100% intact)."""
    import comfy.model_management as mm
    import comfy.model_prefetch

    attn = block.attn
    n_tokens = x.shape[0]
    heads = attn.heads
    head_dim = attn.head_dim
    inner = heads * head_dim
    device = x.device
    dtype = x.dtype

    # sol_attn_chunked requires 64-aligned chunk boundaries
    chunk_step = max(64, (int(token_chunk) // 64) * 64)

    qw = mm.cast_to(attn.q_norm.weight, device=device)
    kw = mm.cast_to(attn.k_norm.weight, device=device)

    extra_base: dict[str, Any] = {}
    plan = None
    plan_src_rows = None
    gate_mod = None
    n = n_tokens
    freqs = rope_freqs
    layout = transformer_options.get("minimax_h3_layout")
    # ComfyUI 0.48.0 (#18317) renamed `vsa_rope_freqs` -> `plan_rope_freqs` and added `sink_plan` / `spark_attn`
    rope_plan_fn = getattr(sparse_patch, "plan_rope_freqs", None) or getattr(sparse_patch, "vsa_rope_freqs", None)
    if sparse_patch.vsa:
        with comfy.model_prefetch.pause_malloc_graph():
            plan = sparse_patch.vsa_plan(layout, device)
            n = plan["n"]
            freqs = rope_plan_fn(rope_freqs, plan)
        sink = sink_q = (0, plan["n_prefix"])
        extra_base = {"tail": False, "block_len": plan["block_len"]}
        gate_mod = attn.to_gate_compress
    else:
        if (
            getattr(sparse_patch, "sink_conditioning", None) == "text_and_audio"
            and hasattr(sparse_patch, "sink_plan")
            and layout is not None
            and layout.seq_len == n_tokens
        ):
            with comfy.model_prefetch.pause_malloc_graph():
                plan = sparse_patch.sink_plan(layout, device)
                if plan is not None:
                    freqs = rope_plan_fn(rope_freqs, plan)
                    plan_src_rows = torch.cat(
                        [
                            torch.arange(r.start, r.stop, device=device, dtype=torch.int64)
                            if isinstance(r, slice)
                            else r.to(device=device, dtype=torch.int64)
                            for r in plan["rows"]
                        ]
                    )
        sink, sink_q = plan["sinks"] if plan is not None else sparse_patch.sinks(transformer_options, n_tokens)
        if getattr(sparse_patch, "spark_attn", False):
            kof = int(sink[1]) * 64
            if 0 <= kof < n:
                extra_base["key_order_from"] = kof

    uuids = tuple(transformer_options.get("uuids", ()))
    head_ranges = _split_head_ranges(heads, head_chunks)
    stripes = getattr(active.get(), "stripes", None) if not apply_out_proj else None
    if stripes:
        out = stripes(n, x)
    else:
        out = torch.empty((n, inner), dtype=dtype, device=device)
        out_nhd = out.view(1, n, heads, head_dim)

    with _resolve_linear_weight_context(attn.qkv_proj, x[:1]) as (w_full, b_full, pre_quant_scale):
        gate_ctx = (
            _resolve_linear_weight_context(gate_mod, x[:1])
            if gate_mod is not None
            else contextlib.nullcontext((None, None, None))
        )
        with gate_ctx as (gw_full, gb_full, g_pre_scale):
            for g_idx, (hs, he) in enumerate(head_ranges):
                g_heads = he - hs
                w_g, b_g = _slice_qkv_head_group_weight(w_full, b_full, inner, hs, he, head_dim)

                extra = dict(extra_base)
                gw_g = gb_g = None
                if gate_mod is not None and gw_full is not None:
                    q0, q1 = hs * head_dim, he * head_dim
                    extra["coarse_gate"] = x.new_empty(n, g_heads * head_dim).view(1, n, g_heads, head_dim)
                    try:
                        from comfy_kitchen.tensor.base import QuantizedTensor
                    except Exception:
                        QuantizedTensor = None
                    if QuantizedTensor is not None and isinstance(gw_full, QuantizedTensor):
                        gp = gw_full._params
                        if (
                            gw_full._layout_cls == "TensorWiseINT8Layout"
                            and not getattr(gp, "tiled", False)
                            and not getattr(gp, "transposed", False)
                        ):
                            g_scale = (
                                gp.scale[q0:q1]
                                if isinstance(gp.scale, torch.Tensor) and gp.scale.ndim >= 1 and gp.scale.shape[0] == inner
                                else gp.scale
                            )
                            gw_g = QuantizedTensor(
                                gw_full._qdata[q0:q1],
                                gw_full._layout_cls,
                                dataclasses.replace(gp, scale=g_scale, orig_shape=tuple(gw_full._qdata[q0:q1].shape)),
                            )
                        else:
                            gw_g = gw_full.dequantize()[q0:q1]
                    else:
                        gw_g = gw_full[q0:q1]
                    gb_g = gb_full[q0:q1] if gb_full is not None else None

                def make_chunks(_w_g=w_g, _b_g=b_g, _gw_g=gw_g, _gb_g=gb_g, _extra=extra, _g_heads=g_heads):
                    if plan is None:
                        for i in range(0, n, chunk_step):
                            j = min(i + chunk_step, n)
                            h_chunk = _mod_scale_shift_chunk(
                                x[i:j], block.norm1, i, j, shift_msa, scale_msa, mod_segments
                            )
                            if pre_quant_scale is not None:
                                h_chunk = h_chunk * pre_quant_scale
                            yield F.linear(h_chunk, _w_g, _b_g)
                            del h_chunk
                    elif not sparse_patch.vsa and plan_src_rows is not None:
                        # ComfyUI 0.48.0 text_and_audio row permutation (no padding rows)
                        from comfy.ldm.minimax.model import _mod_row

                        for i in range(0, n, chunk_step):
                            idx = plan_src_rows[i : i + chunk_step]
                            xc = block.norm1(x[idx])
                            for a, b, row in mod_segments:
                                m = (idx >= a) & (idx < b)
                                if not bool(m.any()):
                                    continue
                                sub_row = row[idx[m] - a] if isinstance(row, torch.Tensor) else row
                                xc[m] = xc[m] * (1.0 + _mod_row(scale_msa, sub_row, xc.dtype)) + _mod_row(
                                    shift_msa, sub_row, xc.dtype
                                )
                            if pre_quant_scale is not None:
                                xc = xc * pre_quant_scale
                            yield F.linear(xc, _w_g, _b_g)
                            del xc
                    else:
                        # VSA reorders padded tokens; compute h_full chunked into active slices via src indices
                        for i in range(0, n, chunk_step):
                            idx = plan["src"][i : i + chunk_step]
                            valid = idx >= 0
                            clamped = idx.clamp_min(0)
                            # Norm + modulate gathered rows accurately using original segment indices
                            xc = block.norm1(x[clamped])
                            from comfy.ldm.minimax.model import _mod_row

                            for a, b, row in mod_segments:
                                m = valid & (clamped >= a) & (clamped < b)
                                if not bool(m.any()):
                                    continue
                                if isinstance(row, torch.Tensor):
                                    sub_row = row[clamped[m] - a]
                                else:
                                    sub_row = row
                                xc[m] = xc[m] * (1.0 + _mod_row(scale_msa, sub_row, xc.dtype)) + _mod_row(
                                    shift_msa, sub_row, xc.dtype
                                )
                            xc = xc * valid.unsqueeze(1).to(xc.dtype)
                            if _gw_g is not None:
                                g_in = xc * g_pre_scale if g_pre_scale is not None else xc
                                _extra["coarse_gate"].view(n, _g_heads * head_dim)[i : i + xc.shape[0]] = F.linear(
                                    g_in, _gw_g, _gb_g
                                )
                            if pre_quant_scale is not None:
                                xc = xc * pre_quant_scale
                            yield F.linear(xc, _w_g, _b_g)
                            del xc

                key = (block_index, "hg", g_idx, g_heads, n, uuids)
                o_g = sparse_patch.sol_attn_chunked(
                    key,
                    out.producer(make_chunks, hs, he, key not in sparse_patch.pooled) if stripes else make_chunks,
                    n,
                    g_heads,
                    freqs,
                    (qw, kw),
                    sink_blocks=list(sink),
                    sink_q=list(sink_q),
                    rope_eps=attn.q_norm.eps,
                    **extra,
                )
                if stripes:
                    out.save(hs, he, o_g)
                else:
                    out_nhd[:, :, hs:he] = o_g
                del make_chunks, o_g, w_g, b_g, gw_g, gb_g, extra

    if plan is not None:
        if sparse_patch.vsa:
            out = out[plan["inv"]]
        else:
            out[: plan["head"].numel()] = out.index_select(0, plan["head"])
    return attn.out_proj(out) if apply_out_proj else out


def _make_longseq_block_patch(
    block,
    block_index: int,
    prev_block_patch,
    sparse_patch,
    auto_threshold_enabled: bool,
    min_tokens: int,
    dense_head_chunks: int,
    sparse_head_chunks: int,
    qkv_token_chunk: int,
    logged_state: set,
    streaming_inplace_ffn: bool = False,
    ffn_token_chunk: int = _DEFAULT_FFN_TOKEN_CHUNK,
):
    """Wrap one H3 DiTBlock with threshold-gated head-chunked streaming attention."""
    from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
    from comfy_extras.nodes_sparse_attention import h3_eligible

    def block_patch(args, extra):
        x = args["img"]
        seq_len = int(x.shape[0])

        # Fast-path bypass when threshold gating is active and sequence is below threshold
        session=active.get()
        backend=getattr(session,"dense_backend",None)
        # Keep the native sparse head partition below the graph threshold.
        # Only explicitly dense blocks may borrow the smaller GPU workspace.
        if (backend and block_index in (sparse_patch.dense_blocks or ())
                and (prev_block_patch is None or
                     (getattr(prev_block_patch,"__module__",None)=="comfy_extras.nodes_sparse_attention"
                      and getattr(prev_block_patch,"__qualname__",None)=="make_h3_block_patch.<locals>.block_patch"))
                and _can_use_ck_int8_prequant(block.attn,args["transformer_options"],x.device,x.dtype)
                and backend.supported(x,args["mod_segments"]) and backend.compatible(block,x)
                and args["rope_freqs"] is not None):
            return backend.dense(args,block,56//dense_head_chunks,session)
        if auto_threshold_enabled and seq_len <= min_tokens:
            if block_index == 0:
                log_key = ("skip", seq_len, min_tokens)
                if log_key not in logged_state:
                    logged_state.add(log_key)
                    logger.info(
                        "[H3OptLongSeq] seq=%d <= min_tokens=%d -> keeping native fast path (Pass 1 / normal clips untouched).",
                        seq_len,
                        min_tokens,
                    )
            if prev_block_patch is not None:
                return prev_block_patch(args, extra)
            return extra["original_block"](args)

        t_emb = args["t_emb"]
        mod_segments = args["mod_segments"]
        rope_freqs = args["rope_freqs"]
        transformer_options = args["transformer_options"]

        use_sparse = sparse_patch is not None and h3_eligible(
            block.attn, x, rope_freqs, transformer_options, sparse_patch, block_index
        )

        session = active.get()
        if session is not None:
            session.mode = "SOL" if use_sparse else "Dense"
            session.tick("计算中", True)
            if use_sparse and session.fast and sparse_head_chunks == 8 and session.fast.supported(x,mod_segments):
                last = mod_segments[-1]
                if (isinstance(last[2], int) and last[2] == 0 and last[1] == seq_len
                        and session.fast.compatible(block, x)):
                    result = session.fast.solve(args, dict(block=block, block_index=block_index, sparse_patch=sparse_patch))
                    session.fused += 1
                    if session.fused == 1:
                        session.tick("已执行融合 · 首次统计 K/V", True)
                    return result
        log_key = ("engage", seq_len, "sparse" if use_sparse else "dense")
        if log_key not in logged_state:
            logged_state.add(log_key)
            ck_pq_tag = ""
            if not use_sparse:
                ck_pq_on = (_detect_kj_sageattn_helper(block.attn) is None) and _can_use_ck_int8_prequant(
                    block.attn, transformer_options, x.device, x.dtype
                )
                ck_pq_tag = f", ck_prequant={ck_pq_on}"
            logger.info(
                "[H3OptLongSeq] ENGAGED on seq=%d (block=%d, mode=%s, dense_chunks=%d, sparse_chunks=%d, qkv_chunk=%d, "
                "inplace_ffn=%s%s, auto_threshold=%s/%d).",
                seq_len,
                block_index,
                "sparse" if use_sparse else "dense",
                dense_head_chunks,
                sparse_head_chunks,
                qkv_token_chunk,
                streaming_inplace_ffn,
                ck_pq_tag,
                auto_threshold_enabled,
                min_tokens,
            )

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)

        if use_sparse:
            attn_raw_out = _run_head_chunked_sparse_attention(
                block=block,
                x=x,
                shift_msa=shift_msa,
                scale_msa=scale_msa,
                mod_segments=mod_segments,
                rope_freqs=rope_freqs,
                transformer_options=transformer_options,
                sparse_patch=sparse_patch,
                block_index=block_index,
                head_chunks=sparse_head_chunks,
                token_chunk=qkv_token_chunk,
                apply_out_proj=False,
            )
        else:
            attn_raw_out = _run_head_chunked_dense_attention(
                block=block,
                x=x,
                shift_msa=shift_msa,
                scale_msa=scale_msa,
                mod_segments=mod_segments,
                rope_freqs=rope_freqs,
                transformer_options=transformer_options,
                head_chunks=dense_head_chunks,
                token_chunk=qkv_token_chunk,
                apply_out_proj=False,
            )

        x = _run_streaming_inplace_out_proj(
            block=block,
            x=x,
            attn_raw_out=attn_raw_out,
            gate_msa=gate_msa,
            mod_segments=mod_segments,
            token_chunk=_DEFAULT_OUT_PROJ_TOKEN_CHUNK,
        )
        del attn_raw_out

        if streaming_inplace_ffn:
            x = _run_streaming_inplace_ffn(
                block=block,
                x=x,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                mod_segments=mod_segments,
                token_chunk=ffn_token_chunk,
            )
        else:
            h = _mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
            mlp_out = block.mlp(h)
            del h
            x = _mod_gate(x, gate_mlp, mlp_out, mod_segments)
            del mlp_out
        return {"img": x}

    return block_patch


def _make_chunked_final_layer_forward(
    orig_forward,
    auto_threshold_enabled: bool,
    min_tokens: int,
    chunk_size: int = _FINAL_LAYER_TOKEN_CHUNK,
):
    """Token-chunked FinalLayer.forward to eliminate multi-GB FP32 modulation spikes on 100k+ token sequences."""
    from comfy.ldm.minimax.model import _pdd_head

    def wrapped_forward(self_fl, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        seq_len = int(x.shape[0])
        if auto_threshold_enabled and seq_len <= min_tokens:
            return orig_forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)

        shift, scale = self_fl.adaln_proj(t_emb)
        n = self_fl.pdd_steps
        start = stop = 0
        if n > 1:
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)

        out = []
        for head, seg, grid in zip((self_fl.video_out, self_fl.audio_out), (video_seg, audio_seg), grids):
            if head is None or seg is None:
                continue
            a, b, row = seg
            seg_len = int(b - a)
            if seg_len > chunk_size:
                out_buf = None
                for off in range(0, seg_len, chunk_size):
                    sub_end = min(off + chunk_size, seg_len)
                    sub_row = row[off:sub_end] if isinstance(row, torch.Tensor) else row
                    h_chunk = self_fl._modulate(x, shift, scale, (a + off, a + sub_end, sub_row))
                    y_chunk = head(h_chunk) if n == 1 else _pdd_head(head, h_chunk, grid, start, stop)
                    if out_buf is None:
                        out_buf = torch.empty((seg_len, y_chunk.shape[-1]), dtype=y_chunk.dtype, device=y_chunk.device)
                    out_buf[off:sub_end] = y_chunk
                    del h_chunk, y_chunk
                out.append(out_buf)
            else:
                h = self_fl._modulate(x, shift, scale, seg)
                out.append(head(h) if n == 1 else _pdd_head(head, h, grid, start, stop))
        return out

    return wrapped_forward


class H3OptLongSeqHeadChunkPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3U_LongSeqHeadChunkPatch",
            display_name="H3 超长序列省显存补丁（15s+按头流式防爆）",
            category="H3 性能优化/显存",
            description=(
                "8GB 显存无损跑通 15s+（如 0.4M×1.5=704×1280 / 104k+ tokens）的独立可开关补丁（零改 ComfyUI 核心）：\n"
                "1) 总开关默认关闭（False），关闭或旁路时原样透传模型，零补丁零开销，与现用工作流 100% 一致；\n"
                "2) 开启后可自由勾选「仅超阈值自动接管」：勾选时仅 tokens > 阈值才接管（一采 53k 不动、二采 104k 自动防爆）；"
                "取消勾选则强制全接管；\n"
                "3) 稠密层按头流式投影 QKV（4.17G → 0.52G）、稀疏层按头分段跑 sol_attn_chunked（3.43G → 0.86G，完整保留 extra_tokens=64）、"
                "流式 norm1 省掉 1.04G 整张 h，并可选对 FinalLayer 分块防爆，8GB 卡峰值压至 ~3.7-4.1 GiB。"
                "请连接在稀疏注意力节点（节点 16）之后、采样器之前。"
            ),
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input(
                    "enabled",
                    default=False,
                    display_name="启用超长序列防爆显存",
                    tooltip="总开关：关闭(False)时零补丁原样透传；偶尔跑 15s / 高分超长镜头时拨为 True。",
                ),
                io.Boolean.Input(
                    "auto_threshold_enabled",
                    default=True,
                    display_name="仅超阈值自动接管(一采不动/二采防爆)",
                    tooltip="开启(True)时仅在序列长度 > 阈值时接管（一采走原速、二采自动防爆）；关闭(False)时只要总开关开启即全程接管。",
                ),
                io.Int.Input(
                    "min_tokens",
                    default=78000,
                    min=0,
                    max=524288,
                    step=2000,
                    display_name="自动接管阈值(min_tokens)",
                    tooltip="仅在「仅超阈值自动接管」开启时生效。默认 78000：日常 5-6s 二采(<=75k)和 15s 一采(53k)不接管，15s 二采(104k)自动接管。",
                ),
                io.Int.Input(
                    "dense_head_chunks",
                    default=8,
                    min=1,
                    max=56,
                    step=1,
                    display_name="稠密层分头组数",
                    tooltip="推荐 8（56头分8组×7头），将 104k tokens 稠密 QKV 从 4.17 GiB 降至 0.52 GiB，数学等价无损。",
                ),
                io.Int.Input(
                    "sparse_head_chunks",
                    default=4,
                    min=1,
                    max=56,
                    step=1,
                    display_name="稀疏层分头组数",
                    tooltip="推荐 4（56头分4组×14头），将 104k tokens sol_attn 工作区从 3.43 GiB 降至 0.86 GiB，完整保留 extra_tokens=64。",
                ),
                io.Int.Input(
                    "qkv_token_chunk",
                    default=_DEFAULT_TOKEN_CHUNK,
                    min=1024,
                    max=16384,
                    step=1024,
                    display_name="QKV流式Token块大小",
                    tooltip="推荐 4096（64 对齐且锁定 RTX 4060 INT8 CUTLASS 甜点）。",
                ),
                io.Boolean.Input(
                    "chunk_final_layer",
                    default=True,
                    display_name="末层FinalLayer分块防爆",
                    tooltip="对末层输出调制与投影按 8192 tokens 分块，防止超长序列 FP32 临时张量尖峰（数学逐比特等价）。",
                ),
                io.Boolean.Input(
                    "streaming_inplace_ffn",
                    default=False,
                    display_name="流式原地FFN(超150k防爆·省3G+)",
                    tooltip=(
                        "默认关闭(False)。开启后将 FFN 改为按 2560 tokens 逐块现场算 norm2→fc1/swiglu/fc2→原地写回 x，"
                        "省掉整张 h 与 mlp_out（136k 省 ~2.8 GiB、184k 省 ~3.8 GiB，解锁 15s@0.7M），数学逐比特无损且锁回 CUTLASS 甜点；"
                        "同样受总开关与「仅超阈值自动接管」控制。"
                    ),
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        enabled: bool = False,
        auto_threshold_enabled: bool = True,
        min_tokens: int = 78000,
        dense_head_chunks: int = 8,
        sparse_head_chunks: int = 4,
        qkv_token_chunk: int = _DEFAULT_TOKEN_CHUNK,
        chunk_final_layer: bool = True,
        streaming_inplace_ffn: bool = False,
    ) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(model)

        from comfy.ldm.minimax.model import MiniMaxH3Model

        diffusion_model = model.get_model_object("diffusion_model")
        if not isinstance(diffusion_model, MiniMaxH3Model):
            logger.warning("[H3OptLongSeq] Model is not MiniMaxH3Model; returning model unchanged.")
            return io.NodeOutput(model)

        m = model.clone()
        to = m.model_options.setdefault("transformer_options", {})
        existing_dit = dict(to.get("patches_replace", {}).get("dit", {}))
        sparse_patch = _find_sparse_patch(to, existing_dit)

        auto_thr = bool(auto_threshold_enabled)
        thr = max(0, int(min_tokens or 0))
        d_chunks = max(1, min(56, int(dense_head_chunks or 8)))
        s_chunks = max(1, min(56, int(sparse_head_chunks or 4)))
        t_chunk = max(64, (int(qkv_token_chunk or _DEFAULT_TOKEN_CHUNK) // 64) * 64)
        inplace_ffn = bool(streaming_inplace_ffn)
        logged_state: set = set()

        for i, block in enumerate(diffusion_model.blocks):
            prev_patch = existing_dit.get(("double_block", i))
            wrapped = _make_longseq_block_patch(
                block=block,
                block_index=i,
                prev_block_patch=prev_patch,
                sparse_patch=sparse_patch,
                auto_threshold_enabled=auto_thr,
                min_tokens=thr,
                dense_head_chunks=d_chunks,
                sparse_head_chunks=s_chunks,
                qkv_token_chunk=t_chunk,
                logged_state=logged_state,
                streaming_inplace_ffn=inplace_ffn,
            )
            m.set_model_patch_replace(wrapped, "dit", "double_block", i)

        if chunk_final_layer and hasattr(diffusion_model, "final_layer"):
            fl = diffusion_model.final_layer
            orig_fl_fwd = m.object_patches.get("diffusion_model.final_layer.forward", fl.forward)
            wrapped_fl = types.MethodType(
                _make_chunked_final_layer_forward(orig_fl_fwd, auto_thr, thr),
                fl,
            )
            m.add_object_patch("diffusion_model.final_layer.forward", wrapped_fl)

        logger.info(
            "[H3OptLongSeq] Attached patch (auto_threshold=%s, min_tokens=%d, dense_heads=%d, sparse_heads=%d, "
            "qkv_chunk=%d, chunk_final=%s, inplace_ffn=%s, sparse_patch=%s).",
            auto_thr,
            thr,
            d_chunks,
            s_chunks,
            t_chunk,
            bool(chunk_final_layer),
            inplace_ffn,
            type(sparse_patch).__name__ if sparse_patch is not None else "None",
        )
        return io.NodeOutput(m)


LONGSEQ_NODE_LIST = [
    H3OptLongSeqHeadChunkPatch,
]
