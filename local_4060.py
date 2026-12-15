"""Short H3 blocks only. No global patches and no cross-step weight cache."""
from contextlib import ExitStack
from contextvars import ContextVar
import logging
from types import MethodType

import torch
import torch.nn.functional as F
import comfy.ops
from comfy.ldm.minimax.model import DiTBlock, MiniMaxH3Model, _mod_gate, _mod_scale_shift
from .longseq_nodes import _mod_gate_slice, _resolve_linear_weight_context, _run_streaming_inplace_ffn

_log = logging.getLogger("H3Local")
_attn = ContextVar("h3_short_attn", default=None)
_SHORT_BACKEND_CACHE = {}


def _fast_compatible(mod):
    return (getattr(mod, "quant_format", None) == "int8_tensorwise"
            and getattr(mod, "layout_type", None) is not None
            and not getattr(mod, "_full_precision_mm", False)
            and not getattr(mod, "comfy_force_cast_weights", False)
            and not getattr(mod, "comfy_force_forward", False)
            and getattr(mod, "weight_lowvram_function", None) is None
            and not getattr(mod, "weight_function", ())
            and not getattr(mod, "bias_function", ())
            and getattr(mod, "pre_quant_scale", None) is None
            and mod.bias is None)


def _stream_compatible(mod):
    """Compatible with per-block weight reuse + streaming FFN, including online LoRA."""
    if not hasattr(mod, "weight") or getattr(mod, "comfy_force_forward", False):
        return False
    has_patch = bool(getattr(mod, "weight_function", ()) or getattr(mod, "bias_function", ()))
    use_quantized = (getattr(mod, "layout_type", None) is not None
                     and not getattr(mod, "_full_precision_mm", False)
                     and not getattr(mod, "comfy_force_cast_weights", False)
                     and not has_patch)
    if use_quantized:
        return getattr(mod, "quant_format", None) == "int8_tensorwise"
    return True


def _check_short_backend(device):
    """Capability check + one-time tiny-tensor self-test replacing hardcoded CK versions."""
    if device is None or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cached = _SHORT_BACKEND_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = False
    try:
        import inspect
        import comfy_kitchen.backends.cuda as ck
        from comfy_kitchen.tensor.base import QuantizedTensor
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
        from .fusions import affine
        if torch.cuda.get_device_capability(dev) < (8, 0):
            raise ValueError("CUDA capability below 8.0")
        inspect.signature(comfy.ops.linear_input_act_).bind(
            None, None, None, "swiglu", residual=None, residual_scale=None
        )
        with torch.no_grad():
            g = torch.Generator(device=dev).manual_seed(0)
            x_t = torch.randn((16, 256), device=dev, dtype=torch.bfloat16, generator=g)
            w_f = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
            if not ck._cuda_device_supports_cutlass_int8_dequant(x_t):
                raise ValueError("CUTLASS INT8 unavailable")
            qw, ws = ck.quantize_int8_rowwise_convrot64(w_f, 256)
            ws = ws.reshape(-1)
            params = TensorWiseINT8Layout.Params(
                scale=ws, orig_dtype=torch.bfloat16, orig_shape=(128, 256),
                convrot=True, convrot_groupsize=256,
            )
            qt = QuantizedTensor(qw, "TensorWiseINT8Layout", params)
            res = torch.randn((16, 128), device=dev, dtype=torch.bfloat16, generator=g)
            gain = torch.randn((128,), device=dev, dtype=torch.bfloat16, generator=g)
            y_res = comfy.ops.linear_input_act_(x_t, qt, None, residual=res, residual_scale=gain)
            y_ref = ck.int8_linear(
                x_t, qw, ws, convrot=True, convrot_groupsize=256,
                out_dtype=torch.bfloat16, residual=res, residual_scale=gain,
            )
            if not (torch.isfinite(y_res).all() and torch.equal(y_res, y_ref)):
                raise ValueError("residual self-test mismatch")
            x_sw = torch.randn((16, 512), device=dev, dtype=torch.bfloat16, generator=g)
            y_sw = comfy.ops.linear_input_act_(x_sw, qt, None, "swiglu", residual=res, residual_scale=gain)
            a1, a2 = x_sw.chunk(2, dim=-1)
            sw_ref = res + ck.int8_linear(
                F.silu(a1) * a2, qw, ws, convrot=True, convrot_groupsize=256, out_dtype=torch.bfloat16
            ) * gain
            if not (torch.isfinite(y_sw).all() and (y_sw.float() - sw_ref.float()).abs().max().item() < 0.25):
                raise ValueError("swiglu residual self-test mismatch")
            ax = torch.randn((4, 5376), device=dev, dtype=torch.bfloat16, generator=g)
            aa = torch.randn((5376,), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
            ab = torch.randn((5376,), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
            ax_ref = ax.clone().mul_(1.0 + aa).add_(ab)
            ax_fus = affine(ax.clone(), aa, ab)
            if not torch.equal(ax_fus, ax_ref):
                raise ValueError("affine self-test mismatch")
            del x_t, w_f, qw, ws, qt, res, gain, y_res, y_ref, x_sw, y_sw, a1, a2, sw_ref, ax, aa, ab, ax_ref, ax_fus
        ok = True
        _log.info("[H3Local] short fusion backend self-test passed (device=%d)", idx)
    except Exception as exc:
        _log.warning("[H3Local] short fusion backend unavailable, using native fallback: %s", exc)
        ok = False
    _SHORT_BACKEND_CACHE[idx] = ok
    return ok


def _projection(original, step):
    # SOL calls qkv_proj once per producer slice. Keep exactly one context
    # until all rows have been consumed or the attention exits, even on error.
    def forward(mod, x, *args, **kwargs):
        scope = _attn.get()
        if (scope is None or mod not in scope["targets"] or args or kwargs
                or x.ndim != 2 or x.shape[0] == 0 or not _stream_compatible(mod)
                or x.dtype != torch.bfloat16 or not x.is_cuda):
            return original(x, *args, **kwargs)
        # The native first SOL call visits identical contiguous input slices
        # twice (statistics, then production). Only retain initial slices of
        # this exact normalized tensor until their second visit.
        key=None
        if mod is scope.get("qkv") and x.is_contiguous() and x.shape[1]==5376:
            offset=x.data_ptr()-scope["base"]
            if 0<=offset and offset+x.nbytes<=scope["size"]:
                key=(offset,len(x))
                saved=scope["cache"].pop(key,None)
                if saved is not None:
                    scope["hits"]+=1
                    return saved
        if scope.get("active") is not mod:
            scope["stack"].close()
            scope["rows"] = 0
            scope["active"] = mod
            scope.pop("weights", None)
            scope["weights"] = scope["stack"].enter_context(_resolve_linear_weight_context(mod, x[:1]))
        if (scope["rows"] or x.shape[0] > step) and scope.get("session") is not None:
            current = scope.pop("session")
            if not getattr(current,"reused",False):
                current.reused = True
                suffix = "（补丁兼容）" if getattr(current, "patched", False) else ""
                current.reason = f"{current.n} 行 · 短序列权重已复用{suffix}"
                current.tick("层内复用",True)
        w, bias, pre_scale = scope["weights"]
        # Native SOL returns out_proj directly. Consume its rows once, without
        # assembling a second full-width BF16 residual on the device.
        if (mod is scope.get("out") and pre_scale is None and bias is None
                and len(x)==scope["length"] and x.shape[1]==7168
                and x.is_contiguous() and not scope["rows"] and step==2048):
            result, gate, segments = scope["residual"]
            tail=segments[-1][0]
            gain=gate[0].to(x.dtype)
            for i in range(0,len(x),step):
                comfy.ops.run_every_op()
                j=min(i+step,len(x))
                if i>=tail and j-i==step:
                    y=comfy.ops.linear_input_act_(x[i:j],w,bias,residual=result[i:j],residual_scale=gain)
                    result[i:j].copy_(y)
                else:
                    y=F.linear(x[i:j],w,bias)
                    _mod_gate_slice(result,i,j,gate,y,segments)
                del y
            scope["committed"]=True
        elif x.shape[0] <= step:
            inp = x * pre_scale if pre_scale is not None else x
            result = F.linear(inp, w, bias)
        else:
            result = None
            for pos in range(0, x.shape[0], step):
                comfy.ops.run_every_op()
                tile_in = x[pos:pos + step]
                if pre_scale is not None:
                    tile_in = tile_in * pre_scale
                tile = F.linear(tile_in, w, bias)
                if result is None:
                    result = tile.new_empty((x.shape[0], tile.shape[-1]))
                result[pos:pos + step].copy_(tile)
                del tile
        if key is not None and result.nbytes<=scope["room"] and not scope["hits"]:
            scope["cache"][key]=result
            scope["room"]-=result.nbytes
        scope["rows"] += x.shape[0]
        if scope["rows"] >= scope["length"]:
            scope["stack"].close()
            scope.pop("weights", None)
            scope["active"] = None
        return result
    return forward


def _short_forward(original, ffn_rows, reuse, lowmem):
    def forward(block, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        options = transformer_options if transformer_options is not None else {}
        from .tiles import active
        session = active.get()
        if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2
                or not 8192 < x.shape[0] <= 78000 or x.shape[1] != 5376
                or torch.is_grad_enabled() or not _stream_compatible(block.mlp.fc1)
                or not _stream_compatible(block.mlp.fc2)):
            return original(x, t_emb, mod_segments, rope_freqs, transformer_options=options, attention=attention)
        patched = getattr(session, "patched", False)
        if session is not None and not getattr(session, "short", False):
            session.short = True
            _log.info("[H3 Unified] short FFN rows=%d tile=%d reuse_enabled=%s patched=%s",len(x),ffn_rows,reuse,patched)
        shift, scale, gate, fshift, fscale, fgate = block.adaln_proj(t_emb)
        h = _mod_scale_shift(block.norm1(x), shift, scale, mod_segments)
        fn = block.attn if attention is None else attention
        if lowmem and attention is None:
            # KJ pops the sole tensor so dense attention can drop it after QKV.
            h = [h]
        # Keep the graph's native SOL policy, including its original 56-head
        # ordering and K/V pool. Unknown attention wrappers never write through.
        # Decouple unpatched fast fusions from general short-sequence weight reuse + streaming FFN.
        if session is not None and not patched and not hasattr(session, "short_backend"):
            session.short_backend = _check_short_backend(x.device)
        fast = (reuse and not patched and getattr(session, "short_fusion", False)
                and getattr(session, "compute_plan", None) is not None
                and getattr(session, "plan", None) is not None
                and not session.plan.host and x.is_contiguous() and mod_segments
                and type(mod_segments[-1][2]) is int and mod_segments[-1][2] == 0
                and mod_segments[-1][1] == len(x) and ffn_rows == 2560
                and getattr(attention, "__module__", None) == "comfy_extras.nodes_sparse_attention"
                and getattr(attention, "__qualname__", None) == "make_h3_block_patch.<locals>.attention"
                and getattr(session, "short_backend", False))
        with ExitStack() as stack:
            state = {"stack": stack, "length": x.shape[0], "session": session,
                     "targets": (block.attn.qkv_proj, block.attn.out_proj)}
            if fast and session.compute_plan.residual and _fast_compatible(block.attn.out_proj):
                state.update(out=block.attn.out_proj,residual=(x,gate,mod_segments))
            if fast and _fast_compatible(block.attn.qkv_proj):
                # Recorded allocations can remain resident on warm steps.
                # Keep one full activation of slack beyond the cache, and
                # skip caching when the native plan is already near the limit.
                room=session.qkv_room
                if room>=4096*21504*2 and h.is_contiguous() and session.step==0:
                    state.update(qkv=block.attn.qkv_proj,cache={},room=room,base=h.data_ptr(),size=h.nbytes,hits=0)
            token = _attn.set(state if reuse else None)
            try:
                z = fn(h, rope_freqs=rope_freqs, transformer_options=options)
            finally:
                _attn.reset(token)
                committed=state.get("committed",False)
                hits=state.get("hits",0)
                state.clear()
        del h
        if committed:
            if z is not x:
                raise RuntimeError("H3 SOL out_proj return contract changed")
            if hits and not getattr(session,"replayed",False):
                _log.info("[H3 Unified] native QKV reused tiles=%d rows=%d",hits,len(x))
                session.replayed=True
            session.streamed=getattr(session,"streamed",0)+1
            if session.streamed==1:
                _log.info("[H3 Unified] native SOL residual rows=%d saved=%d bytes",len(x),x.nbytes)
        else:
            x = _mod_gate(x, gate, z, mod_segments)
        del z
        fuse_tail = (fast and session.compute_plan.ffn
                     and _fast_compatible(block.mlp.fc1) and _fast_compatible(block.mlp.fc2))
        return _run_streaming_inplace_ffn(block, x, fshift, fscale, fgate, mod_segments, token_chunk=ffn_rows, fuse_tail=fuse_tail)
    return forward


def install(model, rows, reuse, qkv_chunk, out_chunk):
    diffusion = model.get_model_object("diffusion_model")
    if not isinstance(diffusion, MiniMaxH3Model):
        return
    total = 0
    for i, block in enumerate(diffusion.blocks):
        root = f"diffusion_model.blocks.{i}"
        key = root + ".forward"
        if type(block) is not DiTBlock:
            continue
        orig = model.get_model_object(key)
        native = getattr(orig, "__func__", None) is DiTBlock.forward
        attn = model.get_model_object(root + ".attn.forward")
        lowmem = (getattr(orig, "__name__", "") == "minimax_block_lowmem_forward"
                  and getattr(attn, "__name__", "") == "minimax_attn_lowmem_forward"
                  and getattr(orig, "__module__", None) == getattr(attn, "__module__", None))
        if not native and not lowmem:
            continue
        model.add_object_patch(key, MethodType(_short_forward(orig, rows, reuse, lowmem), block))
        if reuse:
            for name, step in (("qkv_proj", qkv_chunk), ("out_proj", out_chunk)):
                path = f"{root}.attn.{name}.forward"
                if step and path in model.object_patches:
                    fn = _projection(model.object_patches[path], step)
                    model.add_object_patch(path, MethodType(fn, getattr(block.attn, name)))
        total += 1
    _log.info("[H3Local] short block candidates=%d ffn_rows=%d reuse_projections=%s", total, rows, reuse)
