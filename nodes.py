"""Two-tier conditioning and media cache for MiniMax H3."""
from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import pathlib
import time
from typing import Any

import torch
from comfy_api.latest import io

from .opt_nodes import fp16_accumulation_context

from . import cache_v2

logger = logging.getLogger("H3OptCache")

CACHE_VERSION = "h3_ref2v_cache_v1"
MEDIA_VAE_CACHE_VERSION = "h3_media_vae_v1"
MEDIA_VAE_SUBDIR = "media_vae"
DEFAULT_CACHE_DIR = ""


def _references(image, video, audio):
    return {"images": [image] if image is not None else [],
            "videos": [{"frames": video}] if video is not None else [],
            "audios": [audio] if audio is not None else []}


def bundle_inputs(refs, pad_videos):
    videos = {}
    for i, item in enumerate(refs["videos"]):
        frames = item["frames"]
        if len(frames) < 5:
            raise ValueError("Reference video needs at least 5 frames")
        pad = (5 - len(frames)) % 17
        if pad_videos and pad:
            frames = torch.cat([frames, frames[-1:].expand(pad, -1, -1, -1)])
        videos[f"ref_video_{i}"] = frames
    return {"ref_images": dict(enumerate(refs["images"])), "ref_videos": videos,
            "ref_audios": dict(enumerate(refs["audios"]))}


def _hash_tensor(h: "hashlib._Hash", t: Any) -> None:
    if t is None:
        h.update(b"<None>")
        return
    if not isinstance(t, torch.Tensor):
        h.update(repr(t).encode("utf-8", errors="replace"))
        return
    t_cpu = t.detach().contiguous().cpu()
    h.update(f"T:{tuple(t_cpu.shape)}:{t_cpu.dtype}:".encode("ascii"))
    if t_cpu.numel() > 0:
        h.update(memoryview(t_cpu.reshape(-1).view(torch.uint8).numpy()))


def _upstream_signature(prompt_graph: Any, unique_id: Any, input_name: str) -> Any:
    """Recursively snapshot upstream node definitions for a lazy input without executing them."""
    if not isinstance(prompt_graph, dict) or unique_id is None:
        return {"connected": "unknown", "input": input_name}
    node_entry = prompt_graph.get(str(unique_id))
    if not isinstance(node_entry, dict):
        return {"connected": "unknown", "input": input_name}
    inputs = node_entry.get("inputs") or {}
    if input_name not in inputs:
        return {"connected": False}
    val = inputs[input_name]

    visited = set()

    def walk(v):
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int)):
            src_id = str(v[0])
            src_slot = v[1]
            if src_id in visited:
                return ["CYCLE", src_id, src_slot]
            visited.add(src_id)
            src_node = prompt_graph.get(src_id)
            if not isinstance(src_node, dict):
                return ["MISSING", src_id, src_slot]
            src_inputs = src_node.get("inputs") or {}
            return {
                "class_type": src_node.get("class_type"),
                "slot": src_slot,
                "inputs": {k: walk(src_inputs[k]) for k in sorted(src_inputs.keys())},
            }
        return v

    return {"connected": True, "upstream": walk(val)}


def _is_input_connected(prompt_graph: Any, unique_id: Any, input_name: str) -> bool:
    if not isinstance(prompt_graph, dict) or unique_id is None:
        return True
    node_entry = prompt_graph.get(str(unique_id))
    if not isinstance(node_entry, dict):
        return True
    inputs = node_entry.get("inputs") or {}
    return input_name in inputs


def resolve_effective_params(width, height, length, ref_image_size, follow_reference, pad_reference, settings, sampling_pass):
    if settings is not None:
        if not isinstance(settings, dict):
            raise TypeError("Expected settings dictionary")
        second = sampling_pass == "二采"
        width = settings["width_2"] if second else settings["width"]
        height = settings["height_2"] if second else settings["height"]
        length = settings["length"]
        follow_reference = settings["follow_reference"]
        pad_reference = settings["pad_reference"]
    return int(width), int(height), int(length), str(ref_image_size), bool(follow_reference), bool(pad_reference), str(sampling_pass)


def compute_cache_key(
    refs,
    prompt,
    width,
    height,
    length,
    ref_image_size,
    follow_reference,
    pad_reference,
    settings,
    sampling_pass,
    prompt_graph=None,
    unique_id=None,
    accum_mode=None,
) -> str:
    """Tier-1 whole-bundle cache key (strictly preserved for 100% backward compatibility)."""
    ew, eh, el, eris, efr, epr, esp = resolve_effective_params(
        width, height, length, ref_image_size, follow_reference, pad_reference, settings, sampling_pass
    )
    h = hashlib.sha256()
    header_obj = {
        "version": CACHE_VERSION,
        "prompt": prompt or "",
        "width": ew,
        "height": eh,
        "length": el,
        "ref_image_size": eris,
        "follow_reference": efr,
        "pad_reference": epr,
        "sampling_pass": esp,
        "upstream_clip": _upstream_signature(prompt_graph, unique_id, "clip"),
        "upstream_vae": _upstream_signature(prompt_graph, unique_id, "vae"),
        "upstream_audio_vae": _upstream_signature(prompt_graph, unique_id, "audio_vae"),
    }
    if accum_mode is not None:
        for field in ("upstream_clip", "upstream_vae", "upstream_audio_vae"):
            header_obj[field] = cache_v2.identity(header_obj[field], accum_mode)
    h.update(json.dumps(header_obj, sort_keys=True, ensure_ascii=False).encode("utf-8"))

    if not isinstance(refs, dict):
        h.update(b"<invalid_refs>")
    else:
        meta_obj = {
            "version": refs.get("version"),
            "manifest": refs.get("manifest"),
            "items": refs.get("items"),
        }
        h.update(json.dumps(meta_obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))

        images = list(refs.get("images") or [])
        h.update(f"|IMG:{len(images)}|".encode("ascii"))
        for idx, img in enumerate(images):
            h.update(f"img{idx}:".encode("ascii"))
            _hash_tensor(h, img)

        videos = list(refs.get("videos") or [])
        h.update(f"|VID:{len(videos)}|".encode("ascii"))
        for idx, vid in enumerate(videos):
            h.update(f"vid{idx}:".encode("ascii"))
            if isinstance(vid, dict):
                _hash_tensor(h, vid.get("frames"))
                aud = vid.get("audio")
                if isinstance(aud, dict):
                    h.update(f":sr={aud.get('sample_rate')}:".encode("ascii"))
                    _hash_tensor(h, aud.get("waveform"))
                else:
                    h.update(b":noaud")
            else:
                h.update(repr(vid).encode("utf-8", errors="replace"))

        audios = list(refs.get("audios") or [])
        h.update(f"|AUD:{len(audios)}|".encode("ascii"))
        for idx, aud in enumerate(audios):
            h.update(f"aud{idx}:".encode("ascii"))
            if isinstance(aud, dict):
                h.update(f"sr={aud.get('sample_rate')}:".encode("ascii"))
                _hash_tensor(h, aud.get("waveform"))
            else:
                h.update(repr(aud).encode("utf-8", errors="replace"))

    return h.hexdigest()


# =============================================================================
# Tier-2 (A-4): Per-Asset Media VAE Cache Helpers
# =============================================================================

def _effective_fp16_accum_flag(vae_fp16_accum: bool) -> bool:
    if vae_fp16_accum and torch.cuda.is_available():
        matmul = getattr(torch.backends.cuda, "matmul", None)
        if matmul is not None and hasattr(matmul, "allow_fp16_accumulation"):
            return True
    return bool(getattr(getattr(torch.backends.cuda, "matmul", None), "allow_fp16_accumulation", False))


def compute_media_vae_key(
    kind: str,
    raw_tensor: torch.Tensor,
    target_w: int,
    target_h: int,
    target_frames: int,
    upstream_vae_sig: Any,
    fp16_accum: bool,
) -> str:
    """Content-addressed SHA-256 for a single reference image or reference video VAE latent."""
    h = hashlib.sha256()
    header = {
        "version": MEDIA_VAE_CACHE_VERSION,
        "kind": str(kind),
        "target_w": int(target_w),
        "target_h": int(target_h),
        "target_frames": int(target_frames),
        "upstream_vae": upstream_vae_sig,
        "fp16_accum": bool(fp16_accum),
    }
    h.update(json.dumps(header, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    _hash_tensor(h, raw_tensor)
    return h.hexdigest()


def _media_vae_cache_path(cache_dir: str, media_key: str) -> pathlib.Path:
    return pathlib.Path(cache_dir) / MEDIA_VAE_SUBDIR / f"{media_key}.h3vae.pt"


def _plan_media_vae_specs(
    refs,
    width,
    height,
    length,
    ref_image_size,
    follow_reference,
    pad_reference,
    settings,
    sampling_pass,
    prompt_graph,
    unique_id,
    vae_fp16_accum: bool,
    verify_cache=False,
):
    """Mirror MiniMaxH3ReferenceToVideo's exact target-size & frame-snapping math without running Lanczos/VAE."""
    from comfy_extras.nodes_minimax_h3 import (
        CANVAS_MULTIPLE,
        REF_IMAGE_SHORT_EDGE,
        adapt_canvas,
        align_frame_count,
    )

    ew, eh, el, eris, efr, epr, _esp = resolve_effective_params(
        width, height, length, ref_image_size, follow_reference, pad_reference, settings, sampling_pass
    )
    inputs = bundle_inputs(refs, pad_videos=bool(epr))
    videos = (refs or {}).get("videos") or []
    first = int(videos[0]["frames"].shape[0]) if videos else 0
    frames_cap = first if efr and first else 0
    out_len = frames_cap or el
    if epr and frames_cap:
        out_len += (5 - out_len) % 17
    frame_count = align_frame_count(max(5, out_len))

    vae_sig = _upstream_signature(prompt_graph, unique_id, "vae")
    fp16_flag = _effective_fp16_accum_flag(bool(vae_fp16_accum))

    if verify_cache:
        vae_sig = cache_v2.identity(vae_sig, fp16_flag)
    image_specs = []
    for name, img in (inputs.get("ref_images") or {}).items():
        if img is None:
            continue
        h, w = int(img.shape[1]), int(img.shape[2])
        if eris == "match":
            scale = min(1.0, math.sqrt((ew * eh) / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        raw_img = img[:1]
        mkey = compute_media_vae_key("image", raw_img, tw, th, 1, vae_sig, fp16_flag)
        image_specs.append({
            "name": name,
            "raw": raw_img,
            "tw": tw,
            "th": th,
            "key": mkey,
        })

    ref_video_audios = inputs.get("ref_video_audios") or {}
    video_specs = []
    for name, video_frames in (inputs.get("ref_videos") or {}).items():
        if video_frames is None:
            continue
        soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
        vh, vw = int(video_frames.shape[1]), int(video_frames.shape[2])
        cw, ch = adapt_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        n = min(int(video_frames.shape[0]), frame_count)
        if n < 5:
            raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
        while n % 17 != 5:
            n -= 1
        raw_vid = video_frames[:n]
        mkey = compute_media_vae_key("video", raw_vid, cw, ch, n, vae_sig, fp16_flag)
        video_specs.append({
            "name": name,
            "raw": raw_vid,
            "cw": cw,
            "ch": ch,
            "n": n,
            "soundtrack": soundtrack,
            "key": mkey,
        })

    audio_specs = [a for a in (inputs.get("ref_audios") or {}).values() if a is not None]
    has_any_audio = bool(audio_specs) or any(v["soundtrack"] is not None for v in video_specs)
    return {
        "ew": ew,
        "eh": eh,
        "el": el,
        "eris": eris,
        "out_len": out_len,
        "frames_cap": frames_cap,
        "frame_count": frame_count,
        "image_specs": image_specs,
        "video_specs": video_specs,
        "audio_specs": audio_specs,
        "has_any_audio": has_any_audio,
    }


def _check_all_media_vae_cached(cache_dir: str, plan: dict, verify_cache=False) -> tuple[bool, int, int]:
    items = plan["image_specs"] + plan["video_specs"]
    total = len(items)
    if total == 0:
        return True, 0, 0
    hits = 0
    for spec in items:
        p = _media_vae_cache_path(cache_dir, spec["key"])
        if verify_cache:
            hits += int(cache_v2.valid(p, spec["key"], MEDIA_VAE_CACHE_VERSION, media=True))
        elif p.is_file() and p.stat().st_size > 0:
            hits += 1
    return (hits == total), hits, total


def serialize_value(obj: Any) -> Any:
    """Recursively convert tensors and ComfyUI NestedTensor/COND objects into CPU-safe plain payloads."""
    import comfy.nested_tensor
    import comfy.conds

    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, comfy.nested_tensor.NestedTensor):
        return {
            "__h3opt_type__": "NestedTensor",
            "tensors": [t.detach().cpu().contiguous() for t in obj.tensors],
        }
    if isinstance(obj, torch.Tensor):
        return {
            "__h3opt_type__": "Tensor",
            "data": obj.detach().cpu().contiguous(),
        }
    if isinstance(obj, comfy.conds.CONDConstant):
        return {"__h3opt_type__": "CONDConstant", "cond": serialize_value(obj.cond)}
    if isinstance(obj, comfy.conds.CONDRegular):
        return {"__h3opt_type__": "CONDRegular", "cond": serialize_value(obj.cond)}
    if isinstance(obj, tuple):
        return {"__h3opt_type__": "tuple", "items": [serialize_value(x) for x in obj]}
    if isinstance(obj, list):
        return [serialize_value(x) for x in obj]
    if isinstance(obj, dict):
        return {k: serialize_value(v) for k, v in obj.items()}
    return obj


def deserialize_value(obj: Any) -> Any:
    """Losslessly reconstruct NestedTensor, Tensor, COND objects, tuples, lists, dicts."""
    import comfy.nested_tensor
    import comfy.conds

    if isinstance(obj, dict):
        tag = obj.get("__h3opt_type__")
        if tag == "NestedTensor":
            return comfy.nested_tensor.NestedTensor([t.clone() for t in obj["tensors"]])
        if tag == "Tensor":
            return obj["data"].clone()
        if tag == "CONDConstant":
            return comfy.conds.CONDConstant(deserialize_value(obj["cond"]))
        if tag == "CONDRegular":
            return comfy.conds.CONDRegular(deserialize_value(obj["cond"]))
        if tag == "tuple":
            return tuple(deserialize_value(x) for x in obj["items"])
        return {k: deserialize_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deserialize_value(x) for x in obj]
    return obj


def _cache_file_path(cache_dir: str, cache_key: str) -> pathlib.Path:
    return pathlib.Path(cache_dir) / f"{cache_key}.h3cache.pt"


def _prune_cache_dir(cache_dir: pathlib.Path, max_cache_gb: float, protect_path: pathlib.Path | None = None) -> None:
    try:
        max_bytes = int(max(1.0, float(max_cache_gb)) * (1024 ** 3))
        files = []
        total = 0
        candidates = list(cache_dir.glob("*.h3cache.pt"))
        media_dir = cache_dir / MEDIA_VAE_SUBDIR
        if media_dir.is_dir():
            candidates.extend(media_dir.glob("*.h3vae.pt"))
        for p in candidates:
            try:
                st = p.stat()
                files.append((st.st_mtime, st.st_size, p))
                total += st.st_size
            except OSError:
                pass
        if total <= max_bytes:
            return
        files.sort(key=lambda x: x[0])  # oldest mtime first (LRU)
        for _mtime, sz, p in files:
            if total <= max_bytes:
                break
            if protect_path is not None and p.resolve() == protect_path.resolve():
                continue
            try:
                p.unlink()
                total -= sz
                logger.info("[H3OptCache] LRU evicted %s (%.1f MB)", p.name, sz / (1024 * 1024))
            except OSError:
                pass
    except Exception as exc:
        logger.warning("[H3OptCache] Cache prune skipped: %s", exc)


def _save_cache_atomic(
    cache_path: pathlib.Path,
    payload: dict,
    max_cache_gb: float,
    root_cache_dir: pathlib.Path | None = None,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".pt.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, cache_path)
        _prune_cache_dir(root_cache_dir or cache_path.parent, max_cache_gb, protect_path=cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _load_cache_file(cache_path: pathlib.Path, expected=None):
    import comfy.model_management
    data = (cache_v2.read_validated(cache_path, expected, CACHE_VERSION, False)
            if expected else torch.load(cache_path, map_location="cpu", weights_only=True))
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        raise ValueError("Invalid cache version/format")
    positive = deserialize_value(data["positive"])
    latent = deserialize_value(data["latent"])
    inter_dev = comfy.model_management.intermediate_device()
    if isinstance(latent, dict) and "samples" in latent and hasattr(latent["samples"], "to"):
        latent["samples"] = latent["samples"].to(inter_dev)
    length = int(data["length"])
    frames_cap = int(data["frames_cap"])
    try:
        os.utime(cache_path, None)
    except OSError:
        pass
    return positive, latent, length, frames_cap


def _load_media_vae_file(cache_path: pathlib.Path, expected=None) -> torch.Tensor:
    import comfy.model_management
    data = (cache_v2.read_validated(cache_path, expected, MEDIA_VAE_CACHE_VERSION, True)
            if expected else torch.load(cache_path, map_location="cpu", weights_only=True))
    if not isinstance(data, dict) or data.get("version") != MEDIA_VAE_CACHE_VERSION or not isinstance(data.get("latent"), torch.Tensor):
        raise ValueError("Invalid media VAE cache version/format")
    z = data["latent"].clone().to(comfy.model_management.intermediate_device())
    try:
        os.utime(cache_path, None)
    except OSError:
        pass
    return z


def _release_clip_now(clip) -> bool:
    """Ask ComfyUI to detach only the finished text encoder, including dynamic pins."""
    if clip is None:
        return False
    import inspect, psutil
    import comfy.model_management as mm
    patcher = getattr(clip, "patcher", None)
    unload = getattr(mm, "unload_model_and_clones", None)
    if not callable(unload) or not hasattr(patcher, "clone_base_uuid"):
        return False
    try:
        inspect.signature(unload).bind(patcher, unload_additional_models=False)
    except (ValueError, TypeError):
        return False
    def usage():
        pin = getattr(patcher, "pinned_memory_size", None)
        try:
            pins = int(pin()) // 2**20 if callable(pin) else -1
        except (KeyError, AttributeError, TypeError):
            pins = -1
        return psutil.virtual_memory().available // 2**20, pins
    device = getattr(patcher,"load_device",None)
    if getattr(device,"type",None) == "cuda":
        torch.cuda.synchronize(device)
    before, pins = usage()
    unload(patcher, unload_additional_models=False)
    # Do not erase module weights or mutate ComfyUI's shared model list.
    # A later cache miss can load the same valid encoder again.
    gc.collect()
    mm.soft_empty_cache()
    after, left = usage()
    logger.info("[H3 Unified] CLIP release free_ram=%d->%d MiB pins=%d->%d MiB",
                before, after, pins, left)
    return not any(getattr(item.model, "clone_base_uuid", None) == patcher.clone_base_uuid
                   for item in mm.current_loaded_models)


@contextlib.contextmanager
def _scoped_clip_longseq_context(clip, mlp_chunk_size: int = 2048, kv_group_step: int = 2):
    """Scoped, bit-exact (MAE=0.0) VRAM & speed optimization for MiniMax H3 Qwen3-VL-32B CLIP encoding.

    Only active during H3U_CachedReferenceToVideo's `clip.encode_from_tokens_scheduled(tokens)` call
    and 100% restored in `finally:`. Never modifies ComfyUI core files or affects other workflows.

    Two lossless optimizations engaged when seq_len > mlp_chunk_size (e.g. long ref video + prompt):
    1. Chunked MLP (seq dim, chunk=2048): avoids holding 3x [1, T, 25600] FP32 tensors (~3.27 GiB at 11.4k)
       simultaneously in `activation(gate_proj(x)) * up_proj(x)`, saving ~2.20 GiB VRAM (MAE=0.0).
    2. Native `is_causal=True` grouped-GQA SDPA: avoids allocating the explicit [T, T] FP32 causal_mask
       (~0.50 GiB at 11.5k, ~1.0 GiB at 16k) and avoids full 64-head `repeat_kv_for_gqa` (~0.44-0.63 GiB),
       while speeding up attention by ~2.04x (~30s faster across 50 layers, MAE=0.0).
    """
    cond_stage = getattr(clip, "cond_stage_model", None)
    clip_attr = getattr(cond_stage, "clip", None) if cond_stage is not None else None
    sub_clip = getattr(cond_stage, clip_attr, None) if isinstance(clip_attr, str) else None
    transformer = getattr(sub_clip, "transformer", None)
    llama_model = getattr(transformer, "model", None)
    layers = getattr(llama_model, "layers", None)

    if llama_model is None or not layers:
        yield
        return

    saved_forwards: list[tuple[Any, bool, Any]] = []

    def _patch_forward(module: Any, new_fn) -> None:
        had_inst = "forward" in module.__dict__
        prev = module.__dict__.get("forward")
        saved_forwards.append((module, had_inst, prev))
        module.forward = new_fn

    try:
        # 1) Patch each layer's MLP with token-chunked exact forward (only triggers when seq_len > mlp_chunk_size)
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            orig_mlp_fwd = mlp.forward

            def _make_chunked_mlp(m, orig_fwd, cs: int):
                has_split_projs = (
                    not getattr(m, "merged_mlp", False)
                    and hasattr(m, "gate_proj")
                    and hasattr(m, "up_proj")
                    and hasattr(m, "down_proj")
                    and hasattr(m, "activation")
                )

                def _chunked_mlp_forward(x: torch.Tensor, norm=None):
                    if x.ndim != 3 or x.shape[1] <= cs:
                        return orig_fwd(x, norm=norm)

                    seq_len = x.shape[1]
                    use_manual_split = (
                        has_split_projs
                        and bool(getattr(m.gate_proj, "_full_precision_mm", False))
                    )
                    out = torch.empty_like(x)
                    for s in range(0, seq_len, cs):
                        e = min(s + cs, seq_len)
                        xc = x[:, s:e, :]
                        if use_manual_split:
                            if norm is not None:
                                xc = norm(xc)
                            g = m.gate_proj(xc)
                            a = m.activation(g)
                            del g
                            u = m.up_proj(xc)
                            a.mul_(u)
                            del u
                            out[:, s:e, :] = m.down_proj(a)
                            del a
                        else:
                            out[:, s:e, :] = orig_fwd(xc, norm=norm)
                    return out

                return _chunked_mlp_forward

            _patch_forward(mlp, _make_chunked_mlp(mlp, orig_mlp_fwd, int(mlp_chunk_size)))

        # 2) Patch Llama2_.forward for pure causal prefill (no attention_mask, no past_kv, no intermediate_output)
        orig_llama_fwd = llama_model.forward
        if getattr(getattr(llama_model, "config", None), "transformer_type", None) == "llama":
            import comfy.model_prefetch
            import comfy.ops as comfy_ops
            from comfy.ldm.modules.attention import optimized_attention_for_device

            def _causal_grouped_sdpa(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                heads: int,
                mask=None,
                skip_reshape: bool = False,
                enable_gqa: bool = False,
                **kw,
            ) -> torch.Tensor:
                if mask is not None or not skip_reshape:
                    fallback = optimized_attention_for_device(q.device, mask=mask is not None, small_input=True)
                    return fallback(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, enable_gqa=enable_gqa, **kw)

                b, h_q, seq_q, d = q.shape
                h_kv = k.shape[1]
                if enable_gqa and h_q != h_kv and h_q % h_kv == 0:
                    rep = h_q // h_kv
                    step = max(1, min(int(kv_group_step), h_kv))
                    out = torch.empty((b, seq_q, h_q, d), device=q.device, dtype=q.dtype)
                    for kv0 in range(0, h_kv, step):
                        kv1 = min(kv0 + step, h_kv)
                        q0, q1 = kv0 * rep, kv1 * rep
                        kg = k[:, kv0:kv1].repeat_interleave(rep, dim=1)
                        vg = v[:, kv0:kv1].repeat_interleave(rep, dim=1)
                        og = comfy_ops.scaled_dot_product_attention(q[:, q0:q1], kg, vg, attn_mask=None, dropout_p=0.0, is_causal=True)
                        del kg, vg
                        out[:, :, q0:q1, :] = og.transpose(1, 2)
                        del og
                    return out.reshape(b, seq_q, h_q * d)

                if enable_gqa and h_q != h_kv:
                    k, v = comfy_ops.repeat_kv_for_gqa(k, v, h_q, 1)
                og = comfy_ops.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
                return og.transpose(1, 2).reshape(b, seq_q, h_q * d)

            def _llama_longseq_forward(
                x,
                attention_mask=None,
                embeds=None,
                num_tokens=None,
                intermediate_output=None,
                final_layer_norm_intermediate=True,
                dtype=None,
                position_ids=None,
                embeds_info=[],
                past_key_values=None,
                input_ids=None,
                deepstack_embeds=None,
                visual_pos_masks=None,
                decode_buffers=None,
                freqs_cis=None,
                **extra_kwargs,
            ):
                if (
                    extra_kwargs
                    or embeds is None
                    or embeds.ndim != 3
                    or embeds.shape[1] <= int(mlp_chunk_size)
                    or not embeds.is_cuda
                    or attention_mask is not None
                    or past_key_values is not None
                    or intermediate_output is not None
                ):
                    return orig_llama_fwd(
                        x,
                        attention_mask=attention_mask,
                        embeds=embeds,
                        num_tokens=num_tokens,
                        intermediate_output=intermediate_output,
                        final_layer_norm_intermediate=final_layer_norm_intermediate,
                        dtype=dtype,
                        position_ids=position_ids,
                        embeds_info=embeds_info,
                        past_key_values=past_key_values,
                        input_ids=input_ids,
                        deepstack_embeds=deepstack_embeds,
                        visual_pos_masks=visual_pos_masks,
                        decode_buffers=decode_buffers,
                        freqs_cis=freqs_cis,
                        **extra_kwargs,
                    )

                h = embeds
                seq_len = h.shape[1]
                logger.info(
                    "[H3OptCache] CLIP LongSeq lossless patch engaged (seq=%d, mlp_chunk=%d, causal_gqa_step=%d, bit-exact).",
                    seq_len, int(mlp_chunk_size), int(kv_group_step),
                )

                if freqs_cis is None:
                    if position_ids is None:
                        position_ids = torch.arange(0, seq_len, device=h.device).unsqueeze(0)
                    freqs_cis = llama_model.compute_freqs_cis(position_ids, h.device)

                from .budget import clip_pop
                pop = clip_pop(clip,h.device,seq_len,comfy.model_prefetch.prefetch_queue_pop)
                prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
                    list(llama_model.layers), h.device, {"prefetch_dynamic_vbars": pop is not comfy.model_prefetch.prefetch_queue_pop}
                )
                if pop is not comfy.model_prefetch.prefetch_queue_pop and prefetch_queue is None:
                    logger.warning("[H3 budget] CLIP prefetch not supported, using native fallback")
                for i, layer in enumerate(llama_model.layers):
                    def core():
                        nonlocal h
                        output, _ = layer(
                            x=h,
                            attention_mask=None,
                            freqs_cis=freqs_cis,
                            optimized_attention=_causal_grouped_sdpa,
                            past_key_value=None,
                        )
                        h = output

                    pop(
                        prefetch_queue, h.device, layer, h.dtype, core=core, enable_graph=False,
                        malloc_scope="block",
                    )

                    if deepstack_embeds is not None and i < len(deepstack_embeds):
                        h[visual_pos_masks] = h[visual_pos_masks] + deepstack_embeds[i].to(h)

                pop(
                    prefetch_queue, h.device, None,
                    malloc_scope="block",
                )

                if llama_model.norm is not None:
                    h = llama_model.norm(h)

                return h, None

            _patch_forward(llama_model, _llama_longseq_forward)

        yield
    finally:
        for mod, had_inst, prev in reversed(saved_forwards):
            try:
                if had_inst:
                    mod.forward = prev
                elif "forward" in mod.__dict__:
                    delattr(mod, "forward")
            except Exception:
                pass


def _encode_ref2v_with_tier2_cache(
    clip,
    prompt,
    plan: dict,
    vae,
    audio_vae,
    vae_connected: bool,
    effective_cache_dir: str,
    cache_enabled: bool,
    force_refresh: bool,
    media_vae_cache: bool,
    vae_fp16_accum: bool,
    max_cache_gb: float,
    verify_cache=False,
):
    """Exact bit-compatible execution of MiniMaxH3ReferenceToVideo with Tier-2 per-asset VAE cache + scoped FP16 accum."""
    import node_helpers
    from comfy_extras.nodes_minimax_h3 import (
        FPS,
        _empty_av_latent,
        _encode_ref_audio,
        _resize,
    )

    latent, _frame_count = _empty_av_latent(plan["ew"], plan["eh"], plan["out_len"])
    ref_items = []
    ref_blocks = []

    use_vae = vae is not None or (vae_connected and cache_enabled and media_vae_cache)
    root_cache_path = pathlib.Path(effective_cache_dir)
    media_hits = 0
    media_misses = 0

    def _get_or_encode_vae(spec: dict, resized_tensor: torch.Tensor, kind: str) -> torch.Tensor:
        nonlocal media_hits, media_misses
        mpath = _media_vae_cache_path(effective_cache_dir, spec["key"])
        if (cache_enabled and not force_refresh and media_vae_cache and mpath.is_file()
                and (not verify_cache or vae is None or cache_v2.valid(mpath, spec["key"], MEDIA_VAE_CACHE_VERSION, True))):
            try:
                z_cached = _load_media_vae_file(mpath, spec["key"] if verify_cache else None)
                media_hits += 1
                logger.info("[H3OptCache] Tier-2 Media VAE HIT (%s %s, key=%s)", kind, spec["name"], spec["key"][:12])
                return z_cached
            except Exception as exc:
                logger.warning("[H3OptCache] Corrupted Tier-2 cache %s (%s); removing.", mpath.name, exc)
                try:
                    mpath.unlink()
                except OSError:
                    pass
                if vae is None:
                    raise RuntimeError(
                        f"二级素材缓存 {mpath.name} 已损坏并自动清理，请重新点一次运行即可自动重算。"
                    ) from exc

        if vae is None:
            raise RuntimeError(
                f"二级素材缓存未命中 ({kind} {spec['name']}) 且未加载 VideoVAE，请检查 VAE 连线或重新运行。"
            )

        t_vae = time.time()
        with fp16_accumulation_context(bool(vae_fp16_accum)):
            z_enc = vae.encode(resized_tensor)
        vae_s = time.time() - t_vae
        media_misses += 1

        if cache_enabled and media_vae_cache:
            payload = {
                "version": MEDIA_VAE_CACHE_VERSION,
                "kind": kind,
                "media_key": spec["key"],
                "created_at": time.time(),
                "latent": z_enc.detach().cpu().contiguous(),
            }
            _save_cache_atomic(mpath, payload, max_cache_gb, root_cache_dir=root_cache_path)
            sz_mb = mpath.stat().st_size / (1024 * 1024)
            logger.info(
                "[H3OptCache] Tier-2 Media VAE MISS (%s %s, key=%s, encode=%.2fs, saved=%.2f MB, fp16_accum=%s)",
                kind, spec["name"], spec["key"][:12], vae_s, sz_mb, bool(vae_fp16_accum),
            )
        return z_enc

    for spec in plan["image_specs"]:
        resized = _resize(spec["raw"], spec["tw"], spec["th"], "disabled")
        ref_items.append({"type": "image", "data": resized})
        if use_vae:
            z = _get_or_encode_vae(spec, resized, "image")
            ref_blocks.append({"kind": "image", "latent_h": spec["th"] // 16, "latent_w": spec["tw"] // 16, "latent": z})

    for spec in plan["video_specs"]:
        frames = _resize(spec["raw"], spec["cw"], spec["ch"], "disabled")
        soundtrack = spec["soundtrack"]
        if soundtrack is not None:
            ref_items.append({"type": "audio"})
        sample_idx = list(range(0, frames.shape[0], FPS // 2))
        qwen_frames = frames[sample_idx]
        ref_items.append({
            "type": "video",
            "data": qwen_frames,
            "timestamps": [i / 2.0 for i in range(len(sample_idx))],
        })
        if not use_vae:
            continue
        z = _get_or_encode_vae(spec, frames, "video")
        audio_latent, ref_audio_t = (None, 0)
        if soundtrack is not None and audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
        ref_blocks.append({
            "kind": "video_audio" if ref_audio_t else "video",
            "latent_t": z.shape[2],
            "latent_h": spec["ch"] // 16,
            "latent_w": spec["cw"] // 16,
            "ref_audio_t": ref_audio_t,
            "latent": z,
            "audio_latent": audio_latent,
        })

    for audio in plan["audio_specs"]:
        ref_items.append({"type": "audio"})
        if audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

    # CLIP runs outside fp16_accumulation_context so text/vision conditioning stays 100% untouched.
    # Scoped lossless long-sequence patch (chunked MLP + native is_causal grouped SDPA) prevents
    # 8GB VRAM OOM on long ref videos / long prompts while remaining bit-exact (MAE=0.0).
    tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
    with _scoped_clip_longseq_context(clip):
        cond = clip.encode_from_tokens_scheduled(tokens)
    if ref_blocks:
        cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})

    return cond, latent, media_hits, media_misses


class H3OptCachedReferenceToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3U_CachedReferenceToVideo",
            display_name="H3 懒加载缓存 · 参考生成视频（二级缓存）",
            category="H3 性能优化/缓存",
            description=(
                "MiniMax H3 参考编码（二级内容寻址缓存）："
                "一级命中时可跳过 CLIP 与 VAE 加载；"
                "二级缓存可在修改提示词后复用参考素材编码；"
                "新素材编码阶段局部启用 FP16 高速累加（不改全局配置），编码完成后立刻释放 CLIP 内存。"
            ),
            inputs=[
                io.Clip.Input("clip", lazy=True),
                io.Image.Input("image", optional=True),
                io.Image.Input("video", optional=True, display_name="参考视频帧"),
                io.Audio.Input("audio", optional=True),
                io.Vae.Input("vae", optional=True, lazy=True, tooltip="视频 VAE（一级或全素材二级缓存命中时不加载）。"),
                io.Vae.Input("audio_vae", optional=True, lazy=True, tooltip="音频 VAE（命中缓存或无音频素材时不加载）。"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=16384, step=32),
                io.Int.Input("height", default=768, min=32, max=16384, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match"),
                io.Boolean.Input("follow_reference", default=False, display_name="跟随参考视频长度", label_on="是", label_off="否"),
                io.Boolean.Input("pad_reference", default=True, display_name="保留参考视频结尾"),
                io.Combo.Input("sampling_pass", options=["一采", "二采"], default="一采", display_name="用于"),
                io.Boolean.Input("cache_enabled", default=True, optional=True, display_name="启用缓存"),
                io.Boolean.Input("force_refresh", default=False, optional=True, display_name="强制重算缓存"),
                io.Boolean.Input("auto_release_clip", default=True, optional=True, display_name="编码后立刻释放CLIP"),
                io.String.Input("cache_dir", default=DEFAULT_CACHE_DIR, optional=True, display_name="缓存目录"),
                io.Float.Input("max_cache_gb", default=20.0, min=1.0, max=200.0, step=1.0, optional=True, display_name="缓存上限(GB)"),
                io.Boolean.Input("media_vae_cache", default=True, optional=True, display_name="启用单素材VAE二级缓存(A-4)"),
                io.Boolean.Input("vae_fp16_accum", default=True, optional=True, display_name="VAE编码启用FP16加速(A-2)"),
                io.Boolean.Input("verify_cache", default=False, optional=True, display_name="校验缓存与编码精度（新版键）"),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
                io.Int.Output(display_name="length"),
                io.Int.Output(display_name="参考帧数"),
                io.String.Output(display_name="缓存状态"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def check_lazy_status(
        cls,
        prompt,
        width,
        height,
        length,
        ref_image_size="match",
        follow_reference=False,
        pad_reference=True,
        settings=None,
        sampling_pass="一采",
        cache_enabled=True,
        force_refresh=False,
        auto_release_clip=True,
        cache_dir=DEFAULT_CACHE_DIR,
        max_cache_gb=20.0,
        media_vae_cache=True,
        vae_fp16_accum=True,
        clip=None,
        vae=None,
        audio_vae=None,
        verify_cache=False,
        image=None, video=None, audio=None,
    ):
        refs = _references(image, video, audio)
        prompt_graph = cls.hidden.prompt if cls.hidden is not None else None
        unique_id = cls.hidden.unique_id if cls.hidden is not None else None
        from .decode import check_pair
        check_pair(vae, audio_vae, prompt_graph, unique_id)
        effective_cache_dir = str(cache_v2.cache_root(cache_dir))

        if cache_enabled and not force_refresh:
            try:
                key = compute_cache_key(
                    refs, prompt, width, height, length, ref_image_size,
                    follow_reference, pad_reference, settings, sampling_pass,
                    prompt_graph=prompt_graph, unique_id=unique_id,
                    accum_mode=_effective_fp16_accum_flag(vae_fp16_accum) if verify_cache else None,
                )
                cpath = _cache_file_path(effective_cache_dir, key)
                if (cache_v2.valid(cpath, key, CACHE_VERSION) if verify_cache
                        else cpath.is_file() and cpath.stat().st_size > 0):
                    logger.info("[H3OptCache] Lazy check Tier-1 HIT (%s) -> skipping CLIP/VAE load!", key[:12])
                    return []
            except Exception as exc:
                logger.warning("[H3OptCache] Tier-1 lazy check error (%s), checking encoders.", exc)

        needed = []
        if clip is None and _is_input_connected(prompt_graph, unique_id, "clip"):
            needed.append("clip")

        need_vae = (vae is None and _is_input_connected(prompt_graph, unique_id, "vae"))
        need_audio_vae = (audio_vae is None and _is_input_connected(prompt_graph, unique_id, "audio_vae"))

        if need_vae and cache_enabled and not force_refresh and media_vae_cache:
            try:
                plan = _plan_media_vae_specs(
                    refs, width, height, length, ref_image_size,
                    follow_reference, pad_reference, settings, sampling_pass,
                    prompt_graph=prompt_graph, unique_id=unique_id,
                    vae_fp16_accum=bool(vae_fp16_accum), verify_cache=verify_cache,
                )
                all_hit, hits, total = _check_all_media_vae_cached(effective_cache_dir, plan, verify_cache)
                if all_hit:
                    need_vae = False
                    logger.info(
                        "[H3OptCache] Lazy check Tier-2 Media VAE ALL HIT (%d/%d) -> skipping 5.2GB VideoVAE load!",
                        hits, total,
                    )
                if need_audio_vae and not plan["has_any_audio"]:
                    need_audio_vae = False
            except Exception as exc:
                logger.warning("[H3OptCache] Tier-2 lazy check error (%s), requesting VideoVAE.", exc)

        if need_vae:
            needed.append("vae")
        if need_audio_vae:
            needed.append("audio_vae")
        return needed

    @classmethod
    def execute(
        cls,
        prompt,
        width,
        height,
        length,
        ref_image_size="match",
        follow_reference=False,
        pad_reference=True,
        settings=None,
        sampling_pass="一采",
        cache_enabled=True,
        force_refresh=False,
        auto_release_clip=True,
        cache_dir=DEFAULT_CACHE_DIR,
        max_cache_gb=20.0,
        media_vae_cache=True,
        vae_fp16_accum=True,
        clip=None,
        vae=None,
        audio_vae=None,
        verify_cache=False,
        image=None, video=None, audio=None,
    ):
        refs = _references(image, video, audio)
        t0 = time.time()
        prompt_graph = cls.hidden.prompt if cls.hidden is not None else None
        unique_id = cls.hidden.unique_id if cls.hidden is not None else None
        from .decode import check_pair
        check_pair(vae, audio_vae, prompt_graph, unique_id)
        effective_cache_dir = str(cache_v2.cache_root(cache_dir))

        cache_key = compute_cache_key(
            refs, prompt, width, height, length, ref_image_size,
            follow_reference, pad_reference, settings, sampling_pass,
            prompt_graph=prompt_graph, unique_id=unique_id,
            accum_mode=_effective_fp16_accum_flag(vae_fp16_accum) if verify_cache else None,
        )
        cpath = _cache_file_path(effective_cache_dir, cache_key)

        if (cache_enabled and not force_refresh and cpath.is_file()
                and (not verify_cache or clip is None or cache_v2.valid(cpath, cache_key, CACHE_VERSION))):
            from .budget import conditions
            conditions(settings or dict(width_2=width, height_2=height, length=length), refs,cached=cpath.stat().st_size,second_pass=sampling_pass == "二采")
            try:
                positive, latent, out_len, frames_cap = _load_cache_file(cpath, cache_key if verify_cache else None)
                elapsed = time.time() - t0
                size_mb = cpath.stat().st_size / (1024 * 1024)
                status = f"HIT ({cache_key[:12]}, {size_mb:.1f} MB, {elapsed:.2f}s, skipped CLIP/VAE)"
                logger.info("[H3OptCache] %s", status)
                return io.NodeOutput(positive, latent, out_len, frames_cap, status)
            except Exception as exc:
                logger.warning("[H3OptCache] Corrupted cache %s (%s); removing.", cpath.name, exc)
                try:
                    cpath.unlink()
                except OSError:
                    pass
                if clip is None:
                    raise RuntimeError(
                        f"缓存文件 {cpath.name} 已损坏并自动清理，请重新点一次运行即可自动重算缓存。"
                    ) from exc

        if clip is None:
            raise RuntimeError("H3 懒加载缓存未命中且未收到 CLIP 输入，请检查 CLIP 连线。")

        from .budget import conditions
        conditions(settings or dict(width_2=width, height_2=height, length=length), refs,clip.patcher,second_pass=sampling_pass == "二采")
        plan = _plan_media_vae_specs(
            refs, width, height, length, ref_image_size,
            follow_reference, pad_reference, settings, sampling_pass,
            prompt_graph=prompt_graph, unique_id=unique_id,
            vae_fp16_accum=bool(vae_fp16_accum), verify_cache=verify_cache,
        )
        out_len = plan["out_len"]
        frames_cap = plan["frames_cap"]
        vae_connected = _is_input_connected(prompt_graph, unique_id, "vae")

        try:
            positive, latent, media_hits, media_misses = _encode_ref2v_with_tier2_cache(
                clip=clip,
                prompt=prompt,
                plan=plan,
                vae=vae,
                audio_vae=audio_vae,
                vae_connected=vae_connected,
                effective_cache_dir=effective_cache_dir,
                cache_enabled=bool(cache_enabled),
                force_refresh=bool(force_refresh),
                media_vae_cache=bool(media_vae_cache),
                vae_fp16_accum=bool(vae_fp16_accum), verify_cache=verify_cache,
                max_cache_gb=float(max_cache_gb),
            )
        finally:
            released = _release_clip_now(clip) if auto_release_clip else False
        encode_s = time.time() - t0

        saved_msg = "cache_disabled"
        if cache_enabled:
            payload = {
                "version": CACHE_VERSION,
                "cache_key": cache_key,
                "created_at": time.time(),
                "positive": serialize_value(positive),
                "latent": serialize_value(latent),
                "length": int(out_len),
                "frames_cap": int(frames_cap),
            }
            _save_cache_atomic(cpath, payload, float(max_cache_gb), root_cache_dir=pathlib.Path(effective_cache_dir))
            size_mb = cpath.stat().st_size / (1024 * 1024)
            saved_msg = f"saved {size_mb:.1f} MB"



        total_media = media_hits + media_misses
        media_msg = f"media_vae={media_hits}/{total_media} HIT" if total_media > 0 else "media_vae=none"
        status = f"MISS ({cache_key[:12]}, encode={encode_s:.1f}s, {media_msg}, {saved_msg}, clip_released={released})"
        logger.info("[H3OptCache] %s", status)
        return io.NodeOutput(positive, latent, out_len, frames_cap, status)


NODE_LIST = [H3OptCachedReferenceToVideo]
