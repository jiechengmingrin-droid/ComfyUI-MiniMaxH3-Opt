"""Only patch this model clone. Validate contracts before the first allocation."""
import inspect
import logging
import types
import weakref

import torch
from .tiles import active, Limited, Stripes

log = logging.getLogger("H3Unified")
MiB = 1 << 20


def install_blocks(model, stage):
    patches = model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    old = [patches.get(("double_block", i)) for i in range(50)]
    if not all(callable(p) for p in old):
        return
    configured = False
    try:
        configure(model, old, stage)
        configured = True
    except (AttributeError, ImportError, TypeError, KeyError, ValueError, RuntimeError, OSError) as e:
        log.warning("[H3 Unified] original H3 compatibility route: %s", e)
    has_patches = bool(model.patches)
    for i, fn in enumerate(old):
        model.set_model_patch_replace(wrap(i, fn, configured, has_patches), "dit", "double_block", i)


def wrap(i, fn, configured, has_patches):
    def run(args, extra):
        session = active.get()
        if session is None:
            return fn(args, extra)
        session.block = i
        if not i:
            session.n = len(args["img"])
            session.patched = has_patches
            if not configured or not session.route:
                # Third-party forwards retain their native contract. Check
                # the actual allocation at the first safe block boundary.
                from . import budget
                x=args["img"]
                if x.is_cuda and x.ndim==2 and x.shape[1]==5376:
                    room=budget.snapshot(x.device)
                    budget.host_check(session.stage,room)
                    need=session.n*7168*x.element_size()
                    if need>room.gpu:
                        budget.stop(session.stage,"原生注意力显存",need,room.gpu)
                session.route="均衡"
                session.reason=f"{session.n} 行 · 原生兼容，保留补丁"
                session.tick("原生",True)
            if session.stripes:
                log.info("[H3 Unified] %d rows, %s, fusion_candidate=%s", session.n,
                         session.stripes.__name__, session.fast is not None)
        if not session.stripes and (i in (0,49) or i % 5 == 0):
            session.mode = "原生"
            session.tick("计算中")
        return fn(args, extra)
    return run


def regular_runner(blocks, base, threshold):
    """Limit new file-backed pins only when under pressure or RAM is below margin."""
    import psutil
    from .scope import make_run_blocks
    from comfy.ldm.minimax.model import MiniMaxH3Model
    if getattr(blocks, "__func__", None) is not MiniMaxH3Model._run_blocks:
        raise ValueError("custom block runner")
    inspect.signature(blocks).bind(None, None, None, None, None)
    def run(h, t_emb, mod_segments, layout, transformer_options):
        args = (h, t_emb, mod_segments, layout, transformer_options)
        s = active.get()
        if (s is None or h.ndim != 2 or h.shape[1] != 5376 or
                h.dtype != torch.bfloat16 or not h.is_cuda or torch.is_grad_enabled()):
            return blocks(*args)
        try:
            state = base().dynamic_pins[h.device]
            plan = getattr(s, "plan", None)
            light = (len(h) <= threshold and plan is not None
                     and not plan.host and not getattr(s, "transient", False))
            min_ram = max(4608 * MiB, psutil.virtual_memory().total // 5) if light else None
            runner = make_run_blocks(blocks, state, min_ram=min_ram)
            size = state["weights-fast"][3]
            start = size[0] // MiB
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, ImportError) as e:
            log.warning("[H3 Unified] retaining original prefetch: %s", e)
            return blocks(*args)
        result = runner(*args)
        tag = f"floor={min_ram // MiB}MiB" if min_ram is not None else "locked"
        log.info("[H3 Unified] regular rows=%d pins=%d->%d MiB (%s)", len(h), start, size[0] // MiB, tag)
        return result
    return run


def configure(model, old, stage):
    from dataclasses import replace
    from . import budget
    first = stage=="一采"
    threshold = 60000 if first else 78000
    patched = bool(model.patches)
    import comfy, comfy.model_prefetch as pf
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy_aimdo import control
    from . import scope, longseq_nodes
    if not model.is_dynamic() or not model.fast_disk:
        raise ValueError("dynamic fast disk unavailable")
    for i, fn in enumerate(old):
        inspect.signature(fn).bind({}, {})
        d = inspect.getclosurevars(fn).nonlocals
        block, sp = d["block"], d["sparse_patch"]
        if (fn.__module__ != longseq_nodes.__name__ or fn.__name__ != "block_patch"
                or d["block_index"] != i or not d["streaming_inplace_ffn"]
                or d["min_tokens"] != threshold or not d["auto_threshold_enabled"]
                or block.attn.heads != 56 or block.attn.head_dim != 128
                or d["sparse_head_chunks"] not in ((4, 8) if first else (8, 14)) or d["dense_head_chunks"] != (8 if first else 14)
                or d["qkv_token_chunk"] != 4096 or d["ffn_token_chunk"] != 2560
                or type(sp).__name__ != "FineSinkSparseAttnPatch" or sp.vsa or sp.spark_attn
                or sp.sink_conditioning == "text_and_audio"):
            raise ValueError("outside supported H3 profile")
        inspect.signature(sp.sol_attn_chunked).bind(None,None,0,7,None,None,sink_blocks=[],sink_q=[],rope_eps=0)
        profile = (d["dense_head_chunks"],d["sparse_head_chunks"],id(sp))
        if i and profile != prev_profile:
            raise ValueError("mixed block profile")
        prev_profile = profile
    dense, sparse = 56//profile[0],56//profile[1]
    fk, bk = "diffusion_model.forward", "diffusion_model._run_blocks"
    forward, blocks = model.get_model_object(fk), model.get_model_object(bk)
    if (getattr(forward, "__func__", None) is not MiniMaxH3Model.forward
            or getattr(blocks, "__func__", None) is not MiniMaxH3Model._run_blocks):
        raise ValueError("custom model forward")
    inspect.signature(blocks).bind(None,None,None,None,None)
    inspect.signature(forward).bind(None,None,None,minimax_payload=None)
    if not callable(control.set_simple_vram_headroom) or not callable(control.get_simple_vram_headroom):
        raise ValueError("headroom unavailable")
    if not callable(getattr(pf,"malloc_graph_recording",None)):
        raise ValueError("Comfy allocation state unavailable")
    view = scope.Overlay(pf, malloc_graph_enabled=lambda device: False)
    eager = types.MethodType(scope.local(forward.__func__, comfy=scope.Overlay(comfy, model_prefetch=view)), forward.__self__)
    # Keep the native FP32 projection and exact CUDA cast. In the normal
    # embedder the projection and its full BF16 copy coexist. The second
    # forward can no longer fit that pair after the preview and KV cache.
    ek = "diffusion_model._embed_and_pack"
    embed = model.get_model_object(ek)
    if getattr(embed, "__func__", None) is not MiniMaxH3Model._embed_and_pack:
        raise ValueError("custom embedder")
    inspect.signature(embed).bind(None,None,None,None,None,None)
    if "video_patch_proj" not in embed.__func__.__code__.co_names:
        raise ValueError("projection changed")
    base = weakref.ref(model.model)
    regular = regular_runner(blocks, base, threshold)
    fast = None
    dense_backend=None
    if not patched and sp.topk_ratio == 0 and not sp.vsa and not sp.spark_attn:
        try:
            from . import compute
            compute.check_backend()
            dense_backend=compute
            if sparse==7:
                fast=compute
        except Exception as e:
            log.warning("[H3 Unified] native projections: %s", e)

    def run(h, t_emb, mod_segments, layout, transformer_options):
        s = active.get()
        args = (h, t_emb, mod_segments, layout, transformer_options)
        if not getattr(s, "bounded",False):
            # The dense workspace and SOL partition are independent. Keep
            # native prefetch and allocator, with no host stripes here.
            if s is None or not getattr(s,"plan",None) or s.plan.host:
                return regular(*args)
            policy=getattr(s,"compute_plan",None)
            s.dense_backend=dense_backend if policy and policy.dense else None
            s.fast=fast if len(h)>threshold else None
            try:
                return regular(*args)
            finally:
                s.fast=s.dense_backend=None
        if (h.shape != (s.n,5376) or h.dtype!=torch.bfloat16 or not h.is_cuda):
            raise RuntimeError("H3 分组调度输入与预检不一致，已在写入 K/V 前停止")
        budget.host_check(stage,budget.snapshot(),len(h)*128*h.element_size()*max(s.plan.dense_host,s.plan.sparse_host if fast else 0))
        try:
            state = base().dynamic_pins[h.device]
            runner = scope.make_run_blocks(blocks, state)
        except (KeyError, TypeError, AttributeError, ValueError, ImportError) as exc:
            raise RuntimeError("H3 限峰低锁页预取不可用，已停止") from exc
        torch.cuda.synchronize(h.device)
        release(h.device)
        torch.cuda.empty_cache()
        s.stripes = Limited if d["sparse_head_chunks"] == 8 else Stripes
        s.fast = fast
        try:
            log.info("[H3 Unified] weights-fast=%d MiB, scoped=%s, peak=%d MiB",
                     state['weights-fast'][3][0]//MiB if runner is not blocks else -1,
                     runner is not blocks, torch.cuda.max_memory_allocated()//MiB)
            return runner(*args)
        finally:
            s.host = s.fast = s.stripes = None

    def release(device):
        vbar = getattr(base(), "dynamic_vbars", {}).get(device)
        if vbar is not None and callable(getattr(vbar,"free_memory",None)):
            size = int(vbar.loaded_size())
            if size:
                vbar.free_memory(size)

    def bounded_embed(video_x, audio_x, context, layout, payload, transformer_options):
        s = active.get()
        args = (video_x, audio_x, context, layout, payload, transformer_options)
        if (not getattr(s, "bounded", False) or context.dtype != torch.bfloat16
                or not video_x.is_cuda or torch.is_grad_enabled()):
            return embed(*args)
        layer = embed.__self__.video_patch_proj
        def project(rows):
            budget.host_check(stage,budget.snapshot(),len(rows)*5376*2)
            torch.cuda.synchronize(rows.device)
            release(rows.device)
            torch.cuda.empty_cache()
            available=budget.snapshot(rows.device).gpu
            peak=len(rows)*5376*4+min(len(rows),4096)*5376*2
            if available<peak:
                budget.stop(stage,"投影显存",peak,available)
            full = layer(rows)
            s.highwater=max(s.highwater,torch.cuda.memory_allocated(rows.device))
            if full.dtype != torch.float32 or full.ndim != 2 or full.size(1) != 5376:
                raise RuntimeError("H3 非预期投影形状或精度")
            host = torch.empty(full.shape, dtype=context.dtype, device="cpu")
            for i in range(0, len(full), 4096):
                # Synchronous copy keeps the host slice alive and preserves
                # both projection order and native device-side BF16 rounding.
                host[i:i+4096].copy_(full[i:i+4096].to(context.dtype))
            del full
            torch.cuda.empty_cache()
            log.info("[H3 Unified] full FP32 projection, staged cast %.1f MiB",host.nbytes/MiB)
            return host.to(rows.device)
        view = scope.Overlay(embed.__self__, video_patch_proj=project)
        return embed.__func__(view,*args)

    def scoped(*args, **kwargs):
        s = active.get()
        payload = kwargs.get("minimax_payload") or (args[4] if len(args)>4 else None) or {}
        if s is None or torch.is_grad_enabled():
            return forward(*args, **kwargs)
        x = args[0] if args else kwargs["x"]
        context = args[2] if len(args)>2 else kwargs["context"]
        if not x[0].is_cuda or context.dtype!=torch.bfloat16 or x[0].ndim!=5:
            return forward(*args, **kwargs)
        layout = payload.get("layout")
        t,y,z = x[0].shape[2:]
        signature=(context.shape[1],t,y+y%2,z+z%2,x[1].shape[-1])
        if getattr(layout,"signature",None)!=signature:
            from comfy.ldm.minimax.model import PackedLayout
            layout=PackedLayout(*signature,keyframes=payload.get("keyframes"),refs=payload.get("refs"))
        device = x[0].device
        rows = layout.seq_len
        raw = budget.snapshot(device)
        patcher = getattr(base(),"current_patcher",None)
        estimate = getattr(patcher,"get_free_memory",None)
        if callable(estimate):
            reclaim = max(0,int(estimate(device))-raw.gpu)
        else:
            vbar = getattr(base(),"dynamic_vbars",{}).get(device)
            reclaim = int(vbar.loaded_size()) if callable(getattr(vbar,"loaded_size",None)) and callable(getattr(vbar,"free_memory",None)) else 0
        room = raw
        pin_state = getattr(base(),"dynamic_pins",{}).get(device,{})
        pins = sum(p[3][0] for k,p in pin_state.items() if k.startswith(("weights","patches")))
        room = replace(room,gpu=min(room.total,room.gpu+reclaim),pins=pins)
        key=(device,signature,rows,len(layout.img_update),context.dtype,patched,stage,dense,sparse)
        same=getattr(s,"completed_key",None)==key
        previous=getattr(s,"plan",None) if same else None
        transient=bool(previous and getattr(s,"transient",False))
        recorded=pf.malloc_graph_recording() and not transient
        # An idle layer boundary is the only safe place to retire pinned
        # weights. Never touch active K/V, LoRA patches or other models.
        wf_bytes = pin_state["weights-fast"][3][0] if "weights-fast" in pin_state else 0
        if (recorded or transient or previous is not None) and wf_bytes > 0:
            import psutil
            target = max(2048 * MiB, psutil.virtual_memory().total // 12)
            if room.ram < target:
                free = budget._reclaim_ram("采样续步", target, room.ram)
                trim = getattr(patcher, "partially_unload_ram", None)
                if free < target and callable(trim):
                    torch.cuda.synchronize(device)
                    retired = trim(min(target - free, wf_bytes), subsets=["weights-fast"])
                    if retired:
                        log.info("[H3 dispatch] fast weights retired=%d MiB", retired // MiB)
                pins = sum(p[3][0] for k, p in pin_state.items() if k.startswith(("weights", "patches")))
                room = replace(room, ram=psutil.virtual_memory().available, pins=pins)
        if transient:
            # No recorded graph to reuse. Recheck the next active allocation
            # after retiring optional VBAR pages at the completed boundary.
            torch.cuda.synchronize(device)
            release(device)
            torch.cuda.empty_cache()
            raw=budget.snapshot(device)
            room=replace(raw,pins=pins)
        if budget.reusable(room,previous,same,recorded):
            plan=previous
            log.info("[H3 budget] %s native workspace reused, free=%d MiB",stage,room.gpu//MiB)
        else:
            observed=getattr(s,"observed",0) if same else 0
            if previous and previous.host and room.gpu<previous.peak:
                # At the forward boundary all transfers have retired and
                # no K/V writes are in flight. Never free a live workspace.
                torch.cuda.synchronize(device)
                release(device)
                torch.cuda.empty_cache()
                fresh=budget.snapshot(device)
                log.info("[H3 budget] recheck GPU=%d->%d MiB",room.gpu//MiB,fresh.gpu//MiB)
                room=replace(fresh,pins=pins)
            plan=budget.sample(room,rows,len(layout.img_update),context.element_size(),threshold,
                               dense,sparse,True,patched,previous,observed)
        if previous is None or bool(previous.host)!=bool(plan.host):
            s.compute_plan=None
            s.transient=False
            s.short_fusion=False
            s.qkv_room=0
            if not patched and not plan.host:
                import os
                disabled=frozenset(os.getenv("H3_DISABLE_ACCEL","").lower().split(","))
                short=rows<=threshold
                policy=budget.compute_plan(raw,plan,rows,context.element_size(),dense,short,
                                           dense_backend is not None and rows>sp.min_tokens,disabled)
                s.compute_plan=policy
                s.transient=short and policy.dense and "transient" not in disabled
                s.short_fusion=short
                s.qkv_room=policy.cache
                log.info("[H3 dispatch] %s rows=%d native_SOL=%s dense_groups=%s qkv=%d MiB raw=%d MiB flags=%s",
                         stage,rows,short,policy.dense,policy.cache//MiB,raw.gpu//MiB,policy)
        s.key=key
        s.n,s.route,s.plan,s.patched = rows,plan.mode,plan,patched
        s.reason = f"{rows} 行 · {plan.reason}"
        if getattr(s,"reused",False) and rows<=threshold:
            s.reason=f"{rows} 行 · 短序列权重已复用"+("（补丁兼容）" if patched else "")
        log.info("[H3 budget] %s %s %s video=%d peak=%d GPU=%d reclaim=%d RAM=%d pin=%d MiB patches=%s",
                 stage,s.route,s.reason,len(layout.img_update),plan.peak//MiB,room.gpu//MiB,
                 reclaim//MiB,room.ram//MiB,pins//MiB,patched)
        s.completed_key=None
        if not plan.host:
            if s.transient:
                if not transient:
                    torch.cuda.synchronize(device)
                    release(device)
                    torch.cuda.empty_cache()
                # Use the same local eager forward as the bounded route,
                # without its host staging or its alternative embedder.
                old=control.get_simple_vram_headroom()
                try:
                    activation=rows*5376*context.element_size()
                    weight_room=min(room.gpu,max(plan.required,plan.peak-activation))
                    control.set_simple_vram_headroom(max(old,weight_room))
                    log.info("[H3 dispatch] transient GPU rows=%d target=%d MiB",rows,weight_room//MiB)
                    out=eager(*args,**kwargs)
                finally:
                    control.set_simple_vram_headroom(old)
            else:
                out=forward(*args, **kwargs)
            s.completed_key=key
            return out
        old = control.get_simple_vram_headroom()
        try:
            s.bounded = True
            # Observe only this request. No global reset of PyTorch peak counters.
            entry=torch.cuda.memory_allocated(device)
            watermark=torch.cuda.max_memory_allocated(device)
            s.highwater=entry
            margin=min(room.gpu,max(plan.required,plan.peak-512*MiB))
            control.set_simple_vram_headroom(max(old,margin))
            log.info("[H3 budget] step=%d prior=%d live=%d required=%d target=%d dense_host=%d MiB/heads",
                     s.step+1,plan.observed//MiB,entry//MiB,plan.required//MiB,plan.peak//MiB,plan.dense_host)
            out = eager(*args, **kwargs)
            new_peak=torch.cuda.max_memory_allocated(device)
            measured=max(s.highwater, new_peak if new_peak>watermark else entry)
            s.observed=max(measured-entry,plan.observed)
            s.completed_key=key
            log.info("[H3 budget] completed step=%d incremental=%d MiB",s.step+1,s.observed//MiB)
            if s.block == 49:
                import comfy.model_management as mm
                mm.soft_empty_cache()
                release(out[0].device)
                log.info("[H3 Unified] free before AV %.1f MiB", torch.cuda.mem_get_info()[0]/MiB)
            return out
        finally:
            s.bounded = False
            control.set_simple_vram_headroom(old)
    model.add_object_patch(ek, bounded_embed)
    model.add_object_patch(bk, run)
    model.add_object_patch(fk, scoped)
    log.info("[H3 Unified] scoped dispatch ready")
