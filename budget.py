"""Read-only, per-boundary observations. Sizes in bytes, no sticky mode."""
import logging
import shutil
from dataclasses import dataclass
from .cache_v2 import temp_root
import psutil

M = 1 << 20
SCRATCH = temp_root() / "h3-sol-temp"
RESERVE = 4096*M
log = logging.getLogger("H3Unified")

@dataclass(frozen=True)
class Room:
    ram: int
    gpu: int
    total: int
    pins: int
    disk: int

def snapshot(device=None, patcher=None):
    import torch
    free = total = pins = 0
    if getattr(device, "type", None) == "cuda":
        free,total = torch.cuda.mem_get_info(device)
        # Only the unused allocator cache is reusable without model eviction.
        free = min(total, free + max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)))
        # Comfy's patcher includes evictable inactive models across VBARs.
        estimate=getattr(patcher,"get_free_memory",None)
        if callable(estimate):
            free=min(total,max(free,int(estimate(device))))
    if patcher is not None:
        try:
            pins = patcher.pinned_memory_size()
        except (AttributeError, KeyError, TypeError):
            pins = -1
    try:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        disk = shutil.disk_usage(SCRATCH).free
    except OSError:
        disk = 0
    return Room(psutil.virtual_memory().available, free, total, pins, disk)

def announce(stage,mode,reason,room):
    from . import report
    log.info("[H3 budget] %s %s %s | RAM=%d GPU=%d pin=%d disk=%d MiB",stage,mode,reason,
             room.ram//M,room.gpu//M,room.pins//M,room.disk//M)
    report("",stage,mode,reason,"调度")

class BudgetStop(RuntimeError):
    """A pre-allocation refusal, never a signal to retry a failed operation."""

def stop(stage,resource,need,have):
    hint="请释放资源或缩短视频后重试。"
    raise BudgetStop(f"H3 {stage}预检停止，{resource}预计需 {need/M:.0f} MiB，可用 {have/M:.0f} MiB。{hint}")

def _reclaim_ram(stage,need,have,allow_fast_pins=False):
    """Best-effort CPU RAM reclamation before triggering a RAM BudgetStop.

    Order: GC -> inactive execution cache -> inactive model pins -> active execution cache
    -> (when allow_fast_pins=True at a safe boundary) active re-readable weights-fast pins -> soft cache clear.
    """
    if have >= need:
        return have
    import gc
    gc.collect()
    now = psutil.virtual_memory().available
    if now < need:
        try:
            import comfy.memory_management as cmm
            release = getattr(cmm, "extra_ram_release", None)
            if callable(release):
                release(need, free_active=False)
                now = psutil.virtual_memory().available
        except Exception:
            log.debug("[H3 budget] %s RAM inactive cache release skipped", stage, exc_info=True)
    if now < need:
        try:
            import comfy.model_management as mm
            free_pins = getattr(mm, "free_pins", None)
            if callable(free_pins):
                freed = free_pins(need - now, evict_active=False, loaded=False)
                if freed:
                    gc.collect()
                    now = psutil.virtual_memory().available
        except Exception:
            log.debug("[H3 budget] %s inactive pin eviction skipped", stage, exc_info=True)
    if now < need:
        try:
            import comfy.memory_management as cmm
            release = getattr(cmm, "extra_ram_release", None)
            if callable(release):
                release(need, free_active=True)
                gc.collect()
                now = psutil.virtual_memory().available
        except Exception:
            log.debug("[H3 budget] %s RAM active cache release skipped", stage, exc_info=True)
    if now < need and allow_fast_pins:
        try:
            import torch
            import comfy.model_management as mm
            free_model_pins = getattr(mm, "free_model_pins", None)
            if callable(free_model_pins):
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                freed = free_model_pins(need - now, ["weights-fast"], current_prompt=None, active=True)
                if freed:
                    gc.collect()
                    now = psutil.virtual_memory().available
                    log.info("[H3 budget] %s 回收活跃 weights-fast 锁页 %d MiB", stage, freed // M)
        except Exception:
            log.debug("[H3 budget] %s active weights-fast eviction skipped", stage, exc_info=True)
    if now < need and allow_fast_pins:
        try:
            import comfy.model_management as mm
            soft = getattr(mm, "soft_empty_cache", None)
            if callable(soft):
                soft()
            gc.collect()
            now = psutil.virtual_memory().available
        except Exception:
            log.debug("[H3 budget] %s soft_empty_cache skipped", stage, exc_info=True)
    if now > have:
        log.info("[H3 budget] %s RAM 清理后余量: %d -> %d MiB (需 %d MiB)",
                 stage, have // M, now // M, need // M)
    return now

def canvas(settings):
    if not isinstance(settings,dict) or not all(settings.get(k) for k in ("width_2","height_2","length")):
        return 0,0
    w,h,t = (int(settings[k]) for k in ("width_2","height_2","length"))
    rows = ((t-5)//17*5+2)*((h+31)//32)*((w+31)//32)
    return rows,t*w*h*12

def conditions(settings, refs, patcher=None, cached=0, second_pass=False):
    import torch
    device = getattr(patcher,"load_device",None)
    if device is None and torch.cuda.is_initialized():
        device = torch.device("cuda",torch.cuda.current_device())
    room = snapshot(device,patcher)
    rows,output = canvas(settings)
    refs = refs or {}
    count = sum(len(refs.get(k) or []) for k in ("images","videos","audios"))
    raw = sum(v["frames"].nbytes for v in refs.get("videos") or [])
    if rows and second_pass:
        # Lower bound only. References and continuation are resolved in PackedLayout.
        if room.total:
            # Only the target projection is a genuine lower bound here.
            # Conditions and attention layout are known at model entry.
            lower=rows*5376*4
            if lower>room.total:
                stop("二采投影","显存",lower,room.total)
        if room.disk < output+RESERVE and output+3072*M > room.ram:
            stop("输出","临时目录",output+RESERVE,room.disk)
    host_check("条件",room,cached if cached else raw//4,extra=min(raw,512*M))
    announce("条件","轻载" if cached else "均衡",
             ("条件缓存" if cached else "按素材编码")+f" · {count} 项 · 二采画面 {rows} 行",room)

def clip_pop(clip, device, seq, default):
    from .scope import make_pop
    patcher = clip.patcher
    room = snapshot(device,patcher)
    # Pinning all layers can consume the entire system pin budget on a single pass.
    import comfy.model_management as mm
    cap = max(0,getattr(mm,"MAX_PINNED_MEMORY",0))
    reserve = 3072*M + seq*25600*4
    host_check("条件编码",room,seq*25600*4)
    if room.ram < reserve + max(0,cap-room.pins):
        try:
            pop = make_pop(patcher.model.dynamic_pins[device])
        except (KeyError,AttributeError,TypeError,ValueError,ImportError) as exc:
            log.warning("[H3 budget] encoder prefetch unavailable %s",exc)
            host_check("条件编码",room,seq*25600*4,extra=seq*64*128*4)
        else:
            announce("条件","限峰",f"文本视觉 {seq} 行 · 锁页预算不足，保留预取",room)
            return pop
    announce("条件","均衡",f"文本视觉 {seq} 行 · 原生分块",room)
    return default

@dataclass(frozen=True)
class Choice:
    mode: str
    reason: str
    peak: int
    host: int = 0
    required: int = 0
    dense_host: int = 36
    observed: int = 0
    sparse_host: int = 35


def host_check(stage,room,allocation=0,extra=0):
    # Protect system progress, plus the bytes we are about to touch.
    # Pins already reduce available RAM. Do not charge all of them again.
    system=psutil.virtual_memory().total
    floor=min(system//24, system//36 + allocation//4) + allocation
    goal=floor+extra+min(system//16,system//22+max(0,room.pins)//4)
    have=_reclaim_ram(stage,goal,room.ram,allow_fast_pins=False)
    if have<floor:
        # Full safe reclamation (including re-readable weights-fast pins) before hard stop.
        have=_reclaim_ram(stage,max(floor+256*M,goal),have,allow_fast_pins=True)
    if have<floor:
        stop(stage,"RAM",floor,have)
    if have<goal:
        log.info("[H3 budget] %s RAM margin compressed, free=%d floor=%d target=%d MiB",
                 stage,have//M,floor//M,goal//M)
    return have


@dataclass(frozen=True)
class ComputePlan:
    dense: bool
    cache: int
    residual: bool
    affine: bool
    ffn: bool
    codes: bool

def compute_plan(room, plan, rows, item, group, short, eligible, disabled=()):
    """Choose once per recorded layout, independently of the storage tier."""
    h=rows*5376*item
    head=rows*128*item
    # A native dense block keeps full QKV, output and residual. A group
    # keeps its QKV / prequant scratch plus the same output and residual.
    saved=head*(3*56-5*group)
    slack=room.gpu-plan.peak
    # Both migration traces had less than two activations of raw slack;
    # their measured transfers dwarf a contiguous GPU tile join.
    pressure=slack<2*h
    dense=eligible and saved>h and (not short or pressure) and "dense" not in disabled
    cache=0
    if short and not pressure and "qkv" not in disabled:
        cache=min(slack-h,2*h)
    return ComputePlan(dense,cache,"residual" not in disabled,"affine" not in disabled,
                       "ffn" not in disabled,"codes" not in disabled)

def sample(room,rows,video,item,threshold,dense,sparse,can_stage,patched=False,previous=None,observed=0):
    if not 0<video<=rows or min(item,dense,sparse)<=0:
        raise ValueError("invalid H3 packed layout")
    h=rows*5376*item
    head=rows*128*item
    proj=video*5376*4
    # Soft route selection still accounts for other GPU clients, previews
    # and model traffic. Do not make those forecasts allocation requests.
    reserve=(1152 if patched else 896)*M
    ram=host_check("采样",room,extra=min(h//8,room.total//24))
    if rows<=threshold:
        direct=max(proj+video*5376*item,h*2+head*56*4)+reserve
        minimum=max(proj,h+head*56*3)
        if minimum>room.gpu:
            stop("短序列","显存",minimum,room.gpu)
        light=direct+512*M<=room.gpu and ram>4096*M and room.pins<2048*M and not patched
        return Choice("轻载" if light else "均衡","原生短序列"+(" · 补丁兼容" if patched else " · 层内复用按权重检查"),direct,required=minimum)
    group=max(dense*5,sparse*3)
    direct=max(proj+video*5376*item,h+head*(56+group))+reserve
    pool=min(room.gpu,room.total-1792*M)
    if not (previous and previous.host) and (direct+256*M<=pool or not can_stage):
        minimum=max(proj+video*5376*item,h+head*56)
        if minimum>room.gpu:
            stop("原生分头","显存",minimum,room.gpu)
        return Choice("均衡","原生分头 · 保留预取",direct,required=minimum)
    if not can_stage:
        stop("分头兼容路径","显存",direct,room.gpu)
    device_heads=21 if sparse==7 else 28
    # Native FP32 projection + a single BF16 cast tile, then packed
    # activation + video embedding, then attention. They do not coexist.
    cast=min(4096,video)*5376*item
    embedding=h+video*5376*item
    workspace=max(proj+cast,embedding,h+head*(device_heads+group))
    # A completed identical forward gives an incremental allocation
    # observation, not permission to assume last step's buffers still exist.
    target=workspace+reserve
    if previous and observed:
        target=min(target,max(workspace,observed)+cast)
    # Under pressure move additional whole dense groups to pageable RAM.
    # The sparse cache, K/V stream and reduction order are unaffected.
    count=36 if sparse==7 else 28
    if sparse==7 and dense==4 and room.gpu<workspace+reserve and ram>head*44+psutil.virtual_memory().total//12 and (not previous or not observed or room.gpu<max(workspace,observed)+cast+head*8):
        count=44
    # On later calls the measured incremental peak can exceed current
    # free space. Spill complete SOL groups including one group of slack.
    sol=35
    if previous and observed and sparse==7 and dense==4 and not patched:
        for heads in (42,49):
            if observed+head*7 <= room.gpu+head*(sol-35):
                break
            if ram>head*heads+psutil.virtual_memory().total//12:
                sol=heads
    host=max(video*5376*item,head*max(count,sol if sparse==7 else 0))
    # Projection tail or scratch forecasts are not physical minima.
    # Keep actual simultaneous allocations and check again after eviction.
    minimum=max(proj+cast,embedding,h+head*(56-count+dense*3),
                h+head*(device_heads+sparse))
    if minimum>room.gpu:
        stop("分组采样","并存张量显存",minimum,room.gpu)
    host_check("分组暂存",room,host)
    reason=f"分组暂存 {host//M} MiB · "+("沿用已完成步骤" if previous else "分头峰值超预算")
    return Choice("限峰",reason,target,host,minimum,count,observed,sol)


def reusable(room,previous,same_layout,recorded):
    if not (previous and not previous.host and same_layout and recorded):
        return False
    host_check("采样续步",room,extra=min(previous.peak//24,room.total//32))
    # Native allocator retains the graph workspace. Only a transfer tile
    # and new preview/model allocations need fresh space.
    tile=min(previous.peak//16,4096*5376*4)
    if room.gpu<tile:
        stop("采样续步","增量显存",tile,room.gpu)
    return True

def tail(room,need,frame,can_map,compact):
    # Native FFmpeg consumes frames in order. Account for a conversion window,
    # codec workers, audio, and ordinary (non-reclaimable) full-frame storage.
    mux = 2048*M+max(384*M,frame*24)
    # On this host the decoder released 3155–3203 MiB before export.
    # While decoding, account for its residency plus the system reserve.
    # The original unchunked short path used only 700 MiB of decoder
    # pins. Keep its existing 3 GiB reserve instead of forcing a disk pass.
    heavy = compact or need>=4096*M
    # Residency is a preference, not an additional allocation when backed
    # by the file. Keep the full output check for ordinary RAM.
    decode_reserve = (3456+1728 if heavy else 3072)*M
    plain = need+max(decode_reserve,mux)
    prefer = need>=4096*M or room.ram < plain+(512 if heavy else 1024)*M
    if prefer and can_map and room.disk>=need+RESERVE:
        return Choice("限峰","临时目录 FP32 映射",max(mux+frame*8,psutil.virtual_memory().total//16+frame*16),need)
    if room.ram < plain:
        if can_map and room.disk<need+RESERVE:
            stop("解码与封装","临时目录（RAM 同时不足）",need+RESERVE,room.disk)
        stop("解码与封装","RAM",plain,room.ram)
    return Choice("均衡" if compact or prefer else "轻载","内存直出",plain)


def mux_reserve(frame,mapped_bytes):
    # Windows retained almost the complete mapping during the observed
    # FFmpeg scan (7619 MiB of 7737). Ordinary RAM pixels are already
    # resident when sampled, so only count the additional mapped pages.
    window=2048*M+max(384*M,24*frame)
    return max(window,mapped_bytes+1600*M+max(128*M,frame*6))

def preflight(vae,room,choose):
    """One capacity recheck on the same full input. No GPU operation is retried."""
    try:
        return room,choose(room)
    except BudgetStop as exc:
        log.info("[H3 budget] %s",exc)
    import gc
    import torch
    import comfy.model_management as mm
    from comfy.ldm.minimax.model import MiniMaxH3Model
    if getattr(vae.device,"type",None)=="cuda":
        torch.cuda.synchronize(vae.device)
    # Only completed H3 diffusion clones in this process, never active models
    # on another device, the audio VAE, or other applications.
    for loaded in list(mm.current_loaded_models):
        if loaded.device!=vae.device or loaded.is_dead():
            continue
        patcher=loaded.model
        if (isinstance(getattr(patcher.model,"diffusion_model",None),MiniMaxH3Model)
                and hasattr(patcher,"clone_base_uuid") and not getattr(loaded,"currently_used",True)):
            mm.unload_model_and_clones(patcher,unload_additional_models=False)
    gc.collect()
    mm.soft_empty_cache()
    now=snapshot(vae.device,vae.patcher)
    selected=choose(now)
    announce("解码","恢复","余量已恢复 · 复用完整音画潜变量",now)
    return now,selected


def preserve(samples, trim, cap, drop, first=None):
    """Commit only complete, finite pairs. Stage-one files are not decoder inputs."""
    import uuid, hashlib, json, os
    import torch
    from safetensors.torch import save_file
    data=samples.get("samples")
    if not getattr(data,"is_nested",False):
        return
    video,audio=data.unbind()
    if (video.ndim!=5 or audio.ndim!=4 or video.shape[:2]!=(1,24)
            or audio.shape[:3]!=(1,32,2) or not video.numel() or not audio.numel()):
        return
    size=video.nbytes+audio.nbytes
    room=snapshot()
    if room.disk<size+RESERVE or room.ram<size*3+1024*M:
        return
    folder=SCRATCH.parent/"h3-recovery"
    if first is not None:
        folder=folder/"first"
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(uuid.uuid4().hex+".safetensors")
    tmp=path.with_suffix(".partial")
    pair={key:x.detach().contiguous().cpu() for key,x in (("video",video),("audio",audio))}
    if not all(torch.isfinite(x).all() for x in pair.values()):
        return
    info={"trim":int(trim or 0),"cap":int(cap or 0),"drop":int(drop or 0)}
    for k,x in pair.items():
        info[k]=hashlib.sha256(x.view(torch.uint8).numpy()).hexdigest()
    try:
        if first is not None:
            info.update(first)
        kind="h3_first_v1" if first is not None else "h3_av_v1"
        save_file(pair,str(tmp),metadata={kind:json.dumps(info)})
        with tmp.open("rb+") as f:
            os.fsync(f.fileno())
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def save_first(x0,shapes,executor,seed,steps):
    from comfy.nested_tensor import NestedTensor
    from comfy.utils import unpack_latents
    from server import PromptServer
    # Match SamplerCustomAdvanced's CPU conversion on a separate buffer.
    if getattr(x0,"is_nested",False):
        parts=[v.detach().to(device="cpu",copy=True) for v in x0.unbind()]
    else:
        parts=unpack_latents(x0.detach().to(device="cpu",copy=True),shapes)
    pair=executor.class_obj.model_patcher.model.process_latent_out(NestedTensor(parts))
    meta=dict(seed=int(seed),steps=int(steps),prompt_id=str(PromptServer.instance.last_prompt_id))
    path=preserve({"samples":pair},0,0,0,first=meta)
    if path:
        log.info("[H3 rescue] first denoised %s",path)
