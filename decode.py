"""Limit Sol decoder FFN scratch. All frames and attention windows stay together."""
import contextlib,copy,logging
import torch

def compact_ffn(x,w1,w2):
    # Keep w2 at the original M. Its fp16 residual epilogue is shape sensitive.
    # Only tile the row-independent first projection and SwiGLU.
    act=None
    for i in range(0,len(x),2048):
        h=w1(x[i:i+2048])
        gate,up=h.chunk(2,-1)
        if act is None:
            act=h.new_empty((len(x),gate.shape[-1]))
        act[i:i+len(h)].copy_(torch.nn.functional.silu(gate).mul_(up))
        del gate,up,h
    return w2(act)

def streamed(ff):
    original=ff.forward
    def f(x,pre_norm,residual,residual_scale):
        if x.ndim!=2 or len(x)<=4096 or x.dtype!=torch.float16 or not x.is_cuda or torch.is_grad_enabled():
            return original(x,pre_norm,residual,residual_scale)
        import comfy.ops as ops
        def w1(inp):
            return ops.linear_input_act(ff.w1,inp,"rms_norm",act_weight=pre_norm)
        def w2(inp):
            return ops.linear_input_act(ff.w2,inp,None,residual=residual,residual_scale=residual_scale)
        return compact_ffn(x,w1,w2)
    return f

_ITER_DECODE_CACHE = {}
_ITER_DECODE_NAMES = frozenset(("qkv", "qq", "kk", "vv"))


def _compile_iter_decode_patch(fn):
    """Anchor-matched + AST-verified QKV early-release patch for NonCausalViT3DDecoder.iter_decode.

    Falls back to None (native iter_decode) on any source mismatch or post-delete reference.
    """
    import ast, hashlib, re, textwrap
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (TypeError, OSError):
        return None
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    key = (fn, digest)
    if key in _ITER_DECODE_CACHE:
        return _ITER_DECODE_CACHE[key]
    patched_fn = None
    try:
        target = "q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]"
        if src.count(target) != 1:
            raise ValueError("ring-copy anchor count != 1")
        pat = re.compile(
            r"^(?P<ind>[ \t]+)qkv\s*=\s*comfy\.ops\.linear_input_act\([^\n]+\n"
            r"(?P=ind)qq,\s*kk,\s*vv\s*=\s*qkv\.[^\n]+\n"
            r"(?P=ind)qq,\s*kk\s*=\s*attn\.rms_rope\([^\n]+\n"
            r"(?P=ind)q\[s0:s1\],\s*k\[s0:s1\],\s*v\[s0:s1\]\s*=\s*qq\[0\],\s*kk\[0\],\s*vv\[0\]",
            re.MULTILINE,
        )
        matches = list(pat.finditer(src))
        if len(matches) != 1:
            raise ValueError("QKV creation+copy anchor mismatch")
        m = matches[0]
        ind = m.group("ind")
        patched_src = src[:m.end()] + f"\n{ind}del qkv, qq, kk, vv" + src[m.end():]
        tree = ast.parse(patched_src)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "iter_decode":
            raise ValueError("unexpected AST root")
        func_node = tree.body[0]

        def _is_our_del(stmt):
            return (isinstance(stmt, ast.Delete)
                    and len(stmt.targets) == 4
                    and all(isinstance(t, ast.Name) for t in stmt.targets)
                    and {t.id for t in stmt.targets} == _ITER_DECODE_NAMES)

        def _has_load(nodes):
            for node in nodes:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in _ITER_DECODE_NAMES:
                        return True
            return False

        # Find the loop containing our del statement and confirm zero subsequent loads in its body
        # or in any statements following the enclosing loops.
        found = False
        def _walk_body(stmts, tail_after):
            nonlocal found
            for idx, st in enumerate(stmts):
                if _is_our_del(st):
                    if found or _has_load(stmts[idx + 1:]) or _has_load(tail_after):
                        raise ValueError("unsafe post-delete reference")
                    found = True
                    return
                if isinstance(st, ast.For):
                    _walk_body(st.body, stmts[idx + 1:] + tail_after)
                    if found:
                        return
        _walk_body(func_node.body, [])
        if not found:
            raise ValueError("del statement not located in loop body")
        ns = {}
        exec(compile(patched_src, "<H3 Sol ring>", "exec"), fn.__globals__, ns)
        if callable(ns.get("iter_decode")):
            patched_fn = ns["iter_decode"]
    except Exception as exc:
        logging.info("[H3 budget] Sol QKV early-release skipped (safe native fallback): %s", exc)
        patched_fn = None
    _ITER_DECODE_CACHE[key] = patched_fn
    return patched_fn


@contextlib.contextmanager
def temporary(decoder):
    with contextlib.ExitStack() as stack:
        # The native ring owns copies. Retaining QKV views through the FFN
        # costs five extra block tensors. Shorten only this known iterator's
        # local lifetimes, preserving every original operation and shape.
        import types
        if 'iter_decode' not in vars(decoder):
            patched = _compile_iter_decode_patch(type(decoder).iter_decode)
            if patched is not None:
                decoder.iter_decode = types.MethodType(patched, decoder)
                stack.callback(delattr, decoder, "iter_decode")
                logging.info("[H3 budget] Sol QKV released after ring copy")
        for blk in decoder.blocks:
            ff=blk.ff
            if 'forward' in vars(ff):
                stack.callback(setattr,ff,'forward',ff.forward)
            else:
                stack.callback(delattr,ff,'forward')
            ff.forward=streamed(ff)
        yield

def check_pair(video, audio, graph=None, uid=None):
    for key, vae, wrong in (("vae", video, "audio"), ("audio_vae", audio, "video")):
        core = getattr(vae, "first_stage_model", None)
        name = type(core).__name__.lower()
        if graph and uid is not None:
            link = graph.get(str(uid), {}).get("inputs", {}).get(key)
            if isinstance(link, list):
                src = graph.get(str(link[0]), {})
                if src.get("class_type") == "VAELoader":
                    name += " " + str(src["inputs"].get("vae_name","")).lower()
        if wrong in name or (wrong == "video" and ("sol_vae" in name or "sol-h3-vae" in name)):
            raise ValueError("H3 音视频 VAE 可能错接，请核对视频和音频加载器。")

# Large AV outputs retain the native tensor contract, with temporary storage as backing store.
# The PyTorch storage owns the mapping, including while consumers hold views.
import inspect
import math
import mmap
import shutil
import tempfile
from pathlib import Path

from .cache_v2 import temp_root
_SCRATCH = temp_root() / "h3-sol-temp"
_MIB = 1 << 20


class _PixelStream:
    """Accept only consecutive native [B,C,T,H,W] writes, serialize as BTHWC."""
    def __init__(self, file, shape):
        self.file = file
        self.shape = tuple(shape)
        self.next_frame = 0
        self.stop = None
        self.parts = 0

    def __getitem__(self, region):
        if (self.stop is not None or not isinstance(region, tuple) or len(region) != 3
                or region[:2] != (slice(0, 1), slice(None))
                or not isinstance(region[2], slice) or region[2].step is not None
                or region[2].start != self.next_frame
                or not self.next_frame < region[2].stop <= self.shape[2]):
            raise RuntimeError("H3 Sol 输出分段顺序不匹配，已停止写入")
        self.stop = region[2].stop
        return self

    def copy_(self, block):
        b,c,_,h,w = self.shape
        if (block.dtype != torch.float32 or self.stop is None
                or block.shape != (b,c,self.stop-self.next_frame,h,w)):
            raise RuntimeError("H3 Sol 输出精度或帧形状不匹配")
        # Copy at most four frames at once. Keep the original FP32 pixels.
        for piece in block.split(4, dim=2):
            host = piece.to(device='cpu', memory_format=torch.contiguous_format)
            interleaved = host.permute(0,2,3,4,1).contiguous()
            buf = memoryview(interleaved.numpy()).cast('B')
            if self.file.write(buf) != buf.nbytes:
                raise OSError("H3 Sol 临时像素写入不完整")
            del buf, interleaved, host
        self.next_frame, self.stop = self.stop, None
        self.parts += 1
        return self

    def tensor(self):
        b,c,t,h,w = self.shape
        if self.next_frame != t or self.stop is not None or self.file.tell() != math.prod(self.shape)*4:
            raise RuntimeError("H3 Sol 输出帧不完整")
        self.file.flush()
        mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_WRITE)
        return torch.frombuffer(mapping, dtype=torch.float32).view(b,t,h,w,c)


def _stream_capable(vae, core, shape):
    try:
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        if (type(core) is not MiniMaxH3VideoVAE or not core.noncausal
                or getattr(core.decode, "__func__", None) is not MiniMaxH3VideoVAE.decode
                or getattr(core.decode_noncausal, "__func__", None) is not MiniMaxH3VideoVAE.decode_noncausal
                or not core.comfy_has_chunked_io or vae.vae_output_dtype() != torch.float32
                or tuple(shape[:2]) != (1,3) or shape[2] <= 1 or not hasattr(torch, "frombuffer")):
            return False
        inspect.signature(vae.prepare_decode).bind(None)
        inspect.signature(core.decode).bind(None,output_buffer=None)
        inspect.signature(core.decode_noncausal).bind(None,output_buffer=None)
        return True
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def _file_decode(vae, samples, shape, file, compact=True):
    import comfy.model_management as mm
    import comfy.model_prefetch as pf
    import psutil
    core = vae.first_stage_model
    stream = _PixelStream(file, shape)
    logging.info("[H3 Unified] FP32 spool begin bytes=%d free_ram=%d MiB",
                 math.prod(shape)*4, psutil.virtual_memory().available//_MIB)
    with mm.cuda_device_context(vae.device):
        with pf.pause_malloc_graph():
            vae.prepare_decode(samples.shape)
        z = samples.to(device=vae.device, dtype=vae.vae_dtype)
        with temporary(core.decoder) if compact else contextlib.nullcontext():
            core.decode(z, output_buffer=stream)
    pixels = stream.tensor()
    # Same postprocessor and channel order as VAE.decode.
    vae.process_output(pixels.movedim(-1,1))
    logging.info("[H3 Unified] FP32 spool ready blocks=%d frames=%d bytes=%d free_ram=%d MiB",
                 stream.parts,stream.next_frame,pixels.nbytes,psutil.virtual_memory().available//_MIB)
    return pixels


def _release_decoder(vae):
    import comfy.model_management as mm
    import psutil
    patcher = getattr(vae, "patcher", None)
    unload = getattr(mm, "unload_model_and_clones", None)
    if callable(unload) and hasattr(patcher, "clone_base_uuid"):
        try:
            inspect.signature(unload).bind(patcher, unload_additional_models=False)
        except (TypeError, ValueError):
            return
        if getattr(vae.device, "type", None) == "cuda":
            torch.cuda.synchronize(vae.device)
        before = psutil.virtual_memory().available
        unload(patcher, unload_additional_models=False)
        mm.soft_empty_cache()
        logging.info("[H3 Unified] decoder released free_ram=%d->%d MiB",
                     before//_MIB,psutil.virtual_memory().available//_MIB)


def _open_spool(need):
    _SCRATCH.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(_SCRATCH).free < need + 4096*_MIB:
        raise OSError("临时目录可用空间不足，需保留 4 GiB 余量")
    return tempfile.TemporaryFile(mode="w+b",dir=_SCRATCH,prefix="h3-sol-",suffix=".pixels")


class SolBudget:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"vae":("VAE",),"audio_vae":("VAE",)}}
    RETURN_TYPES=("VAE","VAE")
    RETURN_NAMES=("视频 VAE","音频 VAE")
    FUNCTION="limit"
    CATEGORY="H3/统一版"
    def limit(self,vae,audio_vae):
        check_pair(vae,audio_vae)
        try:
            from comfy.ldm.minimax.vae import NonCausalViT3DDecoder,FeedForward
            import inspect, comfy.ops
            inspect.signature(FeedForward.forward).bind(None,None,None,None,None)
            inspect.signature(comfy.ops.linear_input_act).bind(None,None,None,residual=None,residual_scale=None)
            inspect.signature(comfy.ops.linear_input_act).bind(None,None,"rms_norm",act_weight=None)
        except (ImportError,AttributeError,ValueError,TypeError):
            return vae,audio_vae
        d=getattr(vae.first_stage_model,"decoder",None)
        if type(d) is not NonCausalViT3DDecoder or len(d.blocks)!=24 or not all(type(b.ff) is FeedForward and hasattr(b.ff,"w1") and hasattr(b.ff,"w2") for b in d.blocks):
            return vae,audio_vae
        out=copy.copy(vae)
        def decode(samples,*args,**kwargs):
            from . import budget as b
            if samples.ndim!=5:
                return vae.decode(samples,*args,**kwargs)
            core = vae.first_stage_model
            shape = core.decode_output_shape(samples.shape)
            need = math.prod(shape)*torch.empty((),dtype=vae.vae_output_dtype(),device="cpu").element_size()
            frame = need//(shape[0]*shape[2])
            room = b.snapshot(vae.device,vae.patcher)
            # Sol holds the entire residual plus a two-block attention ring.
            # A long temporal axis and a high spatial area cost differently.
            t,h,w = samples.shape[-3:]
            area=h*w
            block=min(t if t>1 else d.block,d.block)*area+d.num_global
            unit=d.dim*torch.empty((),dtype=vae.vae_dtype,device="cpu").element_size()
            live=(max(t,d.block)*area+math.ceil(t/d.block)*d.num_global+4*d.ring*block)*unit
            native=int(vae.memory_used_decode(samples.shape,vae.vae_dtype))
            compact=(t*area>=580000 or native+512*_MIB>room.gpu)
            # Residual, ring, current QKV and a compact 4x FFN activation.
            # The old 512 MiB precaution selects compact mode, never an
            # extra tensor. Charge the actual FP16 w1 tile instead.
            floor=live+block*unit*7+min(block,2048)*unit*12+samples.nbytes
            cpu=getattr(vae.output_device,"type",None)=="cpu"
            capable=(cpu and not args and not kwargs and not torch.is_grad_enabled()
                     and _stream_capable(vae,core,shape))
            def choose(now):
                pool=min(now.gpu,now.total)
                if now.total and floor>pool:
                    b.stop("Sol 解码","显存",floor,pool)
                if not cpu and floor+need>now.gpu:
                    b.stop("Sol 输出","显存",floor+need,now.gpu)
                choice=b.tail(now,need if cpu else 0,frame,capable,compact)
                if now.ram<choice.peak:
                    b.stop("Sol 解码","RAM",choice.peak,now.ram)
                return choice
            room,plan=b.preflight(vae,room,choose)
            file=None
            if plan.host:
                try:
                    file=_open_spool(need)
                except OSError as exc:
                    logging.warning("[H3 Unified] spool unavailable %s",exc)
                    room=b.snapshot(vae.device,vae.patcher)
                    plan=b.tail(room,need,frame,False,compact)
            with file if file else contextlib.nullcontext():
                b.announce("解码",plan.mode,f"{need//_MIB} MiB · {plan.reason} · "+("w1 分块" if compact else "原生 FFN"),room)
                logging.info("[H3 budget] Sol input=%s shape=%s native=%d live=%d floor=%d MiB",
                             tuple(samples.shape),shape,native//_MIB,live//_MIB,floor//_MIB)
                if file:
                    pixels=_file_decode(vae,samples,shape,file,compact)
                else:
                    with temporary(d) if compact else contextlib.nullcontext():
                        pixels=vae.decode(samples,*args,**kwargs)
            # Downstream trim is a view. Recheck with the output still live.
            return prepare_mux(vae,pixels,bool(file))
        out.decode=decode
        return out,audio_vae

def prepare_mux(vae,pixels,mapped):
    from . import budget as b
    frame=math.prod(pixels.shape[-3:])*pixels.element_size()
    reserve=b.mux_reserve(frame,pixels.nbytes if mapped else 0)
    room=b.snapshot(vae.device,vae.patcher)
    release=mapped or room.ram<reserve+1536*_MIB
    if release:
        _release_decoder(vae)
        room=b.snapshot(vae.device,vae.patcher)
    if room.ram<reserve:
        if mapped:
            # The map is file-backed; the scan is not an anonymous allocation.
            # Ask ComfyUI to release RAM before the sequential reader.
            available=b._reclaim_ram("视频封装",reserve,room.ram)
            window=b.mux_reserve(frame,0)
            if available<window:
                available=b._reclaim_ram("视频封装",reserve,available,allow_fast_pins=True)
            if available<window:
                b.stop("视频封装","逐帧 RAM",window,available)
            room=b.snapshot(vae.device,vae.patcher)
            logging.info("[H3 budget] mapped scan target=%d available=%d window=%d MiB",
                         reserve//_MIB,room.ram//_MIB,window//_MIB)
        else:
            b.stop("视频封装","RAM",reserve,room.ram)
    mode="限峰" if mapped else "均衡" if release else "轻载"
    b.announce("封装",mode,("映射逐帧" if mapped else "内存逐帧")+f" · RAM 余量 {room.ram//_MIB} MiB",room)
    return pixels
