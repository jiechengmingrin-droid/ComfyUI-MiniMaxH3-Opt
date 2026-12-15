"""Real MiniMax, no global patch. Use only the 7-head native profile."""
import torch, time,sys
from . import longseq_nodes as m
from .coded import Codes,linear

from comfy_kitchen.backends import cuda as ck
import comfy.model_management as mm
import comfy.model_prefetch as pf
from .tiles import active

from .moves import Transfer, cuda_driver
from .fusions import affine

class Store(Codes):
    def __init__(self,arena,n):
        self.store=arena.view(torch.int8).flatten()
        self.n=n
        # Right-align complete input tiles. An eight-group output can hold
        # more than n codes; unused capacity belongs before the live codes.
        self.cached=min(n,self.store.numel()//5380)//4096*4096
        self.qbase=(self.store.numel()-self.cached*5380)//128*128
        assert self.qbase>=0 and arena.is_contiguous()
        end=self.qbase+self.cached*5376
        self.q=self.store[self.qbase:end].view(-1,5376)
        self.scale=self.store[end:end+self.cached*4].view(torch.float32).view(-1,1)
        self.limit=self.hits=self.misses=self.front=0

def device_tiles(groups,n):
    # Same out_proj row boundaries. The only join is one 2048-row GPU tile.
    for i in range(0,n,2048):
        j=min(i+2048,n)
        yield i,j,torch.cat([v[i:j] for v in groups],dim=1)

def solve(args,env,host_count=35):
    x=args['img'];n=len(x);block=env['block'];sp=env['sparse_patch']
    ses=active.get();segs=args['mod_segments'];opts=args['transformer_options']
    policy=getattr(ses,'compute_plan',None)
    if env['block_index'] == 3:
        import logging
        logging.info("[H3 Unified] SOL fusion step=%d rows=%d pooled=%d",ses.step+1,n,len(sp.pooled))
    au=block.attn;freqs=args['rope_freqs']
    sink,sinkq=sp.sinks(opts,n)
    ids=tuple(opts.get('uuids',()))
    qw,kw=[mm.cast_to(mod.weight,device=x.device) for mod in (au.q_norm,au.k_norm)]
    shifts,scales,gate,shf,scf,gf=block.adaln_proj(args['t_emb'])
    def activate(i,j):
        if (not policy or policy.affine) and i>=segs[-1][0] and j-i==4096:
            return affine(block.norm1(x[i:j]),scales[0].to(x.dtype),shifts[0].to(x.dtype))
        return m._mod_scale_shift_chunk(x[i:j],block.norm1,i,j,shifts,scales,segs)
    assert segs[-1][2]==0 and segs[-1][1]==n
    # Only a fully warm SOL layer can borrow a smaller arena. Cold K/V
    # statistics require three groups for exact replay of the projections.
    direct=ses.stripes is None
    if direct:
        host_count=0
        if env["block_index"]==3:
            import logging
            logging.info("[H3 Unified] native GPU arena rows=%d host=0",n)
    elif (ses.plan.sparse_host>host_count and
            all((env['block_index'],'hg',i,7,n,ids) in sp.pooled for i in range(8))):
        host_count=ses.plan.sparse_host
        if env['block_index']==3:
            import logging
            logging.info("[H3 budget] warm SOL host=%d arena=%d heads",host_count,56-host_count)
    if not direct and (ses.host is None or ses.host.numel()!=host_count*n*128):
        ses.host=None
        ses.host=torch.empty(host_count*n*128,dtype=x.dtype,device='cpu')
    host=None if direct else ses.host.view(host_count//7,n,896)
    arena=x.new_empty((56-host_count)//7,n,896)
    bank=Store(arena,n)
    gpu=[]
    tr=None if direct else Transfer(x.device)
    try:
        with m._resolve_linear_weight_context(au.qkv_proj,x[:1]) as (w,b,pre):
            assert b is None and pre is None
            for idx in range(8):
                hs=idx*7;used=max(0,hs-host_count)
                g,_=m._slice_qkv_head_group_weight(w,b,7168,hs,hs+7,128)
                key=env['block_index'],'hg',idx,7,n,ids
                cold=key not in sp.pooled
                saved=False
                def produce():
                    nonlocal saved
                    # Borrow only unwritten whole groups. The last two cold
                    # groups keep the original producer when QKV cannot fit.
                    if cold and (used==0 or (direct and used+21<=56)):
                        room=arena[used//7:used//7+3].view(n,-1)
                        if saved:yield from room.split(4096)
                        else:
                            for i in range(0,n,4096):
                                j=min(i+4096,n)
                                y=torch.nn.functional.linear(activate(i,j),g)
                                room[i:j].copy_(y)
                                yield y
                                del y
                            saved=True
                    elif not cold and (not policy or policy.codes) and used<56-host_count and (hs==0 or bank.limit):
                        pos=0 if hs==0 else 28+used
                        bank.front=pos
                        yield from bank.chunks(pos,g._qdata,g._params.scale,activate)
                    else:
                        for i in range(0,n,4096):
                            yield torch.nn.functional.linear(activate(i,min(i+4096,n)),g)
                    if tr is not None:tr.finish()
                v=sp.sol_attn_chunked(key,produce,n,7,freqs,(qw,kw),sink_blocks=list(sink),sink_q=list(sinkq),rope_eps=au.q_norm.eps)
                val=v.reshape(n,896)
                if hs<host_count:
                    tr.submit(torch.cuda.current_stream().record_event(),[(host[idx],val)])
                elif used<56-host_count:
                    arena[used//7].copy_(val)
                    gpu.append(arena[used//7])
                else:gpu.append(val)
                del val,v,g,produce
                ses.tick('注意力 %d/56 头'%(hs+7))
        if bank.hits and not getattr(ses,"coded_hits",0):
            ses.coded_hits=bank.hits
            ses.tick(f"已复用 {bank.hits} 个编码块",True)
        del bank
        with m._resolve_linear_weight_context(au.out_proj,x[:1]) as (w,b,pre):
            assert pre is None
            tiles=device_tiles(gpu,n) if direct else tr.tiles(list(host),gpu,n)
            for i,j,a in tiles:
                if (not policy or policy.residual) and i>=segs[-1][0] and b is None and j-i==2048:
                    y=linear(a,w._qdata,w._params.scale,residual=x[i:j],residual_scale=gate[0].to(x.dtype))
                    x[i:j].copy_(y)
                else:
                    y=torch.nn.functional.linear(a,w,b)
                    m._mod_gate_slice(x,i,j,gate,y,segs)
                del y,a
    finally:
        if tr is not None:tr.close()
    del gpu,host,arena
    m._run_streaming_inplace_ffn(block,x,shf,scf,gf,segs,2560)
    return {'img':x}



_BACKEND_CHECK_CACHE = {}


def check_backend(device=None):
    import ctypes, inspect, logging
    if not __debug__:
        raise ValueError("assertions disabled")
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cached = _BACKEND_CHECK_CACHE.get(idx)
    if cached is not None:
        if cached[0]:
            return
        raise ValueError(cached[1])
    try:
        if torch.cuda.get_device_capability(dev) < (8, 0):
            raise ValueError("unsupported GPU capability")
        for fn in (ck._C.cutlass_int8_dequant, ck._wrap_for_dlpack, ck._empty_cuda_tensor,
                   ck._prefer_cublas_int8_fallback, ck._cuda_device_supports_cutlass_int8_dequant,
                   ck._convrot_fused_shared_memory_fits, ck.int8_linear, ck.quantize_int8_rowwise_convrot64):
            if not callable(fn):
                raise ValueError("missing CK operation")
        inspect.signature(ck.int8_linear).bind(None, None, None, convrot=True, convrot_groupsize=256,
                                               out_dtype=torch.bfloat16, residual=None, residual_scale=None)
        inspect.signature(ck.quantize_int8_rowwise_convrot64).bind(None, 256)
        if ck._prefer_cublas_int8_fallback(4096, 2688, 5376, idx) or torch.bfloat16 not in ck.DTYPE_TO_CODE:
            raise ValueError("different INT8 backend")
        driver = cuda_driver()
        for name in ("cuCtxGetCurrent", "cuCtxSetCurrent", "cuMemcpyHtoDAsync_v2",
                     "cuMemcpyDtoHAsync_v2", "cuStreamSynchronize"):
            getattr(driver, name)
        # One-time tiny-tensor self-test verifying exact split-quantize + CUTLASS path and epilogues.
        with torch.no_grad():
            g = torch.Generator(device=dev).manual_seed(0)
            x_t = torch.randn((16, 256), device=dev, dtype=torch.bfloat16, generator=g)
            w_f = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
            if not ck._cuda_device_supports_cutlass_int8_dequant(x_t):
                raise ValueError("CUTLASS INT8 dequant unsupported")
            if not ck._convrot_fused_shared_memory_fits(x_t, 5376, 256):
                raise ValueError("convrot shared memory check failed")
            qw, ws = ck.quantize_int8_rowwise_convrot64(w_f, 256)
            ws = ws.reshape(-1)
            ref = ck.int8_linear(x_t, qw, ws, convrot=True, convrot_groupsize=256, out_dtype=torch.bfloat16)
            qx, sx = ck.quantize_int8_rowwise_convrot64(x_t, 256)
            out = torch.empty((16, 128), device=dev, dtype=torch.bfloat16)
            wrap = ck._wrap_for_dlpack
            bias = ck._empty_cuda_tensor(dev, out.dtype)
            ok = ck._C.cutlass_int8_dequant(
                wrap(qx), wrap(qw), wrap(sx), wrap(ws), wrap(bias), wrap(out),
                ck.DTYPE_TO_CODE[out.dtype], torch.cuda.current_stream(dev).cuda_stream,
            )
            if not (ok and torch.isfinite(out).all() and torch.equal(out, ref)):
                raise ValueError("CUTLASS split INT8 self-test mismatch")
            res = torch.randn((16, 128), device=dev, dtype=torch.bfloat16, generator=g)
            gain = torch.randn((128,), device=dev, dtype=torch.bfloat16, generator=g)
            y_res = ck.int8_linear(
                x_t, qw, ws, convrot=True, convrot_groupsize=256,
                out_dtype=torch.bfloat16, residual=res, residual_scale=gain,
            )
            if not (torch.isfinite(y_res).all()
                    and (y_res.float() - (res.float() + ref.float() * gain.float())).abs().max().item() < 0.25):
                raise ValueError("INT8 residual self-test mismatch")
            ax = torch.randn((4, 5376), device=dev, dtype=torch.bfloat16, generator=g)
            aa = torch.randn((5376,), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
            ab = torch.randn((5376,), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
            if not torch.equal(affine(ax.clone(), aa, ab), ax.clone().mul_(1.0 + aa).add_(ab)):
                raise ValueError("affine kernel self-test mismatch")
            del x_t, w_f, qw, ws, ref, qx, sx, out, bias, res, gain, y_res, ax, aa, ab
        _BACKEND_CHECK_CACHE[idx] = (True, None)
        logging.info("[H3 Unified] CK INT8 backend self-test passed (device=%d)", idx)
    except Exception as exc:
        msg = f"CK backend self-test failed: {exc}"
        _BACKEND_CHECK_CACHE[idx] = (False, msg)
        raise ValueError(msg) from exc


def compatible(block, x):
    if x.device.index != torch.cuda.current_device() or not ck._cuda_device_supports_cutlass_int8_dequant(x):
        return False
    for mod, shape in ((block.attn.qkv_proj,(21504,5376)), (block.attn.out_proj,(5376,7168))):
        w = mod.weight
        params = getattr(w, "_params", None)
        if (getattr(w, "_layout_cls", None) != "TensorWiseINT8Layout"
                or w._qdata.shape != shape or w._qdata.dtype != torch.int8
                or not getattr(params,"convrot",False) or getattr(params,"convrot_groupsize",256) != 256
                or getattr(params,"transposed",False) or getattr(params,"tiled",False)
                or params.scale.numel() != shape[0] or params.scale.dtype != torch.float32
                or getattr(mod,"comfy_force_cast_weights",False) or getattr(mod,"comfy_force_forward",False)
                or getattr(mod,"weight_lowvram_function",None) is not None
                or mod.bias is not None or getattr(mod,"weight_function",())
                or getattr(mod,"_full_precision_mm",False) or getattr(mod,"pre_quant_scale",None) is not None):
            return False
    return True

def supported(x,segs):
    # Only full 4096-row inputs enter coded_linear. The tail and partial
    # residual tiles follow F.linear + the native segmented epilogue.
    if (not segs or x.ndim!=2 or x.shape[1]!=5376 or x.dtype!=torch.bfloat16
            or not x.is_cuda or not x.is_contiguous() or torch.is_grad_enabled()):
        return False
    n=len(x)
    tiles=(3*n*896*2)//(5380*4096)
    last=segs[-1]
    return (tiles>0 and last[1]==n and 0<=last[0]<n and
            isinstance(last[2],int) and last[2]==0 and
            not ck._prefer_cublas_int8_fallback(4096,2688,5376,x.get_device()))


def dense(args,block,width,ses):
    """Head-major output doubles as temporary encoded input, never a host copy."""
    import comfy_kitchen as kitchen
    import comfy.quant_ops
    x=args["img"]
    n=len(x)
    au=block.attn
    freqs=args["rope_freqs"]
    segs=args["mod_segments"]
    plan=ses.compute_plan
    shift,scale,gate,shf,scf,gf=block.adaln_proj(args["t_emb"])
    qw,kw=[mm.cast_to(mod.weight,device=x.device) for mod in (au.q_norm,au.k_norm)]
    arena=x.new_empty(56//width,n,width*128)
    bank=Store(arena,n)
    def activate(i,j):
        if plan.affine and i>=segs[-1][0] and j-i==4096:
            return affine(block.norm1(x[i:j]),scale[0].to(x.dtype),shift[0].to(x.dtype))
        return m._mod_scale_shift_chunk(x[i:j],block.norm1,i,j,shift,scale,segs)
    with m._resolve_linear_weight_context(au.qkv_proj,x[:1]) as (w,b,pre):
        assert b is None and pre is None
        for idx,hs in enumerate(range(0,56,width)):
            g,_=m._slice_qkv_head_group_weight(w,None,7168,hs,hs+width,128)
            # Codes uses 28 as the existing staging origin. Here every
            # completed GPU head consumes a prefix of the same arena.
            bank.front=0 if not hs else 28+hs
            if plan.codes:
                chunks=bank.chunks(bank.front,g._qdata,g._params.scale,activate)
            else:
                chunks=(torch.nn.functional.linear(activate(i,min(i+4096,n)),g) for i in range(0,n,4096))
            q,k,v=(x.new_empty(1,n,width,128) for _ in range(3))
            pos=0
            for tile in chunks:
                end=pos+len(tile)
                q[0,pos:end],k[0,pos:end],v[0,pos:end]=tile.view(len(tile),3,width,128).unbind(1)
                pos=end
                del tile
            assert pos==n
            del chunks,g
            comfy.quant_ops.ck.rms_rope_split_half_(q,k,freqs,qw,kw,epsilon=au.q_norm.eps,rot_dim=freqs.shape[-3]*2)
            packed=kitchen.prequantize_int8_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
            del q,k,v
            val=kitchen.int8_attention_from_prequantized(packed)
            del packed
            arena[idx].view(1,n,width,128).copy_(val.transpose(1,2))
            del val
    if not getattr(ses,"dense_logged",False):
        import logging
        logging.info("[H3 dispatch] Dense GPU rows=%d group=%d reuse=%d",n,width,bank.hits)
        ses.dense_logged=True
    del bank
    with m._resolve_linear_weight_context(au.out_proj,x[:1]) as (w,b,pre):
        assert b is None and pre is None
        for i,j,a in device_tiles(arena.unbind(),n):
            if plan.residual and i>=segs[-1][0] and j-i==2048:
                y=linear(a,w._qdata,w._params.scale,residual=x[i:j],residual_scale=gate[0].to(x.dtype))
                x[i:j].copy_(y)
            else:
                y=torch.nn.functional.linear(a,w)
                m._mod_gate_slice(x,i,j,gate,y,segs)
            del y,a
    del arena
    m._run_streaming_inplace_ffn(block,x,shf,scf,gf,segs,2560,fuse_tail=plan.ffn)
    return {"img":x}
