""" Adapt Tela H3's quantize_norm / forward_coded split to CK's Ada INT8.
Share encoded inputs across heads in the *unwritten* tail. No tensors persist across layers.
The prefix only grows, so a lost 4096-row entry is recomputed, never read again.
"""
import torch
from comfy_kitchen.backends import cuda as ck

def coded_linear(q,scale,w,ws):
    assert q.dtype==w.dtype==torch.int8 and q.is_cuda and q.device==w.device==scale.device==ws.device
    m,k=q.shape
    n,kw=w.shape
    assert m>=3 and k==kw==5376 and n in (1536,2688)
    assert scale.shape==(m,1) and ws.numel()==n and ws.dtype==scale.dtype==torch.float32
    assert all(t.is_contiguous() and t.data_ptr()%16==0 for t in (q,w,scale,ws))
    if ck._prefer_cublas_int8_fallback(m,n,k,q.get_device()) or not ck._cuda_device_supports_cutlass_int8_dequant(q):
        raise ValueError("not the measured CUTLASS path")
    out=torch.empty((m,n),device=q.device,dtype=torch.bfloat16)
    wrap=ck._wrap_for_dlpack
    bias=ck._empty_cuda_tensor(q.device,out.dtype)
    ok=ck._C.cutlass_int8_dequant(wrap(q),wrap(w),wrap(scale),wrap(ws),wrap(bias),wrap(out),
                                  ck.DTYPE_TO_CODE[out.dtype],torch.cuda.current_stream(q.device).cuda_stream)
    if not ok:raise RuntimeError("unsupported CUTLASS tile")
    return out

def linear(x,w,s,**kwargs):
    return ck.int8_linear(x,w,s,convrot=True,convrot_groupsize=256,out_dtype=torch.bfloat16,**kwargs)

class Codes:
    def chunks(self,hs,w,ws,activate):
        assert self.front==hs
        used=max(0,hs-28)*self.n*128*2
        for i in range(0,self.n,4096):
            end=min(self.n,i+4096)
            if end>self.cached or end-i<3 or self.qbase+5376*i<used:
                self.misses+=1
                yield linear(activate(i,end),w,ws)
                continue
            if hs==0:
                self.misses+=1
                x=activate(i,end)
                assert ck._convrot_fused_shared_memory_fits(x,5376,256)
                if x.dtype!=torch.bfloat16 or not x.is_contiguous() or x.shape!=(end-i,5376):
                    raise ValueError("Invalid QKV producer")
                q, scale = ck.quantize_int8_rowwise_convrot64(x, 256)
                self.q[i:end].copy_(q)
                self.scale[i:end].copy_(scale)
                del q, scale
                self.limit=end
                del x
            else:
                assert end<=self.limit
                self.hits+=1
            yield coded_linear(self.q[i:end],self.scale[i:end],w,ws)
        self.front+=w.shape[0]//384
