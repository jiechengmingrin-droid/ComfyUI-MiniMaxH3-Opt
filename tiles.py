"""Bound live GPU outputs for long H3 attention. Never split a projection reduction."""
from contextvars import ContextVar
import logging, time
import torch
import comfy.model_management as mm

active=ContextVar("h3_unified_session",default=None)
log=logging.getLogger("H3Unified")

class Session:
    def __init__(self,progress):
        self.progress=progress
        self.host=None
        self.last=0
        self.step=0
        self.block=0
        self.n=0
        self.mode=""
        self.fused=0
        self.route=""
        self.reason=""
        self.short=False
        self.patched=False
        self.bounded=False
        self.stripes = self.fast = None

    def prepare(self,rows):
        if self.host is not None and self.n==rows:
            return
        self.n=rows
        self.host=None
        # Pageable BF16 workspace only during this sampler, budgeted before entry.
        self.host=torch.empty(rows*28*128,dtype=torch.bfloat16,device="cpu")
        log.info("[H3 统一版] rows=%s host stripe=%.1f MiB (bf16)",rows,self.host.nbytes/2**20)

    def tick(self,detail,force=False):
        mm.throw_exception_if_processing_interrupted()
        if self.stripes and self.block in (0,3,49):
            self.highwater=max(self.highwater,torch.cuda.memory_allocated())
        now=time.monotonic()
        if force or now-self.last>=6:
            self.last=now
            kind=self.mode if self.mode=="原生" else ("分组暂存 " if self.stripes else "原生分头 ")+self.mode
            self.progress(self.step,f"第 {self.block+1}/50 层 · {kind} · {detail}")

class Stripes:
    """Input for the original 2048-row out_proj. Every head kept in its original order."""
    def __init__(self,n,x):
        self.s=active.get()
        self.s.prepare(n)
        self.device=x.device
        self.n=n
        self.gpu=torch.empty_like(self.s.host,device=x.device)
        self.parts=[]
        self.next=0

    def save(self,hs,he,value):
        if self.next!=hs or he>56 or value.dtype!=torch.bfloat16:
            raise RuntimeError("Unexpected attention layout")
        value=value.reshape(self.n,(he-hs)*128)
        # Only full head groups. Production uses 14 groups of 4 or 8 groups of 7.
        if he<=28:
            part=self.s.host[hs*128*self.n:he*128*self.n].view(self.n,-1)
            part.copy_(value.contiguous())
        else:
            part=self.gpu[(hs-28)*128*self.n:(he-28)*128*self.n].view(self.n,-1)
            part.copy_(value)
        self.parts.append(part)
        self.next=he
        self.s.tick(f"注意力 {he}/56 头")

    def __getitem__(self,sl):
        if self.next!=56 or not isinstance(sl,slice) or sl.stop-(sl.start or 0)>2048:
            raise RuntimeError("Unexpected out_proj slice")
        return torch.cat([part[sl].to(device=self.device) for part in self.parts],dim=1)


    def producer(self,fn,hs,he,cold):
        # SOL's first visit computes K/V statistics, then consumes exactly the
        # same projections again. Borrow the unwritten tail of this block's
        # GPU output. It is dead until save() runs after the attention kernel.
        start=max(0,hs-28)*128*self.n
        width=(he-hs)*128*3
        if not cold or start+self.n*width>self.gpu.numel():
            return fn
        room=self.gpu[start:start+self.n*width].view(self.n,width)
        lengths=[]
        def chunks():
            if lengths:
                if sum(lengths)!=self.n:
                    raise RuntimeError("Incomplete SOL pass")
                yield from room.split(lengths)
                return
            i=0
            for chunk in fn():
                n=chunk.shape[0]
                if chunk.shape!=(n,width) or chunk.dtype!=room.dtype:
                    raise RuntimeError("Unexpected SOL producer")
                room[i:i+n].copy_(chunk)
                i+=n
                lengths.append(n)
                yield chunk
        return chunks

class Limited(Stripes):
    def __init__(self,n,x):
        self.s=active.get()
        self.device=x.device
        self.n=n
        self.parts=[]
        self.next=0
        self.hostheads=self.s.plan.dense_host if self.s.mode=='Dense' else 35
        self.s.n=n
        size=n*128*self.hostheads
        if self.s.host is None or self.s.host.numel()!=size:
            self.s.host=None
            self.s.host=torch.empty(size,device='cpu',dtype=x.dtype)
        self.gpu=x.new_empty(n*128*(56-self.hostheads))
    def save(self,hs,he,value):
        assert hs==self.next and value.dtype==torch.bfloat16 and he<=56
        if he<=self.hostheads:
            buf=self.s.host
            start=hs
        else:
            assert hs>=self.hostheads
            buf=self.gpu
            start=hs-self.hostheads
        part=buf.narrow(0,start*128*self.n,(he-hs)*128*self.n).view(self.n,-1)
        part.copy_(value.reshape(self.n,-1).contiguous())
        self.parts.append(part)
        self.next=he
        self.s.tick(f"注意力 {he}/56 头")
    def producer(self,fn,hs,he,cold):
        return super().producer(fn,hs if hs<28 else max(0,hs-7),he if hs<28 else he-7,cold)

