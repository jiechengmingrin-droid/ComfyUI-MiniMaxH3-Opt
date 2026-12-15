"""Cross-stream transfers without handing tensor ownership to a CUDA worker.
Only primitive addresses/lengths go to the thread. The main thread owns and retires
every buffer, event, and stream. The copy worker synchronizes before returning.
"""
import ctypes as c
import torch
from concurrent.futures import ThreadPoolExecutor

def cuda_driver():
    import os
    if os.name == "nt":
        return c.WinDLL("nvcuda.dll")
    return c.CDLL("libcuda.so.1")


class Transfer:
    def __init__(self,device):
        self.device=device
        self.main=torch.cuda.current_stream(device)
        self.stream=torch.cuda.Stream(device=device)
        self.drv=cuda_driver()
        self.ctx=c.c_void_p()
        self.check(self.drv.cuCtxGetCurrent(c.byref(self.ctx)))
        assert self.ctx.value and self.stream.cuda_stream
        self.pending=None
        self.keep=None
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='window-transfer')
    @staticmethod
    def check(code):
        if code:raise RuntimeError('CUDA copy failed %d'%code)
    @staticmethod
    def dispatch(drv,ctx,stream,items):
        ptr=c.c_void_p
        check=Transfer.check
        check(drv.cuCtxSetCurrent(ptr(ctx)))
        try:
            for toGPU,d,s,size in items:
                fn=drv.cuMemcpyHtoDAsync_v2 if toGPU else drv.cuMemcpyDtoHAsync_v2
                check(fn(ptr(d),ptr(s),c.c_size_t(size),ptr(stream)))
        finally:
            try:check(drv.cuStreamSynchronize(ptr(stream)))
            finally:check(drv.cuCtxSetCurrent(None))
    def submit(self,ready,pairs):
        self.finish()
        assert all(a.is_contiguous() and b.is_contiguous() and a.shape==b.shape and a.dtype==b.dtype==torch.bfloat16 and a.is_cuda!=b.is_cuda for a,b in pairs)
        items=[(a.is_cuda,a.data_ptr(),b.data_ptr(),a.nbytes) for a,b in pairs]
        self.keep=ready,pairs
        self.stream.wait_event(ready)
        self.pending=self.pool.submit(Transfer.dispatch,self.drv,self.ctx.value,self.stream.cuda_stream,items)
    def finish(self):
        if self.pending is not None:
            task,self.pending=self.pending,None
            try:task.result()
            finally:self.keep=None
    def close(self):
        try:self.finish()
        finally:self.pool.shutdown(wait=True)
    def tiles(self,host,device,n):
        self.finish()
        step=2048
        slots=torch.empty((2,step*len(host)*896),device=self.device,dtype=host[0].dtype)
        free=[self.main.record_event(),self.main.record_event()]
        def load(i):
            k=(i//step)&1
            nr=min(n-i,step)
            dst=slots[k,:len(host)*nr*896].view(len(host),nr,896)
            self.submit(free[k],[(d,p[i:i+nr]) for d,p in zip(dst,host)])
            return dst
        read=load(0)
        try:
            for i in range(0,n,step):
                j=min(i+step,n)
                self.finish()
                tile=torch.cat([*read,*[a[i:j] for a in device]],1)
                free[(i//step)&1]=self.main.record_event()
                if j<n:read=load(j)
                yield i,j,tile
                del tile
        finally:self.finish()
