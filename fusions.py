"""Fusion screen. Keep BF16 rounding at every original boundary."""
import triton
import triton.language as tl
import torch
@triton.jit
def _affine(X,A,B,N:tl.constexpr,K:tl.constexpr,D:tl.constexpr):
    i=tl.program_id(0)*D+tl.arange(0,D)
    x=tl.load(X+i,i<N,0.).to(tl.float32)
    a=tl.load(A+i%K).to(tl.float32)
    b=tl.load(B+i%K).to(tl.float32)
    m=(1.+a).to(tl.bfloat16).to(tl.float32)
    z=(x*m).to(tl.bfloat16).to(tl.float32)+b
    tl.store(X+i,z,i<N)

def affine(x,a,b):
    _affine[(triton.cdiv(x.numel(),1024),)](x,a,b,x.numel(),5376,1024,enable_fp_fusion=False)
    return x
