"""Clone only Python dispatchers for an isolated H3 instance.
No assignments to ComfyUI modules or shared pin state. Leave existing pins alone."""
from types import FunctionType,MethodType
import comfy,comfy.pinned_memory,comfy.ops
import comfy.model_prefetch as pf

class Overlay:
    def __init__(self,base,**names):
        self.__dict__.update(names)
        self._source=base
    def __getattr__(self,name):return getattr(self._source,name)
def local(fn,**names):
    if not all(k in fn.__code__.co_names for k in names): raise ValueError("dispatch changed")
    other=FunctionType(fn.__code__,dict(fn.__globals__,**names),fn.__name__,fn.__defaults__,fn.__closure__)
    other.__kwdefaults__=fn.__kwdefaults__
    return other

def make_pop(state, min_ram=None):
    if not state['fast_disk'] or state['writable']: raise ValueError('pin mode')
    import psutil
    original=comfy.pinned_memory.pin_memory
    def choose(mod,subset='weights',size=None):
        if subset=='weights-fast' and getattr(mod,'_pin_state',None) is state:
            raw=getattr(mod.weight,'_qdata',mod.weight)
            info=getattr(raw.untyped_storage(),'_comfy_tensor_file_slice',None)
            if (info is not None and info.file_ref is not None and raw.storage_offset()==0 and
                raw.is_contiguous() and raw.nbytes==info.size and not getattr(mod,'weight_function',())):
                if min_ram is None:
                    return False
                need=size if size is not None else raw.nbytes
                if psutil.virtual_memory().available - need < min_ram:
                    return False
        return original(mod,subset=subset,size=size)
    pm=Overlay(comfy.pinned_memory,pin_memory=choose)
    cast=local(comfy.ops.cast_modules_with_vbar,comfy=Overlay(comfy,pinned_memory=pm))
    ops=Overlay(comfy.ops,cast_modules_with_vbar=cast)
    pin=local(pf.pin_modules,comfy=Overlay(comfy,ops=ops))
    return local(pf.prefetch_queue_pop,pin_modules=pin)

def make_run_blocks(original,state,min_ram=None):
    from comfy.ldm.minimax.model import MiniMaxH3Model
    if getattr(original,'__func__',None) is not MiniMaxH3Model._run_blocks:raise ValueError('nonstandard block runner')
    view=Overlay(pf,prefetch_queue_pop=make_pop(state,min_ram=min_ram))
    scoped=local(original.__func__,comfy=Overlay(comfy,model_prefetch=view))
    return MethodType(scoped,original.__self__)
