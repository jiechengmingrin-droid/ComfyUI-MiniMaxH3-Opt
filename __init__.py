"""Native H3 sampling. All optimization nodes live in this package."""
import json, logging, time
from .nodes import NODE_LIST
from .opt_nodes import OPT_NODE_LIST
from .longseq_nodes import LONGSEQ_NODE_LIST
from .tiles import Session,active
from .route import install_blocks
from .decode import SolBudget
from .sol_stream_export import H3U_SolStreamVideoExport
WEB_DIRECTORY="./web"
LOG=logging.getLogger("H3Unified")
NATIVE="原生双采 · v1.6"

def report(uid,stage,engine,reason,phase,elapsed=0.,step=0,total=0,detail=""):
    data=dict(node=str(uid),stage=stage,engine=engine,reason=reason,phase=phase,
              seconds=round(elapsed,3),step=step,total=total)
    data["detail"]=detail
    LOG.info("[H3 统一版] %s",json.dumps(data,ensure_ascii=False))
    try:
        from server import PromptServer
        server=PromptServer.instance
        data["prompt_id"]=getattr(server,"last_prompt_id",None)
        server.send_sync("h3_unified_status",data,server.client_id)
    except Exception:
        LOG.debug("No live status channel",exc_info=True)

class Timer:
    def __init__(self,uid,stage,reason="原生一采"):
        self.uid,self.stage,self.reason=uid,stage,reason
    def __call__(self,executor,noise,latent_image,sampler,sigmas,denoise_mask=None,callback=None,
                 disable_pbar=False,seed=None,latent_shapes=None):
        start=time.perf_counter()
        total=len(sigmas)-1
        engine,reason="原生",self.reason
        session=None
        final_clean=None
        def status():
            if not session or not session.route:
                return engine,reason
            suffix = f" · 融合 {session.fused} 层" if session.fused else ""
            return "原生 · "+session.route,session.reason+suffix
        def notify(phase,step=0):
            report(self.uid,self.stage,*status(),phase,time.perf_counter()-start,step,total)
        def progress(step,x0,x,steps):
            nonlocal final_clean
            if (self.stage=="一采" and step+1==total and session is not None and
                    session.route in ("均衡","限峰") and latent_shapes and len(latent_shapes)==2
                    and session.n>60000 and denoise_mask is None):
                # Keep only the same final x0 that the existing preview
                # callback retains. Never checkpoint a partially sampled step.
                final_clean=x0
            if active.get() is not None:
                active.get().step=step+1
            notify("采样中",step+1)
            if callback: return callback(step,x0,x,steps)
        def native():
            nonlocal session
            notify("采样中")
            def detail(step,msg):
                report(self.uid,self.stage,*status(),"采样中",time.perf_counter()-start,step,total,detail=msg)
            session=Session(detail)
            session.stage=self.stage
            token=active.set(session)
            try:
                return executor(noise,latent_image,sampler,sigmas,denoise_mask,progress,disable_pbar,seed,latent_shapes=latent_shapes)
            finally:
                session.host=None
                active.reset(token)
        try:
            result=native()
            if final_clean is not None and session.step==total:
                try:
                    from .budget import save_first
                    save_first(final_clean,latent_shapes,executor,seed,total)
                except Exception:
                    LOG.exception("H3 一采预存失败，继续使用完整内存结果")
                finally:
                    final_clean=None
            notify("完成",total)
            return result
        except BaseException:
            notify("中断或失败")
            raise

def attach(model,timer):
    import comfy.patcher_extension as pe
    clone=model.clone()
    clone.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,"h3_unified_timer_"+timer.stage,timer)
    install_blocks(clone,timer.stage)
    return (clone,)

class First:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",)},"hidden":{"unique_id":"UNIQUE_ID"}}
    RETURN_TYPES=("MODEL",)
    CATEGORY="H3/统一版"
    FUNCTION="route"
    def route(self,model,unique_id):
        return attach(model,Timer(unique_id,"一采"))

class Route:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"engine":([NATIVE,"原生兼容模式"],)},
                "hidden":{"unique_id":"UNIQUE_ID"}}
    def check_lazy_status(self,**kwargs):
        return []
    RETURN_TYPES=("MODEL",)
    FUNCTION="route"
    CATEGORY="H3/统一版"
    def route(self,model,engine,unique_id):
        if engine != NATIVE:
            return (model,)
        return attach(model, Timer(unique_id,"二采","原生自动调度"))

NODE_CLASS_MAPPINGS={"H3UnifiedPass2":Route,"H3UnifiedPass1":First,"H3UnifiedVAE":SolBudget,"H3U_SolStreamVideoExport":H3U_SolStreamVideoExport}
NODE_DISPLAY_NAME_MAPPINGS={"H3UnifiedPass2":"H3 · 二采调度","H3UnifiedPass1":"H3 · 一采计时","H3UnifiedVAE":"H3 · 音视频校验与解码限峰","H3U_SolStreamVideoExport":"H3 · Sol-VAE 边解边压流式直出"}
for cls in [*NODE_LIST,*OPT_NODE_LIST,*LONGSEQ_NODE_LIST]:
    schema=cls.GET_SCHEMA()
    NODE_CLASS_MAPPINGS[schema.node_id]=cls
    NODE_DISPLAY_NAME_MAPPINGS[schema.node_id]="H3 · "+(schema.display_name or schema.node_id)
