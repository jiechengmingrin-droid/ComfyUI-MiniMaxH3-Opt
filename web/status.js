import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Runtime only. No widget values, prompt text or run history are stored in the graph.
const classes = new Set(["H3UnifiedPass1", "H3UnifiedPass2"]);
const state = new WeakMap();
const buckets = {H3U_CachedReferenceToVideo:"条件",LatentUpscale:"放大",VAEDecode:"视频解码",VAEDecodeAudio:"音频解码",H3U_SolStreamVideoExport:"导出"};
const nodes = () => (app.graph?._nodes ?? []).filter(n => classes.has(n.comfyClass ?? n.type));
let run = null;
function change(n, values) {
    state.set(n, {...state.get(n), ...values});
    n.setDirtyCanvas?.(true, false);
}
function advance(node) {
    if (!run) return;
    const now = performance.now();
    const key = buckets[app.graph?.getNodeById?.(run.last)?.comfyClass];
    if (key) run.times[key] = (run.times[key] ?? 0) + (now - run.tick)/1000;
    run.last = String(node ?? "").split(":").pop();
    run.tick = now;
}
function finish(d, failed) {
    if (!run || (d?.prompt_id && d.prompt_id !== run.id)) return;
    advance(null);
    const wall = (performance.now()-run.start)/1000;
    for (const n of run.nodes) {
        const old = state.get(n);
        const summary = Object.entries(run.times).map(([k,s])=>k+" "+s.toFixed(1)+"s").join("   ");
        change(n, {
            phase: failed && old?.phase !== "完成" ? "任务中断" : old?.engine ? old.phase : "未执行或复用缓存",
            live:null,why:null,foot: "整单 "+wall.toFixed(1)+"s",
            detail: n.type === "H3UnifiedPass2" ? summary : "采样计时含模型准备与预览回调"
        });
    }
    run=null;
}
function draw(n,ctx) {
    if (n.flags?.collapsed) return;
    const s = state.get(n) ?? {};
    const w=n.size[0]-28, y=n.size[1]-106;
    if (w<190 || y<48) return;
    ctx.save();
    ctx.fillStyle="#10212b";
    ctx.fillRect(14,y,w,94);
    const tone = s.phase==="中断或失败" || s.phase==="任务中断" ? "#ff9d91" :
        s.engine==="原生" && n.type==="H3UnifiedPass2" && s.reason!=="已选择原生" ? "#ffc675" : "#76e4cb";
    ctx.fillStyle=tone;
    ctx.fillRect(14,y,3,94);
    ctx.font="600 15px sans-serif";
    ctx.textAlign="left";
    const title=s.live || (s.engine ? "实际引擎  "+s.engine+"    "+s.phase : (s.phase ?? "等待本次采样"));
    ctx.fillText(title,29,y+23,w-169);
    ctx.textAlign="right";
    ctx.fillStyle="#f2f8ff";
    const elapsed=s.seconds!=null ? s.seconds.toFixed(1)+" 秒" : "";
    ctx.fillText((s.total ? s.step+"/"+s.total+"    " : "")+elapsed, w+1,y+23,150);
    ctx.font="13px sans-serif";
    ctx.textAlign="left";
    ctx.fillStyle="#d2e1eb";
    ctx.fillText(s.why ?? s.reason ?? "本次运行的实际路径和用时将在此显示",29,y+51,w-147);
    ctx.textAlign="right";
    ctx.fillText(s.foot ?? "",w+1,y+51,118);
    ctx.fillStyle="#a4bbce";
    ctx.textAlign="left";
    ctx.fillText(s.detail || "长序列显示当前层，步数在整步完成后更新",29,y+77,w-26);
    ctx.restore();
}
app.registerExtension({
    name:"H3.Unified.Status",
    beforeRegisterNodeDef(type, data) {
        if (!classes.has(data.name)) return;
        const old=type.prototype.onDrawForeground;
        type.prototype.onDrawForeground=function(ctx,...args){
            old?.call(this,ctx,...args);
            draw(this,ctx);
        };
    },
    setup() {
        api.addEventListener("execution_start",({detail:d})=>{
            const active=nodes();
            const now=performance.now();
            run={id:d.prompt_id,nodes:active,start:now,tick:now,times:{},last:null};
            for (const n of active) {state.delete(n);change(n,{phase:"等待采样"});}
        });
        api.addEventListener("executing",({detail:d})=>advance(d?.node ?? d));
        api.addEventListener("h3_unified_status",({detail:d})=>{
            if (run && d.prompt_id && d.prompt_id!==run.id) return;
            if (!d.node && d.phase==="调度") {
                for (const item of run?.nodes ?? []) change(item,{live:d.stage+" · "+d.engine,why:d.reason});
                return;
            }
            const n=(run?.nodes ?? nodes()).find(n=>String(n.id)===String(d.node));
            if (!n) return;
            if (d.phase==="调度") {
                change(n,{live:d.stage+" · "+d.engine,why:d.reason});
            } else {
                change(n,{...d,live:null,why:null});
            }
        });
        api.addEventListener("execution_success",e=>finish(e.detail,false));
        for (const name of ["execution_error","execution_interrupted"]) api.addEventListener(name,e=>finish(e.detail,true));
    }
});
