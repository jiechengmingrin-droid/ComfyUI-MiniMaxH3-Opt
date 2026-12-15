import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Lightweight native <video> preview widget for H3U_SolStreamVideoExport.
// Keeps H3Unified/web/status.js untouched and works without VHS JS hooks.
const TARGET_CLASS = "H3U_SolStreamVideoExport";

function buildViewUrl(info) {
    const params = new URLSearchParams({
        filename: info.filename || "",
        subfolder: info.subfolder || "",
        type: info.type || "output",
        t: String(Date.now()),
    });
    return api.apiURL(`/view?${params.toString()}`);
}

function attachStreamPreview(node) {
    if (node._h3StreamPreviewAttached) return;
    node._h3StreamPreviewAttached = true;

    const container = document.createElement("div");
    container.style.cssText =
        "width:100%;display:flex;flex-direction:column;align-items:center;gap:4px;padding:4px 0;box-sizing:border-box;";

    const video = document.createElement("video");
    video.controls = true;
    video.loop = true;
    video.muted = true;
    video.autoplay = true;
    video.playsInline = true;
    video.style.cssText =
        "width:100%;max-height:360px;border-radius:6px;background:#0b1116;display:none;object-fit:contain;";

    const caption = document.createElement("div");
    caption.style.cssText =
        "width:100%;font:12px/1.4 sans-serif;color:#9bb5c7;text-align:center;word-break:break-all;";
    caption.textContent = "等待 Sol-VAE 流式直出成片...";

    container.appendChild(video);
    container.appendChild(caption);

    const widget = node.addDOMWidget("h3_stream_preview", "preview", container, {
        serialize: false,
        hideOnZoom: false,
        getValue() {
            return null;
        },
        setValue() {},
    });
    widget.computeSize = (width) => [width, video.style.display === "none" ? 32 : 280];

    node._updateH3StreamPreview = (info) => {
        if (!info || !info.filename) return;
        video.src = buildViewUrl(info);
        video.style.display = "block";
        caption.textContent = info.filename;
        node.setSize?.([Math.max(node.size[0], 340), Math.max(node.size[1], 560)]);
        node.setDirtyCanvas?.(true, true);
    };
}

app.registerExtension({
    name: "H3.Unified.SolStreamPreview",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== TARGET_CLASS) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const ret = origCreated?.apply(this, args);
            attachStreamPreview(this);
            return ret;
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            origExecuted?.apply(this, arguments);
            attachStreamPreview(this);
            const item = message?.gifs?.[0];
            if (item) {
                this._updateH3StreamPreview?.(item);
            }
        };
    },
});
