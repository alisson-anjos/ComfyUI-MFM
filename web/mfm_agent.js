// MFM VLM Agent: live view on the node (what the model looks at, its reply as it types, the actions) with
// Stop / Pause / Resume.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "MFM_VLMAgent";

function el(tag, style = {}, text = "") {
  const e = document.createElement(tag);
  Object.assign(e.style, style);
  if (text) e.textContent = text;
  return e;
}

function makePanel(node) {
  const root = el("div", { display: "flex", flexDirection: "column", gap: "4px", width: "100%", font: "11px sans-serif", color: "#ddd" });
  const bar = el("div", { display: "flex", gap: "4px", alignItems: "center" });
  const status = el("span", { flex: "1", opacity: 0.8 }, "idle");
  const btn = (label, action, color) => {
    const b = el("button", { background: color, color: "#eee", border: "1px solid #555", borderRadius: "4px", padding: "2px 8px", cursor: "pointer" }, label);
    b.onclick = () => api.fetchApi(`/mfm/agent/${encodeURIComponent(node.id)}/${action}`, { method: "POST" });
    return b;
  };
  const pause = btn("⏸ Pause", "pause", "#333");
  const resume = btn("▶ Resume", "resume", "#333");
  bar.append(status, pause, resume, btn("■ Stop", "stop", "#5a2a2a"));
  const img = el("img", { width: "100%", objectFit: "contain", maxHeight: "260px", background: "#111", borderRadius: "4px", display: "none" });
  const reply = el("pre", { whiteSpace: "pre-wrap", margin: 0, maxHeight: "70px", overflow: "auto", background: "#151515", padding: "4px", borderRadius: "4px", color: "#9fd" });
  const log = el("pre", { whiteSpace: "pre-wrap", margin: 0, maxHeight: "140px", overflow: "auto", background: "#151515", padding: "4px", borderRadius: "4px" });
  root.append(bar, img, reply, log);
  const w = node.addDOMWidget("agent_live", "mfm_agent_live", root, { serialize: false, hideOnZoom: false });
  w.computeSize = () => [node.size[0], 520];
  return { status, img, reply, log, lines: [] };
}

api.addEventListener("mfm.agent", ({ detail }) => {
  const node = app.graph?.getNodeById?.(Number(detail.node)) ?? app.graph?.getNodeById?.(detail.node);
  const p = node?.__mfmAgentPanel;
  if (!p) return;
  if (detail.phase) {
    const where = detail.span ? ` · frames ${detail.span[0]}-${detail.span[1]}` : "";
    const fr = detail.frame !== undefined ? ` · frame ${detail.frame}` : "";
    p.status.textContent = `${detail.phase}${where}${fr}`;
  }
  if (detail.image) { p.img.src = detail.image; p.img.style.display = "block"; }
  if (detail.text !== undefined) p.reply.textContent = detail.text;
  if (detail.log) {
    p.lines.push(detail.log);
    if (p.lines.length > 200) p.lines.shift();
    p.log.textContent = p.lines.join("\n");
    p.log.scrollTop = p.log.scrollHeight;
  }
});

app.registerExtension({
  name: "MFM.VLMAgent",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      this.__mfmAgentPanel = makePanel(this);
      return r;
    };
  },
});
