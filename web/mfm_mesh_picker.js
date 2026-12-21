/**
 * MFM Mesh Picker: the panel of the node, built like the BFS Video Segment Picker. On top the two people (1 blue =
 * Picture 1, 2 red = Picture 2) and the run buttons with a live status; then a strip of frames (✓ picked, ↔ tracked,
 * ⚠ lost), the whole video as a scrubber (tracked people, or the meshes after a full run) and below the open frame:
 * Super SAM's people outlined, hover to see one, click to give it to the active person; 📍 points make an object for
 * anything it missed. State: the hidden `selection` widget, {"frames": {"f": {"1": {selected, added}, "2": {...}}}}.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createApp, h, ref, reactive, computed, watch, nextTick, onMounted, onBeforeUnmount } from "./vendor/vue.esm-browser.prod.mjs";

const NODE = "MFM_MeshPicker";
const PEOPLE = [["1", "#4f8cff", "blue"], ["2", "#ff4f5e", "red"]];
const STRIP_EVEN = 14;
const fileUrl = f => api.apiURL(`/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder || "")}&type=${f.type || "temp"}`);
const hexRgb = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16));

function parse(text) {
  let s = {};
  try { s = JSON.parse(text || "{}") || {}; } catch { s = {}; }
  const out = {};
  for (const [f, per] of Object.entries(s.frames || {})) {
    if (!per || typeof per !== "object") continue;
    out[f] = {};
    for (const [k, v] of Object.entries(per)) {
      if (!PEOPLE.some(p => p[0] === k) || !v) continue;
      out[f][k] = { selected: Array.isArray(v.selected) ? v.selected.map(String) : [], added: Array.isArray(v.added) ? v.added : [] };
    }
  }
  return { frames: out, extra: Array.isArray(s.extra) ? s.extra.map(Number).filter(Number.isFinite) : [], active: Number(s.active) || 0 };
}

// a run from the panel only loads the frames or only tracks: the prompt's copy of the selection says which
const runMode = new Map();
let wrapped = false;
function wrapQueue() {
  if (wrapped) return;
  wrapped = true;
  const orig = api.queuePrompt.bind(api);
  api.queuePrompt = async function (number, p, opts) {
    for (const id of opts?.partialExecutionTargets || []) {
      const out = p?.output?.[String(id)];
      if (out?.class_type !== NODE || !runMode.has(String(id))) continue;
      try { const sel = JSON.parse(out.inputs.selection || "{}"); sel.run = runMode.get(String(id)); out.inputs.selection = JSON.stringify(sel); } catch { /* leave it */ }
    }
    return orig(number, p, opts);
  };
}

// the wheel over the panel zooms the graph, except over something that scrolls
function wheelToCanvas(el) {
  el.addEventListener("wheel", e => {
    if (!(e.ctrlKey || e.metaKey)) {
      for (let n = e.target; n && n !== el; n = n.parentElement) {
        const cs = getComputedStyle(n);
        if (/(auto|scroll)/.test(cs.overflowX + cs.overflowY) && (n.scrollWidth > n.clientWidth + 1 || n.scrollHeight > n.clientHeight + 1)) return;
      }
    }
    const canvas = app.canvas?.canvas;
    if (!canvas) return;
    e.preventDefault(); e.stopPropagation();
    canvas.dispatchEvent(new WheelEvent("wheel", { deltaX: e.deltaX, deltaY: e.deltaY, deltaMode: e.deltaMode, clientX: e.clientX, clientY: e.clientY,
      ctrlKey: e.ctrlKey, shiftKey: e.shiftKey, altKey: e.altKey, metaKey: e.metaKey, bubbles: true, cancelable: true }));
  }, { passive: false });
}

let styled = false;
function styles() {
  if (styled) return;
  styled = true;
  const css = document.createElement("style");
  css.textContent = `
.mmp{--card:#1b1d21;--line:#2e3138;--muted:#8b919c;--text:#e3e6eb;--accent:#3b82f6;--ok:#22c55e;--trk:#60a5fa;--bad:#f43f5e;
  position:absolute;inset:0;display:flex;flex-direction:column;gap:6px;padding:6px;box-sizing:border-box;font:12px system-ui,sans-serif;color:var(--text);overflow:hidden}
.mmp *{box-sizing:border-box}
.mmp .card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 8px;display:flex;flex-direction:column;gap:6px;flex:0 0 auto}
.mmp .row{display:flex;align-items:center;gap:8px;min-width:0}
.mmp .sp{flex:1}
.mmp .muted{color:var(--muted);font-size:11px}
.mmp .btn{background:#2a2d34;border:1px solid #3a3e47;color:var(--text);border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit;white-space:nowrap}
.mmp .btn:hover:not(:disabled){background:#343843}
.mmp .btn:disabled{opacity:.45;cursor:default}
.mmp .btn.pri{background:var(--accent);border-color:#4b8ff7;color:#fff;font-weight:600}
.mmp .btn.pri:hover:not(:disabled){background:#4b8ff7}
.mmp .btn.on{background:#2b3f63;border-color:var(--accent);color:#fff}
.mmp .chk{display:flex;align-items:center;gap:4px;color:var(--muted);font-size:11px;cursor:pointer;user-select:none}
.mmp .subj{display:flex;gap:4px;flex-wrap:wrap}
.mmp .subj .t{display:flex;align-items:center;gap:5px;border:1px solid var(--line);background:#23262c;border-radius:999px;padding:3px 10px 3px 6px;cursor:pointer;color:var(--muted);font-weight:600}
.mmp .subj .t i{width:10px;height:10px;border-radius:50%;display:block}
.mmp .subj .t.on{color:#fff;border-color:currentColor;background:#2b2f37}
.mmp .subj .t .n{font-weight:400;color:var(--muted);font-size:11px}
.mmp .subj .t .clr{display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;border-radius:50%;margin-left:2px;font-size:10px;background:rgba(255,255,255,.15);color:#fff}
.mmp .subj .t .clr:hover{background:var(--bad)}
.mmp .stat{display:flex;align-items:center;gap:8px;font-size:11px;color:#cfd6e0}
.mmp .stat .pb{flex:0 0 110px;height:5px;background:#2a2d34;border-radius:3px;overflow:hidden}
.mmp .stat .pb i{display:block;height:100%;transition:width .3s}
.mmp .stat .txt{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mmp .stat .tog{cursor:pointer;color:var(--trk);user-select:none}
.mmp .log{max-height:90px;overflow:auto;background:#141518;border:1px solid var(--line);border-radius:6px;padding:4px 6px;font:11px ui-monospace,monospace;color:#aab}
.mmp .counts{display:flex;gap:10px;font-size:11px;color:var(--muted)}
.mmp .strip{display:flex;gap:5px;overflow-x:auto;padding-bottom:2px}
.mmp .fr{position:relative;flex:0 0 auto;width:96px;height:58px;border-radius:6px;background:#111 center/cover no-repeat;cursor:pointer;border:2px solid transparent;outline:1px solid var(--line)}
.mmp .fr.on{border-color:#f5b041}
.mmp .fr .b{position:absolute;left:3px;bottom:3px;font-size:10px;background:rgba(0,0,0,.7);padding:0 4px;border-radius:3px}
.mmp .fr .s{position:absolute;right:3px;top:3px;font-size:11px;font-weight:700;padding:0 4px;border-radius:3px;background:rgba(0,0,0,.7)}
.mmp .fr .s.picked{color:var(--ok)}.mmp .fr .s.tracked{color:var(--trk)}.mmp .fr .s.lost{color:var(--bad)}
.mmp .fr .dots{position:absolute;left:3px;top:3px;display:flex;gap:2px}
.mmp .fr .dots i{width:8px;height:8px;border-radius:50%;border:1px solid #000;display:block}
.mmp .tl{display:flex;gap:10px;align-items:center}
.mmp .tl img{height:110px;border-radius:6px;border:1px solid var(--line);flex:0 0 auto;cursor:pointer}
.mmp .tl .scrub{flex:1;display:flex;flex-direction:column;gap:6px;min-width:140px}
.mmp .tl .track{position:relative;height:18px}
.mmp .tl .track .bg{position:absolute;left:0;right:0;top:7px;height:4px;border-radius:2px}
.mmp .tl .track input{position:absolute;inset:0;width:100%;margin:0;background:transparent;-webkit-appearance:none;appearance:none}
.mmp .tl .track input::-webkit-slider-runnable-track{background:transparent;height:18px}
.mmp .tl .track input::-moz-range-track{background:transparent}
.mmp .tl .track input::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;margin-top:2px;border-radius:50%;background:#fff;border:2px solid var(--accent);cursor:pointer}
.mmp .tl .track input::-moz-range-thumb{width:12px;height:12px;border-radius:50%;background:#fff;border:2px solid var(--accent);cursor:pointer}
.mmp .tl .fn{font-variant-numeric:tabular-nums;font-weight:600}
.mmp .chips{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.mmp .chips .c{display:flex;align-items:center;gap:4px;border:1px solid #6b2a37;background:#2e1a1f;color:#fecdd3;border-radius:999px;padding:1px 8px;cursor:pointer;font-size:11px}
.mmp .chips .c:hover{background:#45222b}
.mmp .chips .c i{width:8px;height:8px;border-radius:50%;display:block}
.mmp .chips .okk{color:var(--ok);font-size:11px}
.mmp .pane{flex:1;min-height:260px;display:flex;flex-direction:column;gap:6px;border:1px solid var(--line);border-radius:8px;padding:6px;background:#16171a}
.mmp .stage{flex:1;min-height:160px;position:relative;display:flex;align-items:center;justify-content:center;background:#0f0f10;border-radius:6px;overflow:hidden}
.mmp .frame{position:relative}
.mmp .frame img,.mmp .frame canvas{position:absolute;inset:0;width:100%;height:100%;user-select:none}
.mmp .frame canvas{cursor:pointer}
.mmp .frame.points canvas{cursor:crosshair}
.mmp .pt{position:absolute;width:12px;height:12px;margin:-6px 0 0 -6px;border-radius:50%;border:2px solid #fff;cursor:pointer;box-shadow:0 0 3px #000}
.mmp .pt.pos{background:var(--ok)}.mmp .pt.neg{background:var(--bad)}
.mmp .tip{position:absolute;left:6px;top:6px;background:rgba(0,0,0,.75);padding:2px 6px;border-radius:4px;pointer-events:none}
.mmp .spin{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.45);color:#fff;font-weight:600;pointer-events:none}
.mmp .list{display:flex;flex-wrap:wrap;gap:4px;max-height:60px;overflow:auto}
.mmp .chip{display:flex;align-items:center;gap:4px;padding:2px 8px;border-radius:999px;border:1px solid #3a3e47;background:#23262c;cursor:pointer;font-size:11px}
.mmp .chip .sw{width:9px;height:9px;border-radius:50%}
.mmp .chip .x{color:#999}.mmp .chip .x:hover{color:var(--bad)}
.mmp .empty{color:var(--muted);text-align:center;padding:14px;line-height:1.6}
.mmp .err{color:#f77;font-size:11px}
`;
  document.head.appendChild(css);
}

/** A mask PNG (white on transparent) as a hit map, with its fill and outline canvases per color (made on first use). */
function loadMask(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const w = img.naturalWidth, hh = img.naturalHeight;
      const c = document.createElement("canvas"); c.width = w; c.height = hh;
      const g = c.getContext("2d"); g.drawImage(img, 0, 0);
      const a = g.getImageData(0, 0, w, hh).data, hit = new Uint8Array(w * hh);
      for (let i = 0; i < hit.length; i++) hit[i] = a[i * 4 + 3] > 127 ? 1 : 0;
      const r = Math.max(1, Math.round(Math.max(w, hh) / 400)), edge = new Uint8Array(w * hh);
      for (let y = 0; y < hh; y++) for (let x = 0; x < w; x++) {
        if (!hit[y * w + x]) continue;
        let e = false;
        for (let dy = -r; dy <= r && !e; dy++) for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= hh || !hit[yy * w + xx]) { e = true; break; }
        }
        edge[y * w + x] = e ? 1 : 0;
      }
      const cache = new Map();
      const paint = (bits, rgb) => {
        const cv = document.createElement("canvas"); cv.width = w; cv.height = hh;
        const cg = cv.getContext("2d"), px = cg.createImageData(w, hh);
        for (let i = 0; i < bits.length; i++) if (bits[i]) { px.data[i * 4] = rgb[0]; px.data[i * 4 + 1] = rgb[1]; px.data[i * 4 + 2] = rgb[2]; px.data[i * 4 + 3] = 255; }
        cg.putImageData(px, 0, 0); return cv;
      };
      resolve({ w, h: hh, hit,
        fill: rgb => { const k = `f${rgb}`; if (!cache.has(k)) cache.set(k, paint(hit, rgb)); return cache.get(k); },
        edge: rgb => { const k = `e${rgb}`; if (!cache.has(k)) cache.set(k, paint(edge, rgb)); return cache.get(k); } });
    };
    img.onerror = reject;
    img.src = fileUrl(file);
  });
}

app.registerExtension({
  name: "MFM.MeshPicker",
  async nodeCreated(node) {
    if (node.comfyClass !== NODE) return;
    styles(); wrapQueue();
    const widget = node.widgets?.find(w => w.name === "selection");
    if (widget) {   // the JSON stays a widget (saved with the workflow) but is never shown
      widget.type = "hidden"; widget.hidden = true; widget.computeSize = () => [0, -4];
      widget.options = { ...(widget.options || {}), hidden: true, serialize: true };
      widget.serializeValue = () => widget.value;
    }
    const st = reactive(parse(widget?.value));
    const save = () => {
      if (widget) widget.value = JSON.stringify({ frames: st.frames, extra: st.extra, active: st.active });
      node.graph?.setDirtyCanvas(true);
    };
    const run = ref(null);                // the node's last output (mfm_meshpick)
    const person = ref("1");              // the person clicks give objects to
    const mode = ref("select");           // "select" | "points"
    const points = ref([]);
    const view = ref(null);               // {frame, width, height, image, objects, tracks} of the open frame
    const masks = new Map();              // mask filename -> loadMask result (not reactive)
    const ready = ref(0);
    const hover = ref(null);
    const busy = ref(""), error = ref("");
    const live = reactive({ text: "", progress: null, elapsed: 0, log: [], open: false, running: false });
    const auto = ref(localStorage.getItem("mfm_meshpick_auto") === "1");
    const tlPos = ref(0);
    const stageEl = ref(null), canvasEl = ref(null);
    const fit = reactive({ w: 0, h: 0 });
    let nextId = 1 + Math.max(0, ...Object.values(st.frames).flatMap(per => Object.values(per).flatMap(v => v.added.map(a => +String(a.id).replace(/\D/g, "") || 0))));

    const colorOf = k => hexRgb(PEOPLE[+k - 1][1]);
    const selOf = (f, k) => st.frames[String(f)]?.[k]?.selected || [];
    const ownerOf = (f, id) => PEOPLE.map(p => p[0]).find(k => selOf(f, k).includes(id)) || null;
    const picked = k => Object.keys(st.frames).filter(f => selOf(f, k).length).map(Number).sort((a, b) => a - b);
    const statusAt = (f, k) => {
      if (selOf(f, k).length) return ["picked", "✓"];
      if (run.value?.status?.[k]?.[f] === "t") return ["tracked", "↔"];
      if ((run.value?.lost || []).some(r => String(r.person) === k && f >= r.start && f <= r.end)) return ["lost", "⚠"];
      return ["", ""];
    };
    const stripFrames = computed(() => {
      const n = run.value?.count || 0;
      if (!n) return [];
      const set = new Set(), m = Math.min(n, STRIP_EVEN);
      for (let i = 0; i < m; i++) set.add(Math.round(i * (n - 1) / Math.max(1, m - 1)));
      for (const [k] of PEOPLE) picked(k).forEach(f => f < n && set.add(f));
      st.extra.forEach(f => f < n && set.add(f));
      set.add(Math.min(n - 1, st.active));
      return [...set].sort((a, b) => a - b);
    });
    const thumbOf = f => {
      const t = run.value?.thumbs || [];
      let best = t[0];
      for (const x of t) if (Math.abs(x.f - f) < Math.abs(best.f - f)) best = x;
      return best;
    };
    const timeline = computed(() => run.value?.timeline || run.value?.thumbs || []);
    const tlAt = () => timeline.value[Math.max(0, Math.min(tlPos.value, timeline.value.length - 1))];

    // ---- runs
    const queue = async (kind, label) => {
      error.value = ""; busy.value = label;
      runMode.set(String(node.id), kind);
      try { const p = await app.graphToPrompt(); await api.queuePrompt(0, p, { partialExecutionTargets: [String(node.id)] }); }
      catch (e) { busy.value = ""; error.value = String(e.message || e); }
      finally { runMode.delete(String(node.id)); }
    };
    const load = () => queue("load", "loading the frames…");
    const track = () => queue("track", "tracking…");
    let autoTimer = null;
    const changed = () => {          // a pick changed: save; once tracked, track again by itself (1.5 s after the last click)
      save();
      if (!auto.value || !run.value?.tracked?.length) return;
      clearTimeout(autoTimer); busy.value = "auto-track in 1.5 s…";
      autoTimer = setTimeout(track, 1500);
    };

    // ---- the open frame
    let reqId = 0;
    async function openFrame(f) {
      if (!run.value) return;
      f = Math.max(0, Math.min(run.value.count - 1, Math.round(f)));
      if (st.active !== f) { st.active = f; save(); }
      points.value = []; hover.value = null;
      const my = ++reqId;
      busy.value = `Super SAM is finding “${run.value.prompt || "person"}” on frame ${f}…`; error.value = "";
      try {
        const r = await api.fetchApi("/mfm/meshpick/frame", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sid: run.value.sid, frame: f, state: { frames: st.frames } }) });
        const j = await r.json();
        if (my !== reqId) return;
        if (!r.ok || j.error) throw new Error(j.error || r.statusText);
        await Promise.all([...j.objects.map(o => o.mask), ...j.tracks.map(t => t.mask)].map(async m => {
          if (!masks.has(m.filename)) { try { masks.set(m.filename, await loadMask(m)); } catch { /* drawn when it loads */ } }
        }));
        if (my !== reqId) return;
        view.value = j; ready.value++;
      } catch (e) { if (my === reqId) error.value = String(e.message || e); }
      finally { if (my === reqId) busy.value = ""; }
    }
    function relayout() {
      const el = stageEl.value, d = view.value;
      if (!el || !d) return;
      const s = Math.min((el.clientWidth - 2) / d.width, (el.clientHeight - 2) / d.height);
      fit.w = Math.max(1, Math.floor(d.width * s)); fit.h = Math.max(1, Math.floor(d.height * s));
    }
    function draw() {
      const c = canvasEl.value, d = view.value;
      if (!c || !d) return;
      if (c.width !== d.width || c.height !== d.height) { c.width = d.width; c.height = d.height; }
      const g = c.getContext("2d"), W = c.width, H = c.height, f = d.frame;
      g.clearRect(0, 0, W, H);
      for (const t of d.tracks) {        // where a person was tracked to (not picked here): a light tint
        const m = masks.get(t.mask.filename);
        if (!m || selOf(f, String(t.person)).length) continue;
        g.globalAlpha = .28; g.drawImage(m.fill(colorOf(t.person)), 0, 0, W, H);
        g.globalAlpha = .8; g.drawImage(m.edge(colorOf(t.person)), 0, 0, W, H);
      }
      for (const o of [...d.objects].sort((a, b) => b.area - a.area)) {   // biggest first: small ones stay on top
        const m = masks.get(o.mask.filename);
        if (!m) continue;
        const own = ownerOf(f, o.id), hov = hover.value === o.id && mode.value === "select";
        const col = own ? colorOf(own) : hov ? colorOf(person.value) : [235, 235, 235];
        if (own || hov) { g.globalAlpha = own ? (hov ? .6 : .45) : .32; g.drawImage(m.fill(col), 0, 0, W, H); }
        g.globalAlpha = own || hov ? 1 : .7; g.drawImage(m.edge(col), 0, 0, W, H);
      }
      g.globalAlpha = 1;
      g.font = `bold ${Math.max(14, Math.round(H / 30))}px system-ui`; g.textAlign = "center"; g.textBaseline = "middle";
      for (const o of d.objects) {       // the person number on what is picked
        const own = ownerOf(f, o.id);
        if (!own) continue;
        const [bx, by, bw] = o.box, r = Math.max(11, H / 42), x = (bx + bw / 2) * W, y = by * H + r + 4;
        g.fillStyle = PEOPLE[+own - 1][1]; g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fill();
        g.lineWidth = 2; g.strokeStyle = "#fff"; g.stroke(); g.fillStyle = "#fff"; g.fillText(own, x, y + 1);
      }
    }
    watch([ready, hover, person, mode, () => JSON.stringify(st.frames[String(view.value?.frame)] || {}), () => fit.w, () => fit.h], () => nextTick(draw));
    watch(view, () => nextTick(() => { relayout(); draw(); }));

    const at = e => { const r = canvasEl.value.getBoundingClientRect(); return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) }; };
    function objectAt(p) {
      let best = null;
      for (const o of view.value?.objects || []) {
        const m = masks.get(o.mask.filename);
        if (!m) continue;
        if (m.hit[Math.min(m.h - 1, Math.floor(p.y * m.h)) * m.w + Math.min(m.w - 1, Math.floor(p.x * m.w))] && (!best || o.area < best.area)) best = o;
      }
      return best;
    }
    const entry = (f, k) => {
      const key = String(f);
      st.frames[key] = st.frames[key] || {};
      st.frames[key][k] = st.frames[key][k] || { selected: [], added: [] };
      return st.frames[key][k];
    };
    function toggle(id) {      // one object belongs to one person on a frame
      const f = view.value.frame, k = person.value, e = entry(f, k);
      if (e.selected.includes(id)) e.selected = e.selected.filter(i => i !== id);
      else {
        e.selected = [...e.selected, id];
        for (const [o] of PEOPLE) if (o !== k && st.frames[String(f)]?.[o]) st.frames[String(f)][o].selected = st.frames[String(f)][o].selected.filter(i => i !== id);
      }
      changed();
    }
    function onPointer(e) {
      if (!view.value) return;
      e.preventDefault(); e.stopPropagation();
      const p = at(e);
      if (mode.value === "points") { points.value = [...points.value, { x: +p.x.toFixed(4), y: +p.y.toFixed(4), label: (e.button === 2 || e.shiftKey) ? 0 : 1 }]; return; }
      const o = objectAt(p);
      if (o) toggle(o.id);
    }
    function onMove(e) { if (view.value && mode.value === "select") hover.value = objectAt(at(e))?.id ?? null; }
    async function addPoints() {
      if (!points.value.some(p => p.label) || !view.value) return;
      const f = view.value.frame, ent = { id: `p${nextId++}`, points: points.value };
      busy.value = "SAM 3.1 is segmenting the points…"; error.value = "";
      try {
        const r = await api.fetchApi("/mfm/meshpick/points", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sid: run.value.sid, frame: f, entry: ent }) });
        const j = await r.json();
        if (!r.ok || j.error) throw new Error(j.error || r.statusText);
        for (const o of j.objects) if (!masks.has(o.mask.filename)) masks.set(o.mask.filename, await loadMask(o.mask));
        const e = entry(f, person.value);
        e.added = [...e.added, ent];
        view.value = { ...view.value, objects: [...view.value.objects, ...j.objects] };
        toggle(ent.id);
        points.value = []; mode.value = "select";
      } catch (err) { error.value = String(err.message || err); } finally { busy.value = ""; }
    }
    function removeEntry(id) {
      const f = String(view.value.frame);
      for (const v of Object.values(st.frames[f] || {})) { v.added = v.added.filter(a => a.id !== id); v.selected = v.selected.filter(i => i !== id); }
      view.value = { ...view.value, objects: view.value.objects.filter(o => o.id !== id) };
      changed();
    }
    const clearPerson = k => {
      for (const per of Object.values(st.frames)) if (per[k]) per[k].selected = [];
      changed();
    };
    const addFrame = f => { f = Math.round(f); if (!st.extra.includes(f)) st.extra = [...st.extra, f]; openFrame(f); };
    const lostTrack = () => {
      const n = Math.max(1, (run.value?.count || 1) - 1), runs = run.value?.lost || [];
      if (!runs.length) return "#3a3e47";
      const stops = ["#3a3e47 0%"];
      for (const r of [...runs].sort((a, b) => a.start - b.start)) {
        const a = (100 * r.start / n).toFixed(2), b = (100 * Math.max(r.end, r.start + .5) / n).toFixed(2);
        stops.push(`#3a3e47 ${a}%`, `#f43f5e ${a}%`, `#f43f5e ${b}%`, `#3a3e47 ${b}%`);
      }
      return `linear-gradient(90deg, ${stops.join(", ")}, #3a3e47 100%)`;
    };
    const counts = () => {
      const n = run.value?.count || 0, k = person.value;
      let p = 0, t = 0, l = 0;
      for (let f = 0; f < n; f++) { const [c] = statusAt(f, k); if (c === "picked") p++; else if (c === "tracked") t++; else if (c === "lost") l++; }
      return { p, t, l, n };
    };

    // ---- server events
    const onStatus = e => {
      const d = e.detail || {};
      if (String(d.node) !== String(node.id)) return;
      live.text = d.text; live.elapsed = d.elapsed || 0; live.running = (d.progress ?? 0) < 1;
      if (d.progress !== null && d.progress !== undefined) live.progress = d.progress;
      if (d.log) { live.log.push(`[${(d.elapsed || 0).toFixed(1)}s] ${d.text}`); if (live.log.length > 80) live.log.shift(); }
      if (!live.running && busy.value && !busy.value.startsWith("Super SAM") && !busy.value.startsWith("SAM 3.1")) busy.value = "";
    };
    const onExecuted = e => {
      const d = e.detail;
      if (String(d?.node) !== String(node.id) && String(d?.display_node) !== String(node.id)) return;
      const out = d?.output?.mfm_meshpick?.[0];
      if (!out) return;
      if (run.value?.sid !== out.sid) masks.clear();
      run.value = { ...out, prompt: node.widgets?.find(w => w.name === "prompt")?.value };
      if (busy.value && !busy.value.startsWith("Super SAM")) busy.value = "";
      openFrame(st.active);
    };
    const onDone = () => { if (busy.value && !busy.value.startsWith("Super SAM") && !busy.value.startsWith("SAM 3.1")) busy.value = ""; };
    api.addEventListener("mfm_meshpick_status", onStatus);
    api.addEventListener("executed", onExecuted);
    api.addEventListener("execution_error", onDone); api.addEventListener("execution_success", onDone);
    const onRemoved = node.onRemoved;
    node.onRemoved = function () {
      api.removeEventListener("mfm_meshpick_status", onStatus); api.removeEventListener("executed", onExecuted);
      api.removeEventListener("execution_error", onDone); api.removeEventListener("execution_success", onDone);
      return onRemoved?.apply(this, arguments);
    };

    // ---- the panel
    const root = document.createElement("div");
    root.style.cssText = "position:relative;width:100%;height:100%;min-width:460px;min-height:560px";
    node.addDOMWidget("mfm_mesh_picker", "div", root, { serialize: false, hideOnZoom: false, hideInPanel: true });
    wheelToCanvas(root);

    const Pane = {
      setup() {
        let ro;
        onMounted(() => { ro = new ResizeObserver(relayout); ro.observe(stageEl.value); });
        onBeforeUnmount(() => ro?.disconnect());
        return () => {
          const d = view.value, f = d?.frame;
          const hovered = d?.objects.find(o => o.id === hover.value);
          const segmenting = busy.value.startsWith("Super SAM") || busy.value.startsWith("SAM 3.1");
          return h("div", { class: "pane" }, [
            h("div", { class: "row" }, [
              h("span", { style: "font-weight:600" }, d ? `Frame ${f}` : "Frame"),
              h("button", { class: ["btn", mode.value === "select" && "on"], onClick: () => { mode.value = "select"; points.value = []; } }, "👆 Select"),
              h("button", { class: ["btn", mode.value === "points" && "on"], disabled: !d, onClick: () => { mode.value = "points"; hover.value = null; },
                title: "Place points on someone Super SAM missed (SAM 3.1 segments them)" }, "📍 Points"),
              mode.value === "points" ? [
                h("button", { class: "btn pri", disabled: !points.value.some(p => p.label) || !!busy.value, onClick: addPoints }, `✓ Create object (${points.value.length})`),
                h("button", { class: "btn", disabled: !points.value.length, onClick: () => { points.value = []; } }, "Clear points"),
              ] : null,
              h("span", { class: "sp" }),
              d ? h("span", { class: "muted" }, `${d.objects.length} found · ${PEOPLE.filter(([k]) => selOf(f, k).length).map(([k]) => `P${k} picked`).join(" · ") || "nobody picked here"}`) : null,
            ]),
            h("div", { class: "stage", ref: stageEl, onContextmenu: e => e.preventDefault() }, [
              d ? h("div", { class: ["frame", mode.value === "points" && "points"], style: `width:${fit.w}px;height:${fit.h}px` }, [
                h("img", { src: fileUrl(d.image), draggable: false }),
                h("canvas", { ref: canvasEl, onPointerdown: onPointer, onPointermove: onMove, onPointerleave: () => { hover.value = null; } }),
                ...points.value.map((p, k) => h("div", { class: ["pt", p.label ? "pos" : "neg"], style: `left:${p.x * 100}%;top:${p.y * 100}%`, title: "click to remove",
                  onPointerdown: e => { e.stopPropagation(); points.value = points.value.filter((_, j) => j !== k); } })),
              ]) : h("div", { class: "empty" }, run.value ? (segmenting ? "" : "Click a frame above.") : ["Connect the video and the Super SAM loader, then press ▶ Load frames.", h("br"),
                "Pick person 1 (blue) and person 2 (red) on a frame; pick again where a person comes in or after a cut."]),
              hovered ? h("div", { class: "tip" }, `${hovered.id} · ${hovered.label}${hovered.score != null ? ` · ${hovered.score}` : ""} · click: ${ownerOf(f, hovered.id) === person.value ? "unpick" : `person ${person.value}`}`) : null,
              mode.value === "points" ? h("div", { class: "tip" }, "click = keep · right-click or shift+click = exclude · click a point to remove it") : null,
              segmenting ? h("div", { class: "spin" }, busy.value) : null,
            ]),
            error.value ? h("div", { class: "err" }, error.value) : null,
            d?.objects.length ? h("div", { class: "list" }, d.objects.map(o => {
              const own = ownerOf(f, o.id);
              return h("div", { class: "chip", style: own ? { borderColor: PEOPLE[+own - 1][1] } : null, title: `${(o.area * 100).toFixed(1)}% of the frame`,
                onClick: () => toggle(o.id), onPointerenter: () => { hover.value = o.id; }, onPointerleave: () => { hover.value = null; } }, [
                h("span", { class: "sw", style: { background: own ? PEOPLE[+own - 1][1] : "#666" } }),
                `${o.id} ${o.label}${own ? ` → P${own}` : ""}`,
                o.entry ? h("span", { class: "x", title: "remove this object", onClick: e => { e.stopPropagation(); removeEntry(o.id); } }, "×") : null,
              ]);
            })) : null,
          ]);
        };
      },
    };

    createApp({
      setup: () => () => h("div", { class: "mmp", onKeydown: e => e.stopPropagation() }, [
        h("div", { class: "card" }, [
          h("div", { class: "row" }, [
            h("div", { class: "subj" }, PEOPLE.map(([k, col, name]) => h("span", {
              class: ["t", person.value === k && "on"], style: person.value === k ? { color: col } : null,
              title: `Person ${k} (${name} mesh) = Picture ${k}: clicks pick this person`, onClick: () => { person.value = k; } }, [
              h("i", { style: { background: col } }), h("span", { style: "color:#fff" }, `${k} · ${name}`),
              h("span", { class: "n" }, picked(k).length ? `${picked(k).length} pick${picked(k).length > 1 ? "s" : ""}` : "not picked"),
              picked(k).length ? h("span", { class: "clr", title: `Clear every pick of person ${k}`, onClick: e => { e.stopPropagation(); clearPerson(k); } }, "✕") : null,
            ]))),
            h("span", { class: "sp" }),
            h("button", { class: "btn", onClick: load, title: "Run this node only to load the frames (and what feeds it)" }, run.value ? "↻ Reload" : "▶ Load frames"),
            h("label", { class: "chk", title: "After a pick changes, track again by itself (1.5 s after the last click), once tracked" }, [
              h("input", { type: "checkbox", checked: auto.value, onChange: e => { auto.value = e.target.checked; try { localStorage.setItem("mfm_meshpick_auto", e.target.checked ? "1" : "0"); } catch { /* ignore */ } } }), "auto"]),
            h("button", { class: "btn pri", disabled: !run.value || !PEOPLE.some(([k]) => picked(k).length),
              onClick: track, title: "Track the picked people through the whole video (SAM 3.1). Run the workflow for the meshes." }, "↔ Track people"),
          ]),
          live.text || busy.value ? h("div", { class: "stat" }, [
            h("span", { class: "pb" }, [h("i", { style: { width: `${Math.round(100 * (live.progress ?? 0))}%`, background: live.running ? "#3b82f6" : "#22c55e" } })]),
            h("span", { class: "txt", title: live.text }, busy.value && !live.running ? busy.value : `${live.running ? "⏳" : "✓"} ${live.text} · ${live.elapsed}s`),
            h("span", { class: "tog", onClick: () => { live.open = !live.open; } }, live.open ? "▾ log" : "▸ log"),
          ]) : h("div", { class: "muted" }, "Choose a person, click a frame below, then click that person. Person 1 = blue mesh = Picture 1, person 2 = red = Picture 2."),
          live.open ? h("div", { class: "log" }, live.log.length ? live.log.map((l, i) => h("div", { key: i }, l)) : "no log yet") : null,
        ]),
        h("div", { class: "card" }, [
          h("div", { class: "row" }, [
            h("span", { style: "font-weight:600" }, "Frames"),
            run.value ? h("span", { class: "counts" }, (() => { const c = counts(); return [
              h("span", null, [h("b", { style: "color:#22c55e" }, "✓ "), `${c.p} picked`]),
              h("span", null, [h("b", { style: "color:#60a5fa" }, "↔ "), `${c.t} tracked`]),
              h("span", null, [h("b", { style: "color:#f43f5e" }, "⚠ "), `${c.l} lost`]),
              h("span", { style: { color: PEOPLE[+person.value - 1][1] } }, `person ${person.value}`)]; })()) : null,
          ]),
          stripFrames.value.length ? h("div", { class: "strip" }, stripFrames.value.map(f => {
            const [cls, mark] = statusAt(f, person.value);
            return h("div", { class: ["fr", f === view.value?.frame && "on"], key: f, style: { backgroundImage: `url("${fileUrl(thumbOf(f))}")` }, onClick: () => openFrame(f) }, [
              h("span", { class: "b" }, `f${f}`), mark ? h("span", { class: ["s", cls] }, mark) : null,
              h("span", { class: "dots" }, PEOPLE.filter(([k]) => selOf(f, k).length).map(([, col]) => h("i", { style: { background: col } }))),
            ]);
          })) : h("div", { class: "empty" }, "Press ▶ Load frames: the frames appear here."),
        ]),
        timeline.value.length ? h("div", { class: "card" }, [
          h("div", { class: "tl" }, [
            h("img", { src: fileUrl(tlAt()), title: "click: open this frame", onClick: () => addFrame(tlAt().f) }),
            h("div", { class: "scrub" }, [
              h("div", { class: "row" }, [
                h("span", { style: "font-weight:600" }, `Whole video · ${{ meshes: "meshes", tracks: "tracked people", frames: "frames" }[run.value.timeline_kind]}`),
                h("span", { class: "fn" }, `f${tlAt().f}`), h("span", { class: "muted" }, `/ ${run.value.count - 1}`),
                h("span", { class: "sp" }),
                h("button", { class: "btn", onClick: () => addFrame(tlAt().f), title: "Put this frame in the strip and open it, to pick or fix a person there" }, "＋ open this frame"),
              ]),
              h("div", { class: "track" }, [
                h("div", { class: "bg", style: { background: lostTrack() } }),
                h("input", { type: "range", min: 0, max: timeline.value.length - 1, value: tlPos.value, onInput: e => { tlPos.value = +e.target.value; } }),
              ]),
              run.value.tracked?.length ? h("div", { class: "chips" }, (run.value.lost || []).length
                ? run.value.lost.slice(0, 12).map(r => h("span", { class: "c", title: "Not found here: open the middle frame and pick the person again", onClick: () => addFrame((r.start + r.end) / 2) },
                    [h("i", { style: { background: PEOPLE[r.person - 1][1] } }), `P${r.person} f${r.start}–${r.end}`]))
                : [h("span", { class: "okk" }, "✓ no lost stretches")]) : null,
            ]),
          ]),
        ]) : null,
        h(Pane),
      ]),
    }).mount(root);

    const onConfigure = node.onConfigure;
    node.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      setTimeout(() => { Object.assign(st, parse(widget?.value)); }, 0);
      return r;
    };
    node.size = [Math.max(node.size[0], 800), Math.max(node.size[1], 1200)];
  },
});
