// MFM Face Editor: a 3D editor for the fitted face. The mesh is drawn in the browser (WebGL) over the video, through
// the fit's own camera; orbit (right-drag / Alt+drag) to look at it from any side. Drag a landmark to move it: in the
// camera view it moves on screen (depth free), in an orbited view it moves in 3D. Expression controls on the left,
// the key, head pose and view on the right, the timeline below. Edits are keys in the node's `edits` widget, applied
// on the next run.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createApp, reactive, ref, computed, watch, nextTick, toRefs } from "./vendor/vue.esm-browser.prod.mjs";

const NODE = "MFM_GNMFaceEditor";
const REGION_COLORS = { mouth: "#ff5a7a", jaw: "#ffb04a", tongue: "#ff3df0", brows: "#5ad1ff", eyes: "#7dff8a",
  cheeks: "#c9a7ff", nose: "#ffe95a", gaze: "#f2f2f2", other: "#9aa4b2" };
const RAW_LABELS = { left_eye_region: "Subject's left eye region", right_eye_region: "Subject's right eye region",
  lower_face_region: "Lower face (mouth, jaw, cheeks, nose)", tongue: "Tongue", pupils: "Pupils" };
const NEAR = 0.01, FAR = 50;

function keyWeight(k, t) {
  const f = k.frame, hold = Math.max(0, k.hold ?? 0);
  const ein = Math.max(0, k.ease_in ?? 6), eout = Math.max(0, k.ease_out ?? 6);
  let w = 0;
  if (t >= f && t <= f + hold) w = 1;
  else if (t < f && ein > 0 && t > f - ein) { const x = 1 - (f - t) / ein; w = x * x * (3 - 2 * x); }
  else if (t > f + hold && eout > 0 && t < f + hold + eout) { const x = 1 - (t - f - hold) / eout; w = x * x * (3 - 2 * x); }
  return w * (k.strength ?? 1);
}
const b64 = (s, T) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new T(u.buffer); };
const newKey = t => ({ frame: t, hold: 0, ease_in: 6, ease_out: 6, strength: 1.0, delta: {}, controls: {}, pose: {} });

// ------------------------------------------------------------------------------------------------------------ math
function rotYX(yaw, pitch) {  // 3x3 row-major: yaw about y, then pitch about x (camera space: x right, y down, z ahead)
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy], Rx = [1, 0, 0, 0, cp, -sp, 0, sp, cp];
  const m = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) m[i * 3 + j] = Rx[i * 3] * Ry[j] + Rx[i * 3 + 1] * Ry[3 + j] + Rx[i * 3 + 2] * Ry[6 + j];
  return m;
}
const mul3 = (R, v) => [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
const mulT3 = (R, v) => [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2], R[2] * v[0] + R[5] * v[1] + R[8] * v[2]];

// ------------------------------------------------------------------------------------------------------- renderer
const VS = `#version 300 es
in vec3 p; in vec3 n; in vec3 c; in float part;
uniform mat3 R; uniform vec3 pivot; uniform vec4 intr; uniform vec2 size; uniform vec3 zp; uniform vec2 nf; uniform vec4 co;
out vec3 vn; out vec3 vc; flat out float vp;
void main() {
  vec3 q = R * (p - pivot) + pivot;
  float Z = max(q.z, 1e-3);
  float u = intr.x * q.x / Z + intr.z, v = intr.y * q.y / Z + intr.w;
  u = (u - co.x) * zp.x + co.x + zp.y + co.z;   // zoom about the frame's centre, pan, then where the frame sits
  v = (v - co.y) * zp.x + co.y + zp.z + co.w;
  gl_Position = vec4((u / size.x * 2.0 - 1.0) * Z, (1.0 - v / size.y * 2.0) * Z, ((Z - nf.x) / (nf.y - nf.x) * 2.0 - 1.0) * Z, Z);
  vn = R * n; vc = c; vp = part;
}`;
const FS = `#version 300 es
precision highp float;
in vec3 vn; in vec3 vc; flat in float vp; uniform float alpha; uniform float wire; uniform float only; out vec4 o;
void main() {
  if (only == 1.0 && vp < 0.5) discard;   // x-ray, first pass: eyes, teeth and tongue only
  if (only == 2.0 && vp > 0.5) discard;   // x-ray, second pass: the skin only
  float d = abs(dot(normalize(vn), vec3(0.0, 0.0, -1.0)));
  vec3 col = vc * (0.30 + 0.75 * d) + vec3(0.10) * pow(d, 24.0);
  if (only == 2.0) col = mix(col, vec3(0.75, 0.82, 0.95), 0.35 + 0.4 * (1.0 - d));   // glass: lighter at the rim
  o = vec4(mix(col, vec3(0.9), wire), alpha);
}`;

class Viewport {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: false, antialias: true });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const pr = this.prog = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
    this.loc = Object.fromEntries(["R", "pivot", "intr", "size", "zp", "nf", "alpha", "wire", "only", "co"].map(k => [k, gl.getUniformLocation(pr, k)]));
    this.buf = { p: gl.createBuffer(), n: gl.createBuffer(), c: gl.createBuffer(), i: gl.createBuffer(), e: gl.createBuffer(), part: gl.createBuffer() };
    this.vao = gl.createVertexArray();
  }
  setColors(colors) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.c);
    gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
  }
  setMesh(tri, colors, parts) {
    const gl = this.gl;
    this.tri = tri; this.count = tri.length;
    gl.bindVertexArray(this.vao);
    const attr = (name, buf, size, type, norm) => { const l = gl.getAttribLocation(this.prog, name); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, type, norm, 0, 0); };
    this.setColors(colors);
    attr("c", this.buf.c, 3, gl.UNSIGNED_BYTE, true);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.part); gl.bufferData(gl.ARRAY_BUFFER, parts || new Uint8Array(colors.length / 3), gl.STATIC_DRAW);
    attr("part", this.buf.part, 1, gl.UNSIGNED_BYTE, false);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.p); attr("p", this.buf.p, 3, gl.FLOAT, false);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.n); attr("n", this.buf.n, 3, gl.FLOAT, false);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.i); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, tri, gl.STATIC_DRAW);
    const edges = new Uint32Array(tri.length * 2);   // wireframe: every triangle edge
    for (let f = 0; f < tri.length; f += 3) for (let k = 0; k < 3; k++) { edges[(f + k) * 2] = tri[f + k]; edges[(f + k) * 2 + 1] = tri[f + (k + 1) % 3]; }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.e); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, edges, gl.STATIC_DRAW);
    this.edgeCount = edges.length;
    gl.bindVertexArray(null);
  }
  setVerts(v) {
    const gl = this.gl, tri = this.tri, n = new Float32Array(v.length);
    for (let f = 0; f < tri.length; f += 3) {
      const a = tri[f] * 3, b = tri[f + 1] * 3, c = tri[f + 2] * 3;
      const ux = v[b] - v[a], uy = v[b + 1] - v[a + 1], uz = v[b + 2] - v[a + 2];
      const wx = v[c] - v[a], wy = v[c + 1] - v[a + 1], wz = v[c + 2] - v[a + 2];
      const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
      for (const i of [a, b, c]) { n[i] += nx; n[i + 1] += ny; n[i + 2] += nz; }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.p); gl.bufferData(gl.ARRAY_BUFFER, v, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.n); gl.bufferData(gl.ARRAY_BUFFER, n, gl.DYNAMIC_DRAW);
  }
  draw(cam, opts) {
    const gl = this.gl, cv = gl.canvas;
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.count) return;
    gl.useProgram(this.prog); gl.bindVertexArray(this.vao);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const L = this.loc;
    gl.uniformMatrix3fv(L.R, true, cam.R); gl.uniform3fv(L.pivot, cam.pivot);
    gl.uniform4fv(L.intr, cam.intr); gl.uniform2fv(L.size, cam.size); gl.uniform3fv(L.zp, [cam.zoom, cam.panX, cam.panY]); gl.uniform4fv(L.co, [...cam.ctr, ...cam.off]);
    gl.uniform2fv(L.nf, [NEAR, FAR]);
    gl.uniform1f(L.only, 0);
    if (opts.alpha > 0 && opts.xray) {   // the inside (eyes, teeth, tongue) solid, the skin as a glass over it
      gl.uniform1f(L.wire, 0); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.i);
      gl.uniform1f(L.only, 1); gl.uniform1f(L.alpha, 1); gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
      gl.depthMask(false); gl.uniform1f(L.only, 2); gl.uniform1f(L.alpha, Math.min(opts.alpha, 0.38));
      gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
      gl.depthMask(true); gl.uniform1f(L.only, 0);
    } else if (opts.alpha > 0) {
      gl.uniform1f(L.alpha, opts.alpha); gl.uniform1f(L.wire, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.i); gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
    }
    if (opts.wire) {
      gl.uniform1f(L.alpha, 0.35); gl.uniform1f(L.wire, 1);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.e); gl.drawElements(gl.LINES, this.edgeCount, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
  }
}

// ------------------------------------------------------------------------------------------------------- styles
let styled = false;
function styles() {
  if (styled) return;
  styled = true;
  const css = document.createElement("style");
  css.textContent = `
.mfe{--bg:#111214;--card:#1b1d21;--line:#2e3138;--muted:#8b919c;--text:#e3e6eb;--accent:#3b82f6;position:absolute;inset:0;
  background:var(--bg);color:var(--text);font:12px system-ui,sans-serif;display:grid;grid-template-columns:250px 1fr 250px;grid-template-rows:38px 1fr 90px;gap:5px;padding:5px;box-sizing:border-box;border-radius:8px;overflow:hidden}
.mfe.full{position:fixed;z-index:10000;border-radius:0;grid-template-columns:300px 1fr 300px;grid-template-rows:42px 1fr 96px;gap:6px;padding:6px}
.mfe .top .hl{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.mfe-empty{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;background:#111214;border:1px solid #2e3138;border-radius:8px;color:#8b919c;font:12px system-ui,sans-serif;text-align:center;padding:20px}
.mfe-empty b{color:#e3e6eb;font-size:14px}
.mfe-empty button{background:#3b82f6;border:1px solid #4b8ff7;color:#fff;border-radius:6px;padding:6px 14px;cursor:pointer;font:inherit;font-weight:600}
.mfe-empty .err{color:#f77;max-width:90%;word-break:break-word}
.mfe *{box-sizing:border-box}
.mfe .top{grid-column:1/4;display:flex;align-items:center;gap:8px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:0 10px}
.mfe .side{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.mfe .sec h4{margin:0 0 6px;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600}
.mfe .ctl{display:grid;grid-template-columns:104px 1fr 40px;align-items:center;gap:6px;margin:3px 0}
.mfe .ctl span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mfe .ctl b{font:11px ui-monospace,monospace;text-align:right;font-weight:400}
.mfe .ctl.on span{color:#fff;font-weight:600}
.mfe input[type=range]{width:100%;accent-color:var(--accent)}
.mfe .num{display:grid;grid-template-columns:1fr 70px;align-items:center;gap:6px;margin:3px 0}
.mfe .num input{background:#23262c;border:1px solid var(--line);color:var(--text);border-radius:5px;padding:3px 5px;width:100%}
.mfe select{background:#2a2d34;border:1px solid #3a3e47;color:var(--text);border-radius:6px;padding:3px 6px;font:inherit}
.mfe .btn{background:#2a2d34;border:1px solid #3a3e47;color:var(--text);border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit;white-space:nowrap}
.mfe .btn:hover{background:#343843}.mfe .btn.on{background:var(--accent);border-color:#4b8ff7;color:#fff}
.mfe .btn.red{background:#4a2228;border-color:#6b2a37}
.mfe .row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.mfe .muted{color:var(--muted)}
.mfe .stage{position:relative;background:#000;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.mfe .stage .layer{position:absolute;left:0;top:0;transform-origin:0 0}
.mfe .stage canvas{position:absolute;left:0;top:0}
.mfe .hint{position:absolute;left:8px;bottom:6px;color:#aab;font-size:11px;background:#0009;padding:2px 6px;border-radius:4px;pointer-events:none}
.mfe .tip{position:absolute;pointer-events:none;background:#000c;color:#fff;padding:2px 6px;border-radius:4px;z-index:10002}
.mfe .bottom{grid-column:1/4;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 8px;display:flex;flex-direction:column;gap:6px}
.mfe .bottom canvas{width:100%;height:30px;cursor:pointer;border-radius:4px}
.mfe .chip{display:inline-flex;align-items:center;gap:4px;padding:1px 7px;border-radius:999px;border:1px solid var(--line);cursor:pointer;font-size:11px}
.mfe .chip i{width:8px;height:8px;border-radius:50%;display:block}
.mfe .chip.off{opacity:.35}
.mfe .tabs{display:flex;gap:2px;background:#23262c;border-radius:7px;padding:2px}
.mfe .tabs span{flex:1;text-align:center;padding:4px 0;border-radius:5px;cursor:pointer;color:var(--muted);font-weight:600}
.mfe .tabs span.on{background:var(--accent);color:#fff}
.mfe .search{background:#23262c;border:1px solid var(--line);color:var(--text);border-radius:6px;padding:4px 7px;width:100%;font:inherit}
.mfe details{border:1px solid var(--line);border-radius:6px;padding:3px 6px}
.mfe details summary{cursor:pointer;color:#cfd6e0;font-weight:600;padding:2px 0}
.mfe details summary b{color:var(--accent);font-weight:600;margin-left:4px}
.mfe .ctl.raw{grid-template-columns:46px 1fr 40px}
`;
  document.head.appendChild(css);
}

const TEMPLATE = `
<div class="mfe" :class="{full}" @keydown.stop tabindex="-1" ref="root" @pointerenter="hot = true" @pointerleave="hot = false">
  <div class="top">
    <b style="white-space:nowrap">Face Editor</b>
    <template v-if="info.people > 1">
      <button v-for="n in info.people" :key="n" class="btn" :class="{on: person === n}"
        :aria-pressed="person === n" :title="'Edit person ' + n" style="white-space:nowrap"
        @click="switchPerson(n)">Person {{ n }}</button>
    </template>
    <span class="muted hl">{{ linked ? 'Edits come from a link (agent): disconnect the edits input to keep hand edits.' : 'Drag a point · pupils: gaze (Shift: one eye) · right-drag / Alt+drag: orbit · wheel: zoom · middle-drag: pan · M: mark' }}</span>
    <span style="flex:1"></span>
    <span style="color:#9fd">{{ status }}</span>
    <label v-if="hasAgent" class="row"><input type="checkbox" v-model="follow"> Follow agent</label>
    <button class="btn" @click="undo" title="Ctrl+Z">Undo</button>
    <button class="btn" @click="reload" title="Run only this node again: picks up a new video, fit or options">↻ Reload</button>
    <button class="btn" :class="{on: full}" @click="toggleFull" :title="full ? 'Back into the node (Esc)' : 'Edit full screen'">{{ full ? '⤡ Node' : '⤢ Full' }}</button>
  </div>

  <div class="side">
    <div class="tabs">
      <span :class="{on: tab === 'controls'}" @click="tab = 'controls'" title="Named controls and the landmarks">Controls</span>
      <span :class="{on: tab === 'all'}" @click="tab = 'all'" title="Every expression parameter of GNM, by region">All {{ info.expression_names.length }}</span>
      <span v-if="info.identity_dim" :class="{on: tab === 'shape'}" @click="tab = 'shape'" title="GNM identity: the shape of the head, for the whole clip">Shape</span>
    </div>
    <input class="search" v-model="filter" placeholder="filter…" @keydown.stop>
    <template v-if="tab === 'controls'">
      <div class="sec" v-for="g in exprGroups" :key="g[0]" v-show="shown(g[1]).length">
        <h4>{{ g[0] }}</h4>
        <div v-for="c in shown(g[1])" :key="c.name" class="ctl" :class="{on: val('controls', c.name) !== 0}" :title="c.description + ' (double-click: 0)'">
          <span>{{ c.name }}</span>
          <input type="range" :min="c.min" :max="c.max" :step="(c.max - c.min) / 200" :value="val('controls', c.name)"
                 @pointerdown="pushUndo" @input="setCtl('controls', c.name, +$event.target.value)" @dblclick="setCtl('controls', c.name, 0)">
          <b>{{ val('controls', c.name).toFixed(2) }}</b>
        </div>
      </div>
      <div class="sec">
        <h4>Landmarks</h4>
        <div class="row">
          <span v-for="(col, r) in regionColors" :key="r" class="chip" :class="{off: !regions[r]}" @click="regions[r] = !regions[r]; redraw()"><i :style="{background: col}"></i>{{ r }}</span>
        </div>
        <div class="muted" style="margin-top:6px">Drag a point to move it. Pupils turn the eyes (Shift: one eye). Orbit and drag to move in depth.</div>
        <div v-if="selected >= 0" class="muted" style="margin-top:6px">Selected: <b style="color:#fff">{{ nameOf(selected) }}</b> ({{ regionOf(selected) }})</div>
      </div>
    </template>
    <template v-else-if="tab === 'all'">
      <div class="muted">GNM's own expression parameters of this key (unit variance). Drags and named controls write them too.</div>
      <details v-for="g in rawGroups" :key="g.name" :open="!!filter || g.name === 'tongue' || g.name === 'pupils'">
        <summary>{{ g.label }} · {{ g.items.length }}<b v-if="rawActive(g)">{{ rawActive(g) }} set</b></summary>
        <div v-for="it in rawShown(g)" :key="it.i" class="ctl raw" :class="{on: val('delta', it.key) !== 0}" :title="it.name + ' (double-click: 0)'">
          <span>#{{ it.n }}</span>
          <input type="range" min="-3" max="3" step="0.02" :value="val('delta', it.key)"
                 @pointerdown="pushUndo" @input="setCtl('delta', it.key, +$event.target.value)" @dblclick="setCtl('delta', it.key, 0)">
          <b>{{ val('delta', it.key).toFixed(2) }}</b>
        </div>
      </details>
    </template>
    <template v-else>
      <div class="muted">The shape of the head (GNM identity), for the whole clip, not per key. Applied on top of the identity mode.</div>
      <div class="row"><button class="btn" @click="resetShape">Reset shape</button><span class="muted">{{ Object.keys(identity).length }} set</span></div>
      <div v-for="i in shapeShown" :key="i" class="ctl raw" :class="{on: (identity[i] || 0) !== 0}" title="double-click: 0">
        <span>#{{ i }}</span>
        <input type="range" min="-3" max="3" step="0.02" :value="identity[i] || 0" @input="setShape(i, +$event.target.value)" @dblclick="setShape(i, 0)">
        <b>{{ (identity[i] || 0).toFixed(2) }}</b>
      </div>
    </template>
  </div>

  <div class="stage" ref="stage" @wheel.prevent="onWheel" @contextmenu.prevent>
    <div class="layer" :style="layerStyle"><img v-if="video && view.showVideo && isCameraView" :src="video" :style="{width: info.width + 'px', height: info.height + 'px', display: 'block', opacity: view.videoOpacity}"></div>
    <canvas ref="gl"></canvas>
    <canvas ref="ov" @pointerdown="onDown" @pointermove="onMove" @pointerup="onUp" @pointerleave="tip.show = false"></canvas>
    <div class="hint">{{ isCameraView ? 'camera view' : 'orbit view (F: back to the camera)' }} · zoom {{ view.zoom.toFixed(2) }}</div>
  </div>

  <div class="side">
    <div class="sec">
      <h4>Key · frame {{ t }}</h4>
      <template v-if="key">
        <div class="num" title="Frames to fade the edit in before the key"><span>ease in</span><input type="number" min="0" v-model.number="key.ease_in" @change="changed"></div>
        <div class="num" title="Frames the edit stays at full strength after the key"><span>hold</span><input type="number" min="0" v-model.number="key.hold" @change="changed"></div>
        <div class="num" title="Frames to fade the edit out after the hold"><span>ease out</span><input type="number" min="0" v-model.number="key.ease_out" @change="changed"></div>
        <div class="num" title="Scale of this key's edit"><span>strength</span><input type="number" min="0" max="3" step="0.05" v-model.number="key.strength" @change="changed"></div>
        <div class="row" style="margin-top:6px">
          <button class="btn" @click="pushUndo(); key.delta = {}; changed()" title="Remove this key's drags and All-parameter values, keep the named sliders">Clear drags</button>
          <button class="btn red" @click="deleteKey">Delete key</button>
        </div>
      </template>
      <div v-else class="muted">No key here: drag a landmark or move a slider to add one. <button class="btn" @click="addKey">+ Key</button></div>
      <div class="muted" style="margin-top:6px">{{ keys.length }} key(s) · {{ marks.size }} marked frame(s){{ marks.has(t) ? ' (this one)' : '' }}</div>
    </div>
    <div class="sec" v-for="g in jointGroups" :key="g[0]">
      <h4>{{ g[0] }}</h4>
      <div v-for="c in g[1]" :key="c.name" class="ctl" :class="{on: val('joints', c.name) !== 0}" :title="c.description + ' (double-click: 0)'">
        <span>{{ c.name }}</span>
        <input type="range" :min="c.min" :max="c.max" :step="(c.max - c.min) / 400" :value="val('joints', c.name)"
               @pointerdown="pushUndo" @input="setCtl('joints', c.name, +$event.target.value)" @dblclick="setCtl('joints', c.name, 0)">
        <b>{{ val('joints', c.name).toFixed(1) }}</b>
      </div>
    </div>
    <div class="sec">
      <h4>Camera offset (after GNM)</h4>
      <div v-for="c in poseCtl" :key="c.name" class="ctl" :class="{on: val('pose', c.name) !== 0}" :title="c.description + ' (double-click: 0)'">
        <span>{{ c.name }}</span>
        <input type="range" :min="c.min" :max="c.max" :step="(c.max - c.min) / 200" :value="val('pose', c.name)"
               @pointerdown="pushUndo" @input="setCtl('pose', c.name, +$event.target.value)" @dblclick="setCtl('pose', c.name, 0)">
        <b>{{ val('pose', c.name).toFixed(2) }}</b>
      </div>
    </div>
    <div class="sec">
      <h4>View</h4>
      <div class="row">
        <button class="btn" :class="{on: isCameraView}" @click="resetView">Camera</button>
        <button class="btn" @click="orbitTo(0.6, 0)">Side</button>
        <button class="btn" @click="orbitTo(0, -0.5)">Top</button>
        <button class="btn" @click="orbitTo(-0.6, 0)">Other side</button>
      </div>
      <div class="ctl"><span>mesh</span><input type="range" min="0" max="1" step="0.05" v-model.number="view.meshAlpha" @input="redraw"><b>{{ view.meshAlpha.toFixed(2) }}</b></div>
      <div class="ctl"><span>video</span><input type="range" min="0" max="1" step="0.05" v-model.number="view.videoOpacity"><b>{{ view.videoOpacity.toFixed(2) }}</b></div>
      <div class="row">
        <label class="row"><input type="checkbox" v-model="view.showVideo"> video</label>
        <label class="row"><input type="checkbox" v-model="view.wire" @change="redraw"> wireframe</label>
        <label class="row"><input type="checkbox" v-model="view.showHandles" @change="redraw"> landmarks</label>
        <label class="row" title="All 729 GNM landmarks: every one can be dragged"><input type="checkbox" v-model="view.dense" @change="redraw"> all points</label>
        <label class="row" title="The GNM landmark wireframe"><input type="checkbox" v-model="view.lines" @change="redraw"> lines</label>
        <label class="row" title="See the teeth, the tongue and the eyeballs through the skin"><input type="checkbox" v-model="view.xray" @change="redraw"> x-ray</label>
      </div>
      <div class="row" title="Sliders: a drag moves the named controls (jaw_open, smile, ...), easy to read and to tweak. Free: a drag sets any of GNM's 383 expression values, the most exact.">
        <span class="muted">drag moves</span>
        <select v-model="view.dragMode"><option value="controls">sliders</option><option value="free">free values</option></select>
      </div>
    </div>
  </div>

  <div class="bottom">
    <div class="row">
      <button class="btn" @click="step(-1)">◀</button>
      <button class="btn" @click="togglePlay">{{ playing ? '■ Stop' : '▶ Play' }}</button>
      <button class="btn" @click="step(1)">▶</button>
      <button class="btn" @click="jumpKey(-1)">◆ prev key</button>
      <button class="btn" @click="jumpKey(1)">next key ◆</button>
      <button class="btn" :class="{on: marks.has(t)}" @click="toggleMark" title="Mark this frame as wrong (for the agent's marked mode)">M mark</button>
      <input type="range" min="0" :max="info.frames - 1" :value="t" @input="go(+$event.target.value)" style="flex:1">
      <span style="font:12px ui-monospace,monospace;min-width:120px">frame {{ t }} / {{ info.frames - 1 }}</span>
    </div>
    <canvas ref="track" width="1600" height="30" @click="onTrack"></canvas>
  </div>
  <div class="tip" v-show="tip.show" :style="{left: tip.x + 'px', top: tip.y + 'px'}">{{ tip.text }}</div>
</div>`;

const OPEN = new Set();  // open editors (follow the agent live)

api.addEventListener("mfm.agent", ({ detail }) => {
  for (const ed of OPEN) {
    if (!ed.follow || ed.agentId() !== String(detail.node)) continue;
    if (detail.edits) { try { const d = JSON.parse(detail.edits); ed.setEdits(d.keys || [], d.marks || []); } catch { /* ignore */ } }
    if (detail.frame !== undefined) ed.go(detail.frame);
    else if (detail.edits) ed.refresh();
    ed.setStatus(`agent: ${detail.phase || "working"}${detail.frame !== undefined ? ` · frame ${detail.frame}` : ""}`);
  }
});

// the editor lives in the node; `container` is the node's panel, `ctx` = { reload, restore: {t, view} }
async function openEditor(node, container, ctx) {
  let person = 1;
  const url = p => `/mfm/editor/${encodeURIComponent(node.id)}/${p}?person=${person}`;
  const r = await api.fetchApi(url("info"));
  if (!r.ok) throw new Error((await r.text()) || "run the node once");
  const info = await r.json();
  const m = await (await api.fetchApi(url("mesh"))).json();
  styles();
  const widget = node.widgets.find(w => w.name === "edits");
  let data = {};
  try { data = JSON.parse(widget?.value || "{}"); } catch { data = {}; }
  const inp = node.inputs?.find(i => i.name === "edits");
  const linked = inp?.link != null;
  if (linked && info.edits) { try { data = JSON.parse(info.edits); } catch { /* keep */ } }
  // v1 workflows contain one track at the root. Keep it as person 1 when a Picker is connected.
  const colors = [m.colors, ...(m.other_colors || [])];
  const tracks = data.tracks || { 1: data };
  person = Math.max(1, Math.min(info.people || 1, Number(data.person) || 1));
  data = tracks[person] || {};
  const history = new Map();
  const agentId = () => {
    const i = node.inputs?.find(x => x.name === "edits");
    if (i?.link == null) return null;
    const links = app.graph.links, l = links?.get ? links.get(i.link) : links?.[i.link];
    return l ? String(l.origin_id) : null;
  };

  const host = document.createElement("div");
  host.style.cssText = "position:absolute;inset:0";
  container.append(host);
  const post = async (path, body) => {
    const res = await api.fetchApi(url(path), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  };

  let handle = null;
  const vm = createApp({
    template: TEMPLATE,
    setup() {
      const st = reactive({
        info, person, t: 0, keys: Array.isArray(data.keys) ? data.keys : [], marks: new Set(Array.isArray(data.marks) ? data.marks : []),
        status: "", playing: false, follow: true, linked, selected: -1, video: "", full: false, hot: false,
        view: { yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0, meshAlpha: 0.85, videoOpacity: 1, showVideo: true, wire: false, showHandles: true, xray: false, dense: false, lines: false, dragMode: "controls" },
        tab: "controls", filter: "", identity: (data.identity && typeof data.identity === "object") ? data.identity : {},
        regions: Object.fromEntries(Object.keys(REGION_COLORS).map(k => [k, true])),
        tip: { show: false, x: 0, y: 0, text: "" },
      });
      const root = ref(), stage = ref(), gl = ref(), ov = ref(), track = ref();
      if (ctx.restore) { st.t = Math.min(ctx.restore.t || 0, info.frames - 1); Object.assign(st.view, ctx.restore.view || {}); }
      const handles = info.handles, hv = m.handle_vertices, K = m.K, size = m.size;
      const s = info.width / size[0];  // preview px per fit px
      const specs = info.controls || [];
      const byName = Object.fromEntries(specs.map(c => [c.name, c]));
      const groupsOf = kind => {
        const out = [];
        for (const c of specs.filter(x => x.kind === kind)) {
          let g = out.find(x => x[0] === (c.group || "Other"));
          if (!g) out.push(g = [c.group || "Other", []]);
          g[1].push(c);
        }
        return out;
      };
      const exprGroups = groupsOf("expression"), jointGroups = groupsOf("joint");
      const rawGroups = [];
      (info.expression_names || []).forEach((name, i) => {
        const m = name.match(/^(.*)_(\d+|mean)$/), g = m ? m[1] : "other";
        let grp = rawGroups.find(x => x.name === g);
        if (!grp) rawGroups.push(grp = { name: g, label: RAW_LABELS[g] || g, items: [] });
        grp.items.push({ i, key: String(i), n: m ? m[2] : String(i), name });
      });
      const shown = list => { const f = st.filter.trim().toLowerCase(); return f ? list.filter(c => c.name.toLowerCase().includes(f)) : list; };
      const rawShown = g => { const f = st.filter.trim().toLowerCase(); return f ? g.items.filter(it => it.name.toLowerCase().includes(f) || it.n.includes(f)) : g.items; };
      const rawActive = g => { const k = key.value; return k?.delta ? g.items.filter(it => k.delta[it.key]).length : 0; };
      const shapeShown = computed(() => { const f = st.filter.trim(); const all = Array.from({ length: info.identity_dim || 0 }, (_, i) => i); return f ? all.filter(i => String(i).includes(f)) : all; });
      const poseCtl = specs.filter(c => c.kind === "pose");
      let vp = null, verts = null, pivot = [0, 0, 1], undoStack = [], busy = false, pending = null, drag = null, orbit = null;
      let dispScale = 1;
      const disp = reactive({ s: 1, ox: 0, oy: 0, w: 1, h: 1 });   // display scale and the offset that centres the frame

      const keyIndex = () => st.keys.findIndex(k => k.frame === st.t);
      const key = computed(() => { const i = keyIndex(); return i >= 0 ? st.keys[i] : null; });
      const isCameraView = computed(() => Math.abs(st.view.yaw) < 1e-6 && Math.abs(st.view.pitch) < 1e-6);
      const layerStyle = computed(() => ({ transform: `translate(${disp.ox}px, ${disp.oy}px) scale(${disp.s}) translate(${st.view.panX}px, ${st.view.panY}px) translate(${info.width / 2}px, ${info.height / 2}px) scale(${st.view.zoom}) translate(${-info.width / 2}px, ${-info.height / 2}px)` }));

      let closed = false;
      const save = () => {
        if (closed) return;
        const out = { version: 1, keys: st.keys, marks: [...st.marks].sort((a, b) => a - b) };
        if (Object.keys(st.identity).length) out.identity = st.identity;
        tracks[person] = out;
        if (!widget || linked) return;
        widget.value = JSON.stringify(info.people > 1 || Object.keys(tracks).length > 1
          ? { version: 2, person, tracks } : out);
        widget.callback?.(widget.value); node.setDirtyCanvas?.(true, true);
      };
      let saveT = null;
      const saveSoon = () => { clearTimeout(saveT); saveT = setTimeout(save, 300); };
      const pushUndo = () => { undoStack.push(JSON.stringify(st.keys)); if (undoStack.length > 100) undoStack.shift(); };
      const undo = () => { const u = undoStack.pop(); if (u === undefined) return; st.keys = JSON.parse(u); save(); refresh(); };

      // camera of the view, in preview px (the fit's K scaled to the preview)
      // the canvases cover the whole stage; the frame sits at disp.ox / disp.oy in it (preview px = canvas px / disp.s)
      const cam = () => ({ R: rotYX(st.view.yaw, st.view.pitch), pivot,
        intr: [K[0][0] * s, K[1][1] * s, K[0][2] * s, K[1][2] * s], size: [disp.w / disp.s, disp.h / disp.s],
        ctr: [info.width / 2, info.height / 2], off: [disp.ox / disp.s, disp.oy / disp.s],
        zoom: st.view.zoom, panX: st.view.panX, panY: st.view.panY });
      const project = (c, X) => {  // camera-space point -> preview px on the stage (before CSS display scale)
        const q = mul3(c.R, [X[0] - pivot[0], X[1] - pivot[1], X[2] - pivot[2]]).map((x, i) => x + pivot[i]);
        const Z = Math.max(q[2], 1e-3);
        let u = c.intr[0] * q[0] / Z + c.intr[2], v = c.intr[1] * q[1] / Z + c.intr[3];
        u = (u - c.ctr[0]) * c.zoom + c.ctr[0] + c.panX + c.off[0]; v = (v - c.ctr[1]) * c.zoom + c.ctr[1] + c.panY + c.off[1];
        return [u, v, q];
      };
      const lms = m.landmarks || [], lmEdges = m.landmark_edges || [], DENSE = m.dense || 10000;
      const vertexOf = i => (i >= DENSE ? lms[i - DENSE].vertex : hv[i]);
      const regionOf = i => (i >= DENSE ? lms[i - DENSE].region : handles[i].region);
      const nameOf = i => (i >= DENSE ? `point ${i - DENSE}` : handles[i].name);
      const handlePos = i => { const k = vertexOf(i) * 3; return [verts[k], verts[k + 1], verts[k + 2]]; };

      function layout() {
        const el = stage.value; if (!el) return;
        const W = el.clientWidth, H = el.clientHeight;
        dispScale = Math.min(W / info.width, H / info.height);
        disp.s = dispScale; disp.ox = Math.round((W - info.width * dispScale) / 2); disp.oy = Math.round((H - info.height * dispScale) / 2);
        disp.w = W; disp.h = H;
        const dpr = window.devicePixelRatio || 1;
        for (const c of [gl.value, ov.value]) {
          c.style.left = "0px"; c.style.top = "0px"; c.style.width = `${W}px`; c.style.height = `${H}px`;
          c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
        }
        redraw();
      }
      let raf = 0;
      function redraw() { if (!raf) raf = requestAnimationFrame(() => { raf = 0; drawAll(); }); }
      function drawAll() {
        if (!vp || !verts) return;
        vp.draw(cam(), { alpha: st.view.meshAlpha, wire: st.view.wire, xray: st.view.xray });
        const c = ov.value, g = c.getContext("2d"), k = c.width / (disp.w / disp.s);
        g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height);
        if (st.view.lines || st.view.dense) {   // GNM's 729 landmarks and their wireframe
          const cm = cam(), P = lms.map(p => project(cm, [verts[p.vertex * 3], verts[p.vertex * 3 + 1], verts[p.vertex * 3 + 2]]));
          if (st.view.lines) {
            g.lineWidth = 1; g.strokeStyle = "#ffffff99"; g.beginPath();
            for (const [a, b] of lmEdges) { if (!P[a] || !P[b]) continue; g.moveTo(P[a][0] * k, P[a][1] * k); g.lineTo(P[b][0] * k, P[b][1] * k); }
            g.stroke();
          }
          if (st.view.dense) {
            P.forEach(([u, v], j) => {
              const r = lms[j].region; if (r !== "other" && st.regions[r] === false) return;
              const sel = st.selected === DENSE + j;
              g.beginPath(); g.arc(u * k, v * k, sel ? 4.5 : 2.2, 0, Math.PI * 2);
              g.fillStyle = REGION_COLORS[r] || "#fff"; g.fill();
              if (sel) { g.strokeStyle = "#fff"; g.lineWidth = 2; g.stroke(); }
            });
          }
        }
        if (st.view.showHandles || st.view.dense) {
          const cm = cam();
          if (st.view.showHandles) handles.forEach((h, i) => {
            if (!st.regions[h.region]) return;
            const [u, v] = project(cm, handlePos(i));
            g.beginPath(); g.arc(u * k, v * k, (i === st.selected ? 7 : 5) * (k > 1 ? 1 : 1), 0, Math.PI * 2);
            g.fillStyle = REGION_COLORS[h.region] || "#fff"; g.lineWidth = i === st.selected ? 2.5 : 1.5;
            g.strokeStyle = i === st.selected ? "#fff" : "#000"; g.fill(); g.stroke();
          });
          if (drag && drag.screen) {
            const [u, v] = project(cm, handlePos(drag.i));
            g.strokeStyle = "#fff"; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(u * k, v * k); g.lineTo(drag.screen[0] * k, drag.screen[1] * k); g.stroke(); g.setLineDash([]);
          }
        }
        drawTrack();
      }
      function drawTrack() {
        const cv = track.value; if (!cv) return;
        const g = cv.getContext("2d"), T = info.frames, X = f => (f / Math.max(1, T - 1)) * (cv.width - 10) + 5;
        g.clearRect(0, 0, cv.width, cv.height); g.fillStyle = "#23262c"; g.fillRect(0, 0, cv.width, cv.height);
        g.fillStyle = "#3b82f655";
        for (let f = 0; f < T; f++) { let w = 0; for (const kk of st.keys) w = Math.max(w, keyWeight(kk, f)); if (w > 0) { const hh = Math.min(1, w) * (cv.height - 6); g.fillRect(X(f) - 2, cv.height - 3 - hh, 4, hh); } }
        for (const kk of st.keys) { const x = X(kk.frame); g.fillStyle = kk.frame === st.t ? "#fff" : "#3b82f6"; g.beginPath(); g.moveTo(x, 4); g.lineTo(x + 6, 15); g.lineTo(x, 26); g.lineTo(x - 6, 15); g.fill(); }
        g.fillStyle = "#ff4040"; for (const f of st.marks) g.fillRect(X(f) - 1.5, 0, 3, 6);
        g.fillStyle = "#f5b041"; g.fillRect(X(st.t) - 1, 0, 2, cv.height);
      }

      function setVerts(b64v) {
        verts = b64(b64v, Float32Array);
        if (isCameraView.value) {  // orbit around the head's centre of this frame
          let sx = 0, sy = 0, sz = 0; const n = verts.length / 3;
          for (let i = 0; i < verts.length; i += 3) { sx += verts[i]; sy += verts[i + 1]; sz += verts[i + 2]; }
          pivot = [sx / n, sy / n, sz / n];
        }
        vp.setVerts(verts); redraw();
      }
      // latest-only requests
      function request(kind, body) { pending = { kind, body }; if (!busy) flush(); }
      async function flush() {
        while (pending) {
          const { kind, body } = pending; pending = null; busy = true;
          try {
            if (kind === "solve") {
              const out = await post("solve", { ...body, keys: st.keys, identity: st.identity, mesh_view: false });
              const kk = st.keys[body.key_index];
              if (kk) { kk.delta = out.delta || {}; kk.controls = out.controls || {}; if (out.joints && Object.keys(out.joints).length) kk.joints = out.joints; else delete kk.joints; }
              setVerts(out.verts);
            } else {
              const out = await post("verts", { t: st.t, keys: st.keys, identity: st.identity, video: info.has_video });
              if (out.video) st.video = out.video;
              setVerts(out.verts);
            }
          } catch (e) { st.status = String(e.message || e).slice(0, 120); }
          busy = false;
        }
      }
      const refresh = () => request("frame");
      async function switchPerson(n) {
        if (n === person || drag || closed) return;
        st.playing = false;
        while (busy || pending) {
          await new Promise(resolve => setTimeout(resolve, 25));
          if (closed) return;
        }
        clearTimeout(saveT);
        save();
        history.set(person, undoStack);
        person = st.person = n;
        vp?.setColors(b64(colors[n-1] || m.colors, Uint8Array));
        undoStack = history.get(n) || [];
        const trackData = tracks[n] || {};
        st.keys = trackData.keys || [];
        st.identity = trackData.identity || {};
        st.marks = new Set(trackData.marks || []);
        st.selected = -1;
        st.tip.show = false;
        verts = null;
        save();
        drawTrack();
        refresh();
      }
      const go = f => { st.t = Math.max(0, Math.min(info.frames - 1, f)); refresh(); };
      const step = d => go(st.t + d);
      const jumpKey = d => { const fs = st.keys.map(k => k.frame).sort((a, b) => a - b); const f = d > 0 ? fs.find(x => x > st.t) : fs.reverse().find(x => x < st.t); if (f !== undefined) go(f); };
      async function togglePlay() {
        st.playing = !st.playing; const dt = 1000 / (info.fps || 24);
        while (st.playing) { const t0 = performance.now(); st.t = (st.t + 1) % info.frames; refresh(); await new Promise(r => setTimeout(r, Math.max(0, dt - (performance.now() - t0)))); }
      }
      const ensureKey = () => { let i = keyIndex(); if (i < 0) { st.keys.push(newKey(st.t)); i = st.keys.length - 1; } return i; };
      const addKey = () => { pushUndo(); ensureKey(); save(); drawTrack(); };
      const deleteKey = () => { const i = keyIndex(); if (i < 0) return; pushUndo(); st.keys.splice(i, 1); save(); refresh(); };
      const changed = () => { save(); refresh(); };
      const val = (field, name) => { const k = key.value; return (k && k[field] && k[field][name]) || 0; };
      const setCtl = (field, name, v) => {
        const k = st.keys[ensureKey()]; k[field] = k[field] || {};
        const spec = byName[name], stp = spec ? (spec.max - spec.min) / 200 : 0.01;
        if (Math.abs(v) < stp / 2) delete k[field][name]; else k[field][name] = v;
        refresh(); saveSoon();
      };
      const setShape = (i, v) => {
        if (Math.abs(v) < 0.01) delete st.identity[i]; else st.identity[i] = v;
        refresh(); saveSoon();
      };
      const resetShape = () => { st.identity = {}; refresh(); save(); };
      const toggleMark = () => { if (st.marks.has(st.t)) st.marks.delete(st.t); else st.marks.add(st.t); save(); drawTrack(); };

      // ---- view navigation
      const resetView = () => { Object.assign(st.view, { yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0 }); redraw(); };
      const orbitTo = (yaw, pitch) => { Object.assign(st.view, { yaw, pitch }); redraw(); };
      function onWheel(e) {
        const c = ov.value.getBoundingClientRect(), k = vscale();
        const px = ((e.clientX - c.left) / k - disp.ox) / dispScale, py = ((e.clientY - c.top) / k - disp.oy) / dispScale;
        const z0 = st.view.zoom, z1 = Math.max(0.3, Math.min(12, z0 * Math.exp(-e.deltaY * 0.0015)));
        // keep the point under the cursor fixed
        const cx = info.width / 2, cy = info.height / 2;
        const ix = (px - st.view.panX - cx) / z0 + cx, iy = (py - st.view.panY - cy) / z0 + cy;
        st.view.zoom = z1; st.view.panX = px - ((ix - cx) * z1 + cx); st.view.panY = py - ((iy - cy) * z1 + cy);
        redraw();
      }
      const vscale = () => { const el = stage.value; return el && el.offsetWidth ? el.getBoundingClientRect().width / el.offsetWidth : 1; };
      const stagePx = e => { const c = ov.value.getBoundingClientRect(), k = vscale(); return [(e.clientX - c.left) / k / dispScale, (e.clientY - c.top) / k / dispScale]; };
      function nearest(px, py) {
        if (!verts || !(st.view.showHandles || st.view.dense)) return -1;
        const cm = cam(); let best = -1, bd = (12 / dispScale) ** 2;
        if (st.view.showHandles) handles.forEach((h, i) => { if (!st.regions[h.region]) return; const [u, v] = project(cm, handlePos(i)); const d = (u - px) ** 2 + (v - py) ** 2; if (d < bd) { bd = d; best = i; } });
        if (best >= 0 || !st.view.dense) return best;   // the named handles win; then the nearest of the 729 points
        bd = (7 / dispScale) ** 2;
        lms.forEach((p, j) => { if (p.region !== "other" && st.regions[p.region] === false) return; const [u, v] = project(cm, handlePos(DENSE + j)); const d = (u - px) ** 2 + (v - py) ** 2; if (d < bd) { bd = d; best = DENSE + j; } });
        return best;
      }
      function onDown(e) {
        const [px, py] = stagePx(e);
        if (e.button === 2 || e.altKey || e.button === 1) {  // orbit / pan
          ov.value.setPointerCapture(e.pointerId);
          orbit = { pan: e.button === 1, x: e.clientX, y: e.clientY, yaw: st.view.yaw, pitch: st.view.pitch, panX: st.view.panX, panY: st.view.panY };
          return;
        }
        const i = nearest(px, py);
        st.selected = i;
        if (i < 0) { redraw(); return; }
        if (linked) { st.status = "edits come from a link: disconnect it to edit by hand"; return; }
        ov.value.setPointerCapture(e.pointerId);
        pushUndo();
        drag = { i, ki: ensureKey(), screen: [px, py], oneEye: e.shiftKey };
        redraw();
      }
      function dragTarget(px, py) {
        const cm = cam();
        if (isCameraView.value) {  // a screen drag at the fit's camera: depth stays free
          const u = (px - disp.ox / disp.s - st.view.panX - info.width / 2) / st.view.zoom + info.width / 2;
          const v = (py - disp.oy / disp.s - st.view.panY - info.height / 2) / st.view.zoom + info.height / 2;
          return [u, v];  // preview px = what the solver takes for 2D drags
        }
        // orbited: move on the plane facing the view through the landmark, then back to camera space
        const [, , q] = project(cm, handlePos(drag.i));
        const u = (px - disp.ox / disp.s - st.view.panX - info.width / 2) / st.view.zoom + info.width / 2;
        const v = (py - disp.oy / disp.s - st.view.panY - info.height / 2) / st.view.zoom + info.height / 2;
        const qn = [(u - cm.intr[2]) * q[2] / cm.intr[0], (v - cm.intr[3]) * q[2] / cm.intr[1], q[2]];
        const back = mulT3(cm.R, [qn[0] - pivot[0], qn[1] - pivot[1], qn[2] - pivot[2]]);
        return back.map((x, j) => x + pivot[j]);
      }
      function onMove(e) {
        const [px, py] = stagePx(e);
        if (orbit) {
          const dx = e.clientX - orbit.x, dy = e.clientY - orbit.y;
          if (orbit.pan) { const k = vscale(); st.view.panX = orbit.panX + dx / k / dispScale; st.view.panY = orbit.panY + dy / k / dispScale; }
          else { st.view.yaw = orbit.yaw + dx * 0.008; st.view.pitch = Math.max(-1.4, Math.min(1.4, orbit.pitch - dy * 0.008)); }
          redraw(); return;
        }
        if (!drag) {
          const i = nearest(px, py);
          if (i >= 0) {
            const rr = root.value.getBoundingClientRect(), k = vscale();
            Object.assign(st.tip, { show: true, x: (e.clientX - rr.left) / k + 12, y: (e.clientY - rr.top) / k + 12, text: `${nameOf(i)} (${regionOf(i)})` });
          } else st.tip.show = false;
          return;
        }
        drag.screen = [px, py];
        request("solve", { t: st.t, key_index: drag.ki, one_eye: drag.oneEye, mode: st.view.dragMode, drags: { [drag.i]: dragTarget(px, py) } });
        redraw();
      }
      function onUp(e) {
        if (orbit) { orbit = null; return; }
        if (!drag) return;
        const d = drag; drag = null;
        request("solve", { t: st.t, key_index: d.ki, one_eye: d.oneEye, mode: st.view.dragMode, drags: { [d.i]: dragTarget(...stagePx(e)) } });
        const wait = () => (busy || pending ? setTimeout(wait, 50) : save()); wait();
      }
      function onTrack(e) { const r = track.value.getBoundingClientRect(); go(Math.round(((e.clientX - r.left) / r.width) * (info.frames - 1))); }
      function onKey(e) {
        if (!st.full && !st.hot) return;   // in the node: only while the pointer is over the panel
        if (e.target?.tagName === "INPUT" && (e.target.type === "number" || e.target.type === "text")) return;
        if (e.target?.tagName === "TEXTAREA") return;
        if (e.key === "Escape") { if (st.full) toggleFull(); else return; }
        else if ((e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); undo(); }
        else if (e.key === "m" || e.key === "M") toggleMark();
        else if (e.key === "f" || e.key === "F") resetView();
        else if (e.key === "ArrowLeft") step(-1);
        else if (e.key === "ArrowRight") step(1);
        else if (e.key === " ") { e.preventDefault(); togglePlay(); }
        else return;
        e.stopPropagation();
      }
      const ro = new ResizeObserver(layout);
      function close() {   // unmount (the node is removed or the panel reloads)
        st.playing = false; window.removeEventListener("keydown", onKey, true); ro.disconnect(); OPEN.delete(api_); clearTimeout(saveT); save(); closed = true;
        vm.unmount(); host.remove();
      }
      function toggleFull() {   // full screen = the same panel moved onto the page
        st.full = !st.full;
        if (st.full) document.body.append(host); else container.append(host);
        nextTick(layout);
      }
      const reload = () => ctx.reload();
      const api_ = { follow: true, agentId, go, refresh, close, state: () => ({ t: st.t, view: { ...st.view } }),
        setEdits: (keys, marks) => { st.keys = keys; st.marks = new Set(marks); drawTrack(); },
        setStatus: x => { st.status = x; } };
      handle = api_;
      watch(() => st.follow, v => { api_.follow = v; });

      nextTick(() => {
        try { vp = new Viewport(gl.value); } catch (e) { st.status = String(e.message || e); return; }
        vp.setMesh(b64(m.triangles, Uint32Array), b64(colors[person-1] || m.colors, Uint8Array), m.parts ? b64(m.parts, Uint8Array) : null);
        ro.observe(stage.value); layout();
        window.addEventListener("keydown", onKey, true);
        OPEN.add(api_);
        refresh();
      });
      watch(() => [st.view.zoom, st.view.panX, st.view.panY], redraw);
      return { ...toRefs(st), root, stage, gl, ov, track, handles, nameOf, regionOf, exprGroups, jointGroups, rawGroups, shown, rawShown, rawActive,
        shapeShown, setShape, resetShape, poseCtl, key, isCameraView, layerStyle,
        regionColors: REGION_COLORS, hasAgent: !!agentId(), info,
        switchPerson, pushUndo, undo, val, setCtl, addKey, deleteKey, changed, toggleMark, go, step, jumpKey, togglePlay, resetView, orbitTo,
        onWheel, onDown, onMove, onUp, onTrack, redraw, close, toggleFull, reload };
    },
  });
  vm.mount(host);
  return handle;
}

// a Load from the panel runs only this node and only prepares the editor (no render): the prompt's copy of edits says so
const loadOnly = new Set();
let wrapped = false;
function wrapQueue() {
  if (wrapped) return;
  wrapped = true;
  const orig = api.queuePrompt.bind(api);
  api.queuePrompt = async function (number, p, opts) {
    for (const id of opts?.partialExecutionTargets || []) {
      const out = p?.output?.[String(id)];
      if (out?.class_type !== NODE || !loadOnly.has(String(id)) || typeof out.inputs.edits !== "string") continue;
      try { const d = JSON.parse(out.inputs.edits || "{}"); d.run = "load"; out.inputs.edits = JSON.stringify(d); } catch { /* leave it */ }
    }
    return orig(number, p, opts);
  };
}

app.registerExtension({
  name: "MFM.FaceEditor",
  async nodeCreated(node) {
    if (node.comfyClass !== NODE) return;
    styles(); wrapQueue();
    const widget = node.widgets?.find(w => w.name === "edits");
    if (widget) {   // the JSON stays a widget (saved with the workflow) but the panel edits it
      widget.type = "hidden"; widget.hidden = true; widget.computeSize = () => [0, -4];
      widget.options = { ...(widget.options || {}), hidden: true, serialize: true };
      widget.serializeValue = () => widget.value;
    }
    const root = document.createElement("div");
    root.style.cssText = "position:relative;width:100%;height:100%;min-width:640px;min-height:520px";
    node.addDOMWidget("mfm_face_editor", "div", root, { serialize: false, hideOnZoom: false, hideInPanel: true });

    let ed = null, sid = null, opening = false, waiting = false;
    const empty = document.createElement("div");
    empty.className = "mfe-empty";
    const showEmpty = (msg, err = "") => {
      empty.innerHTML = "";
      const t = document.createElement("b"); t.textContent = "MFM Face Editor";
      const p = document.createElement("div"); p.textContent = msg;
      const b = document.createElement("button"); b.textContent = waiting ? "loading…" : "▶ Load"; b.disabled = waiting;
      b.title = "Runs only this node (and what feeds it): fits the clip if needed and opens the editor here";
      b.onclick = load;
      empty.append(t, p, b);
      if (err) { const e = document.createElement("div"); e.className = "err"; e.textContent = err; empty.append(e); }
      if (!empty.isConnected) root.append(empty);
    };
    async function load() {
      waiting = true; showEmpty("Fitting the clip and preparing the editor…");
      loadOnly.add(String(node.id));
      try { const p = await app.graphToPrompt(); await api.queuePrompt(0, p, { partialExecutionTargets: [String(node.id)] }); }
      catch (e) { waiting = false; showEmpty("Connect people from Mesh Picker or mfm_params from Extract. Images are optional.", String(e.message || e)); }
      finally { loadOnly.delete(String(node.id)); }
    }
    async function open(newSid) {
      if (opening) return;
      opening = true;
      const restore = ed?.state?.();
      try {
        const next = await openEditor(node, root, { reload: load, restore });
        if (ed) ed.close();
        ed = next; sid = newSid; empty.remove();
      } catch (e) {
        if (!ed) showEmpty("Load the clip to edit its face: drag points on the mesh, sliders for every GNM parameter, keys on a timeline.");
      } finally { opening = false; waiting = false; }
    }
    const onExecuted = e => {
      const d = e.detail;
      if (String(d?.node) !== String(node.id) && String(d?.display_node) !== String(node.id)) return;
      const out = d?.output?.mfm_face_editor?.[0];
      if (!out) return;
      if (ed && out.sid === sid) { waiting = false; ed.refresh(); } else open(out.sid);
    };
    const onError = e => {
      if (String(e.detail?.node_id) !== String(node.id) && !waiting) return;
      waiting = false;
      if (!ed) showEmpty("The run failed.", String(e.detail?.exception_message || "see the console").slice(0, 300));
    };
    api.addEventListener("executed", onExecuted);
    api.addEventListener("execution_error", onError);
    const onRemoved = node.onRemoved;
    node.onRemoved = function () {
      api.removeEventListener("executed", onExecuted); api.removeEventListener("execution_error", onError);
      ed?.close(); ed = null;
      return onRemoved?.apply(this, arguments);
    };
    showEmpty("Load the clip to edit its face: drag points on the mesh, sliders for every GNM parameter, keys on a timeline.");
    // a session from an earlier run on this server opens straight away
    setTimeout(() => open(null), 300);
    node.size = [Math.max(node.size[0], 1100), Math.max(node.size[1], 860)];
    // workflows saved before the 3D editor keep a tiny node: grow it when they load
    const onConfigureSize = node.onConfigure;
    node.onConfigure = function () {
      const r = onConfigureSize?.apply(this, arguments);
      if (this.size[0] < 900 || this.size[1] < 700) this.setSize([Math.max(this.size[0], 1100), Math.max(this.size[1], 860)]);
      return r;
    };
  },
});
