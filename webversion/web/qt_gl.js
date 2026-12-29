// The 3D view: triangles with a colour per corner and lines, the camera as in the desktop program (left: turn, middle: move,
// wheel: zoom). Moving the camera needs nothing from the worker.
"use strict";
const VS = `#version 300 es
in vec3 p; in vec4 c; uniform mat4 m; out vec4 f; void main() { f = c; gl_Position = m * vec4(p, 1.); }`, FS = `#version 300 es
precision mediump float; in vec4 f; out vec4 o; void main() { o = f; }`;
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; };
class GlView {
  constructor(w) {
    this.w = w; this.items = new Map(); this.cv = $("canvas", "", w.el); this.cam = [0, 0, 0, 10, 60, 30, 45];
    const g = this.g = this.cv.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!g) { const n = $("div", "", w.el); n.style.cssText = "position:absolute;inset:0;display:grid;place-items:center"; n.textContent = "The 3D view needs WebGL 2, which this browser does not offer."; return; }
    const pr = this.pr = g.createProgram(); for (const [t, s] of [[g.VERTEX_SHADER, VS], [g.FRAGMENT_SHADER, FS]]) { const h = g.createShader(t); g.shaderSource(h, s); g.compileShader(h); g.attachShader(pr, h); }
    g.bindAttribLocation(pr, 0, "p"); g.bindAttribLocation(pr, 1, "c"); g.linkProgram(pr); this.um = g.getUniformLocation(pr, "m");
    const e = w.el; let at = null;
    e.addEventListener("pointerdown", (v) => { at = [v.clientX, v.clientY]; try { e.setPointerCapture(v.pointerId); } catch { /* gone */ } v.preventDefault(); e.tabIndex = 0; e.focus({ preventScroll: true }); });
    e.addEventListener("pointermove", (v) => {
      if (!at) return; const dx = v.clientX - at[0], dy = v.clientY - at[1]; at = [v.clientX, v.clientY];
      if (v.buttons === 1 && !v.ctrlKey) { this.cam[6] -= dx; this.cam[5] = Math.max(-90, Math.min(90, this.cam[5] + dy)); } else if (v.buttons === 1 || v.buttons === 4) this.pan(dx, dy, v.buttons === 1 ? "view" : v.ctrlKey ? "z" : "xy"); else return; this.moved();
    });
    const up = () => { at = null; }; e.addEventListener("pointerup", up); e.addEventListener("pointercancel", up);
    e.addEventListener("wheel", (v) => { v.preventDefault(); const d = -(v.deltaY || v.deltaX) * (v.deltaMode ? 40 : 1.2); this.cam[v.ctrlKey ? 4 : 3] *= 0.999 ** d; this.moved(); }, { passive: false });
    e.addEventListener("keydown", (v) => { const k = { ArrowRight: [-1, 0], ArrowLeft: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[v.key]; if (k) { this.cam[6] += 3 * k[0]; this.cam[5] = Math.max(-90, Math.min(90, this.cam[5] + 3 * k[1])); this.moved(); v.preventDefault(); } });
    this.cv.addEventListener("webglcontextlost", (v) => v.preventDefault());
  }
  moved() { mine(this.w, "cam", emit(this.w.id, "cam", [...this.cam])); this.soon(); }
  eye() { const [x, y, z, d, , e, a] = this.cam, r = Math.PI / 180; return [x + d * Math.cos(e * r) * Math.cos(a * r), y + d * Math.cos(e * r) * Math.sin(a * r), z + d * Math.sin(e * r)]; }
  pan(dx, dy, how) {
    const c = this.cam, r = Math.PI / 180, k = c[3] * 2 * Math.tan(c[4] * r / 2) / this.w.w, sa = Math.sin(c[6] * r), ca = Math.cos(c[6] * r), se = Math.sin(c[5] * r), ce = Math.cos(c[5] * r);
    if (how === "view") { c[0] += k * (sa * dx - se * ca * dy); c[1] -= k * (ca * dx + se * sa * dy); c[2] += k * ce * dy; }
    else { c[0] += k * (sa * dx - (how === "xy" ? ca * dy : 0)); c[1] += k * (-ca * dx - (how === "xy" ? sa * dy : 0)); if (how === "z") c[2] += k * dy; }
  }
  data(id, p, c) {
    const g = this.g; if (!g) return; let i = this.items.get(id); if (!i) { i = { vao: g.createVertexArray(), n: 0 }; this.items.set(id, i); } g.bindVertexArray(i.vao);
    if (p) { if (!i.p) i.p = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, i.p); g.bufferData(g.ARRAY_BUFFER, p, g.STATIC_DRAW); g.enableVertexAttribArray(0); g.vertexAttribPointer(0, 3, g.FLOAT, false, 0, 0); i.n = p.byteLength / 12; }
    if (c) { if (!i.c) i.c = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, i.c); g.bufferData(g.ARRAY_BUFFER, c, g.STATIC_DRAW); g.enableVertexAttribArray(1); g.vertexAttribPointer(1, 4, g.UNSIGNED_BYTE, true, 0, 0); }
    g.bindVertexArray(null); this.soon();
  }
  show(d) {
    const s = this.w.s; if ("cam" in d || "camv" in d) if (!behind(this.w, "cam")) this.cam = [...s.cam];
    if ("items" in d) { const on = new Set(s.items.map(i => i[0])); for (const [k, i] of this.items) if (!on.has(k)) { const g = this.g; g.deleteVertexArray(i.vao); i.p && g.deleteBuffer(i.p); i.c && g.deleteBuffer(i.c); this.items.delete(k); } this.order = [...s.items].filter(i => i[2]).sort((a, b) => a[3] - b[3]); }
    this.soon();
  }
  size() { const r = devicePixelRatio || 1; this.cv.width = Math.max(1, Math.round(this.w.w * r)); this.cv.height = Math.max(1, Math.round(this.w.h * r)); this.draw(); }
  soon() { if (!this.t) this.t = requestAnimationFrame(() => { this.t = 0; this.draw(); }); }
  matrix() {
    const [x, y, z, d, fov, el, az] = this.cam, r = Math.PI / 180, a = (el - 90) * r, b = -(az + 90) * r, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    const near = d * 0.01, far = d * 100, t = Math.tan(fov * r / 2), h = t * this.cv.height / this.cv.width;
    const P = [1 / t, 0, 0, 0, 0, 1 / h, 0, 0, 0, 0, -(far + near) / (far - near), -1, 0, 0, -2 * far * near / (far - near), 0], T = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -d, 1], X = [1, 0, 0, 0, 0, ca, sa, 0, 0, -sa, ca, 0, 0, 0, 0, 1], Z = [cb, sb, 0, 0, -sb, cb, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], C = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, -y, -z, 1];
    return mul(mul(mul(mul(P, T), X), Z), C);
  }
  draw() {
    const g = this.g; if (!g || this.w.w <= 0) return; const s = this.w.s; g.viewport(0, 0, this.cv.width, this.cv.height);
    cx.fillStyle = "#000"; cx.fillStyle = s.bg || "#000"; const h = cx.fillStyle; const v = h[0] === "#" ? [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255) : [0, 0, 0];
    g.depthMask(true); g.clearColor(...v, 1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); g.useProgram(this.pr); g.enable(g.DEPTH_TEST); g.depthFunc(g.LEQUAL); const V = this.matrix();
    for (const [id, kind, , , m, blend, mask, off, col] of this.order || []) {
      const i = this.items.get(id); if (!i || !i.n) continue; g.uniformMatrix4fv(this.um, false, mul(V, m)); g.bindVertexArray(i.vao);
      if (blend) { g.enable(g.BLEND); g.blendFuncSeparate(g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA, g.ONE, g.ONE_MINUS_SRC_ALPHA); } else g.disable(g.BLEND); g.depthMask(!!mask);
      if (off) { g.enable(g.POLYGON_OFFSET_FILL); g.polygonOffset(...off); } else g.disable(g.POLYGON_OFFSET_FILL);
      if (kind === "mesh") g.drawArrays(g.TRIANGLES, 0, i.n); else { g.vertexAttrib4f(1, ...(col || [1, 1, 1, 1])); g.drawArrays(kind === "points" ? g.POINTS : g.LINES, 0, i.n); }
    }
    g.bindVertexArray(null); g.depthMask(true);
  }
  png() { this.draw(); return this.cv.toDataURL("image/png").split(",")[1]; }
  free() { this.g?.getExtension("WEBGL_lose_context")?.loseContext(); }
}
window.GlView = GlView;
