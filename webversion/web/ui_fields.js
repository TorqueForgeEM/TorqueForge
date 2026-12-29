"use strict";
// Field pictures (WebGL: zoom, colour range and flux lines need no new data) and the plots of the program.
const F = { view: null, quantity: null, point: 0, slice: null, position: 0, lines: store.get("tf.lines", true), count: store.get("tf.count", 20), outlines: true, limits: {}, cache: new Map(), size: 0, cam: null, now: null, n: 0, playing: false };
const inFields = () => (innerWidth <= 820 ? document.body.dataset.pane : document.body.dataset.stage) === "fields";
const inPlots = () => (innerWidth <= 820 ? document.body.dataset.pane : document.body.dataset.stage) === "plots";

// ---------------------------------------------------------------------------------------------- data
const CACHE = (navigator.deviceMemory || 8) <= 4 ? 120e6 : 400e6;
const TYPES = { "<f4": Float32Array, "<u4": Uint32Array, "<u2": Uint16Array, u1: Uint8Array };
async function fetchField(position) {
  const args = { view: F.view, quantity: F.quantity, point: F.point, slice: F.slice, position, full: S.view === "full" }, k = JSON.stringify([S.results?.rev, args]);
  let m = F.cache.get(k); if (m) return m;
  m = await editor.call("field", args);
  if (m.bytes) { m.a = {}; for (const [n, [at, len, type]] of Object.entries(m.arrays)) m.a[n] = new TYPES[type](m.bytes.buffer, m.bytes.byteOffset + at, len); }
  F.size += m.bytes?.length || 0; F.cache.set(k, m);
  for (const [old, x] of F.cache) { if (F.size <= CACHE || old === k) break; F.cache.delete(old); F.size -= x.bytes?.length || 0; }
  return m;
}
async function showField(keepChoice = true) {
  if (!inFields()) return;
  const n = ++F.n, box = $("fields"); $("f-tip").hidden = true; if (!S.results) { F.now = null; menus({ views: [], position: 0, positionText: "" }); fieldEmpty("No results yet", "Field pictures appear here after a run."); return; }
  const slow = setTimeout(() => box.classList.add("wait"), 150);
  try {
    const m = await fetchField(F.position); if (n !== F.n) return;
    F.view = m.view ?? null; F.quantity = m.quantity ?? (keepChoice ? F.quantity : null); F.position = m.position ?? 0; menus(m);
    if (!m.a) { F.now = null; fieldEmpty("No field picture", m.message); return; }
    takeField(m);
  } catch (e) { if (n === F.n) { F.now = null; fieldEmpty("The picture could not be made", e.message); } }
  finally { clearTimeout(slow); if (n === F.n) box.classList.remove("wait"); }
}
function fieldEmpty(title, text) { $("fields").classList.add("none"); $("f-empty").replaceChildren(el("strong", { textContent: title }), text); }
function takeField(m) {
  const shape = `${m.view}|${S.view}|${m.bounds.map((v) => v.toFixed(0))}`; $("fields").classList.remove("none"); F.now = m; F.grid = null;
  upload(m); if (F.shape !== shape || !F.cam) { F.shape = shape; fitField(); } else paint();
  $("f-title").textContent = m.title; bar(); marks();
}
function options(id, list, value) {
  const s = $(id), html = list.map(([v, t]) => `<option value="${esc(String(v))}">${esc(t)}</option>`).join(""); s.hidden = list.length < 2;
  if (s.dataset.html !== html) { s.innerHTML = html; s.dataset.html = html; } s.value = String(value);
}
function menus(m) {
  const groups = new Map; for (const v of m.views) { const [g, t] = v.split(" – "); if (!groups.has(g)) groups.set(g, []); groups.get(g).push([v, t]); }
  const html = [...groups].map(([g, l]) => `<optgroup label="${esc(g)}">${l.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("")}</optgroup>`).join(""), s = $("f-view");
  if (s.dataset.html !== html) { s.innerHTML = html; s.dataset.html = html; } s.value = m.view; s.hidden = !m.views.length;
  options("f-quantity", m.quantities || [], m.quantity); options("f-point", (m.points || []).map((t, i) => [i, t]), m.point); options("f-slice", (m.slices || []).map((t, i) => [i, t]), m.slice);
  $("f-play").hidden = !(m.positions > 1); $("f-pos").max = m.positions - 1; $("f-pos").value = m.position; $("f-postext").textContent = m.positionText;
  $("f-linesbox").hidden = !m.a?.a; if (!(m.positions > 1)) play(false);
}

// ---------------------------------------------------------------------------------------------- WebGL
let gl = null, face, wire;
const CLIP = "uniform float clip; in vec2 xy; void cut() { if (clip > 0.) { float t = atan(xy.y, xy.x); if (t < -1e-4) t += 6.2831853; if (t > clip + 1e-4) discard; } }";
const HEAD = "#version 300 es\nprecision highp float;\n";
function program(vs, fs) {
  const p = gl.createProgram(); for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const s = gl.createShader(t); gl.shaderSource(s, HEAD + src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
  return { p, u, vao: gl.createVertexArray(), buf: gl.createBuffer(), n: 0 };
}
function setup() {
  const c = $("f-canvas"); gl = c.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true }); if (!gl) throw Error("This browser has no WebGL 2, which the field pictures need.");
  const vs = "uniform vec4 cam; layout(location=0) in vec2 p; layout(location=1) in vec2 d; out vec2 xy; flat out float v; out float a; void main() { xy = p; v = d.x; a = d.y; gl_Position = vec4((p - cam.xy) * cam.zw, 0., 1.); }";
  face = program(vs, `${CLIP} flat in float v; in float a; uniform float lo, hi, amax, count, width; uniform vec4 over, none; uniform sampler2D cmap; out vec4 o;
    void main() { float s = amax > 0. ? (a + amax) / (2. * amax) * (count + 1.) : 0., w = max(fwidth(s), 1e-12); cut();
      vec3 c = v > 1e37 ? (none.a > 0. ? none.rgb : texture(cmap, vec2(.5 / 256., .5)).rgb) : v > hi ? over.rgb : texture(cmap, vec2(.5 / 256. + clamp((v - lo) / max(hi - lo, 1e-30), 0., 1.) * 255. / 256., .5)).rgb;
      if (amax > 0.) { float k = floor(s + .5); if (k > .5 && k < count + .5) c = mix(c, vec3(0.), .85 * (1. - smoothstep(width - .5, width + .5, abs(s - k) / w))); } o = vec4(c, 1.); }`);
  wire = program(vs, `${CLIP} flat in float v; in float a; uniform vec4 color; out vec4 o; void main() { cut(); o = vec4(color.rgb * color.a, color.a); }`);
  for (const [x, stride] of [[face, 16], [wire, 8]]) { gl.bindVertexArray(x.vao); gl.bindBuffer(gl.ARRAY_BUFFER, x.buf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0); if (stride === 16) { gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8); } }
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  c.addEventListener("webglcontextlost", (e) => { e.preventDefault(); gl = null; }); c.addEventListener("webglcontextrestored", () => { if (F.now) { upload(F.now); paint(); } });
}
function upload(m) {
  if (!gl) setup();
  const { nodes, elements, values, a, lines, cmap } = m.a, out = new Float32Array(elements.length * 4);
  for (let i = 0, o = 0; i < elements.length; i++) { const n = elements[i], v = values[(i / 3) | 0]; out[o++] = nodes[2 * n]; out[o++] = nodes[2 * n + 1]; out[o++] = v === v ? v : 3e38; out[o++] = a ? a[n] : 0; }
  gl.bindBuffer(gl.ARRAY_BUFFER, face.buf); gl.bufferData(gl.ARRAY_BUFFER, out, gl.DYNAMIC_DRAW); face.n = elements.length;
  gl.bindBuffer(gl.ARRAY_BUFFER, wire.buf); gl.bufferData(gl.ARRAY_BUFFER, lines, gl.DYNAMIC_DRAW); wire.n = lines.length / 2;
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 256, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, cmap);
  if (a && !m.aTop) { let t = m.aMax || 0; if (!t) for (const x of a) t = Math.max(t, Math.abs(x)); m.aTop = t; }
}
const rgb = (c, alpha = 1) => { const x = c === "white" ? "#ffffff" : c === "black" ? "#000000" : c, n = parseInt(x.slice(1), 16); return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha]; };
const limits = (m) => F.limits[m.key] || m.auto;
let painting = 0;
function paint() { painting ||= requestAnimationFrame(() => { painting = 0; render(); }); }
function render() {
  const m = F.now, c = $("f-canvas"); if (!m || !gl || !F.cam) return;
  const r = c.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2.5), W = Math.round(r.width * dpr), H = Math.round(r.height * dpr); if (!W || !H) return;
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  const cam = [F.cam.x, F.cam.y, 2 * F.cam.s / r.width, 2 * F.cam.s / r.height], clip = m.clip ? m.clip * Math.PI / 180 : 0, [lo, hi] = limits(m);
  gl.useProgram(face.p); gl.bindVertexArray(face.vao); let u = face.u;
  gl.uniform4fv(u.cam, cam); gl.uniform1f(u.clip, clip); gl.uniform1f(u.lo, lo); gl.uniform1f(u.hi, hi); gl.uniform1f(u.amax, m.a.a && F.lines ? m.aTop : 0); gl.uniform1f(u.count, F.count); gl.uniform1f(u.width, 0.45 * dpr);
  gl.uniform4fv(u.over, rgb(m.over || "#ffd9d2")); gl.uniform4fv(u.none, m.none ? rgb(m.none) : [0, 0, 0, 0]); gl.drawArrays(gl.TRIANGLES, 0, face.n);
  if (F.outlines) { gl.useProgram(wire.p); gl.bindVertexArray(wire.vao); u = wire.u; gl.uniform4fv(u.cam, cam); gl.uniform1f(u.clip, clip); gl.uniform4fv(u.color, rgb(m.outline, 0.7)); gl.drawArrays(gl.LINES, 0, wire.n); }
  placeMarks(r);
}
function fitField() { const m = F.now, r = $("f-canvas").getBoundingClientRect(); if (!m || !r.width) return; const [x0, y0, x1, y1] = m.bounds; F.cam = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, s: 0.94 * Math.min(r.width / (x1 - x0), r.height / (y1 - y0)) }; F.fitted = true; paint(); }
new ResizeObserver(() => { if (inFields()) { if (F.fitted) fitField(); else paint(); } if (inPlots()) { clearTimeout(P.timer); P.timer = setTimeout(showPlot, 250); } }).observe($("cols"));

// ---------------------------------------------------------------------------------------------- labels, pointer, read-out
function marks() { $("f-marks").replaceChildren(...F.now.marks.map((k) => el("span", {}, el("b"), k.text))); }
function placeMarks(r) { const used = []; [...$("f-marks").children].forEach((e, i) => { const k = F.now.marks[i], x = (k.x - F.cam.x) * F.cam.s + r.width / 2, y = r.height / 2 - (k.y - F.cam.y) * F.cam.s; let dy = 0; while (used.some(([a, b]) => Math.abs(a - x) < 150 && Math.abs(b - y - dy) < 17)) dy += 17; used.push([x, y + dy]); e.style.transform = `translate(${x}px,${y + dy}px)`; e.querySelector("b").style.top = `${-dy}px`; e.classList.toggle("left", x > r.width - 170); e.hidden = x < 0 || y < 0 || x > r.width || y > r.height; }); }
const where = (e) => { const r = $("f-canvas").getBoundingClientRect(); return [F.cam.x + (e.clientX - r.left - r.width / 2) / F.cam.s, F.cam.y - (e.clientY - r.top - r.height / 2) / F.cam.s]; };
function elementAt(x, y) {
  const m = F.now, { nodes, elements } = m.a, N = 160; let g = F.grid;
  if (m.clip) { let t = Math.atan2(y, x) * 180 / Math.PI; if (t < 0 || t > m.clip) return -1; }
  if (!g) { // which elements touch which cell
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity; for (let i = 0; i < nodes.length; i += 2) { x0 = Math.min(x0, nodes[i]); x1 = Math.max(x1, nodes[i]); y0 = Math.min(y0, nodes[i + 1]); y1 = Math.max(y1, nodes[i + 1]); }
    g = F.grid = { x0, y0, d: Math.max(x1 - x0, y1 - y0) / N * 1.0001, cells: new Map };
    for (let e = 0; e < elements.length / 3; e++) { const p = [0, 1, 2].map((k) => elements[3 * e + k]), xs = p.map((n) => nodes[2 * n]), ys = p.map((n) => nodes[2 * n + 1]);
      for (let i = ((Math.min(...xs) - x0) / g.d) | 0; i <= (Math.max(...xs) - x0) / g.d; i++) for (let j = ((Math.min(...ys) - y0) / g.d) | 0; j <= (Math.max(...ys) - y0) / g.d; j++) { const k = i * N + j; let c = g.cells.get(k); if (!c) g.cells.set(k, c = []); c.push(e); } }
  }
  for (const e of g.cells.get((((x - g.x0) / g.d) | 0) * N + (((y - g.y0) / g.d) | 0)) || []) {
    const s = [0, 1, 2].map((k) => { const a = elements[3 * e + k], b = elements[3 * e + (k + 1) % 3]; return (nodes[2 * b] - nodes[2 * a]) * (y - nodes[2 * a + 1]) - (nodes[2 * b + 1] - nodes[2 * a + 1]) * (x - nodes[2 * a]); });
    if (s.every((v) => v >= 0) || s.every((v) => v <= 0)) return e;
  }
  return -1;
}
const shown = (v) => (Number.isFinite(v) ? String(Number(v.toPrecision(4))) : "–");
function read(e) {
  const tip = $("f-tip"), m = F.now; if (!m || F.playing) { tip.hidden = true; return; }
  const [x, y] = where(e), i = elementAt(x, y); tip.hidden = i < 0; if (i < 0) return;
  const extra = m.extra.map(([n, u], k) => `${n} ${shown(m.a[`extra${k}`][i])} ${u}`).join(" · ");
  tip.replaceChildren(el("strong", { textContent: `${m.label} ${shown(m.a.values[i])} ${m.unit}` }), ...[m.names[m.a.region[i]], extra].filter(Boolean).map((t) => el("span", { textContent: t })));
  const r = $("f-box").getBoundingClientRect(); tip.style.left = `${Math.min(e.clientX - r.left + 14, r.width - tip.offsetWidth - 6)}px`; tip.style.top = `${Math.min(e.clientY - r.top + 14, r.height - tip.offsetHeight - 6)}px`;
}
{
  const c = $("f-canvas"), down = new Map;
  const zoom = (x, y, k) => { F.fitted = false; F.cam = { x: x - (x - F.cam.x) / k, y: y - (y - F.cam.y) / k, s: F.cam.s * k }; paint(); };
  c.addEventListener("wheel", (e) => { e.preventDefault(); if (F.cam) zoom(...where(e), Math.exp(-Math.sign(e.deltaY) * 0.16)); }, { passive: false });
  c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); down.set(e.pointerId, e); read(e); });
  c.addEventListener("pointermove", (e) => {
    const old = down.get(e.pointerId); if (!old) { read(e); return; } if (!F.cam) return;
    const other = [...down.values()].find((d) => d.pointerId !== e.pointerId);
    if (other) zoom(...where(other), Math.max(Math.hypot(e.clientX - other.clientX, e.clientY - other.clientY), 1) / Math.max(Math.hypot(old.clientX - other.clientX, old.clientY - other.clientY), 1));
    else if (e.clientX !== old.clientX || e.clientY !== old.clientY) { F.fitted = false; F.cam.x -= (e.clientX - old.clientX) / F.cam.s; F.cam.y += (e.clientY - old.clientY) / F.cam.s; $("f-tip").hidden = true; paint(); }
    down.set(e.pointerId, e);
  });
  for (const t of ["pointerup", "pointercancel"]) c.addEventListener(t, (e) => down.delete(e.pointerId));
  c.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") $("f-tip").hidden = true; }); c.addEventListener("dblclick", fitField);
}

// ---------------------------------------------------------------------------------------------- colour range
const span = (m) => { const [lo, hi] = limits(m); return [Math.min(m.data[0], lo), Math.max(m.data[1], hi)]; };
function bar() {
  const m = F.now, [lo, hi] = limits(m), [d0, d1] = span(m), c = $("f-ramp"), x = c.getContext("2d"), px = x.createImageData(256, 1), map = m.a.cmap, over = rgb(m.over || "#ffd9d2");
  for (let i = 0; i < 256; i++) { const v = d0 + (d1 - d0) * i / 255, k = Math.round(Math.min(Math.max((v - lo) / (hi - lo || 1), 0), 1) * 255); for (let j = 0; j < 3; j++) px.data[4 * i + j] = v > hi * (1 + 1e-9) + 1e-12 ? over[j] * 255 : map[3 * k + j]; px.data[4 * i + 3] = 255; }
  x.putImageData(px, 0, 0); const at = (v) => `${(v - d0) / (d1 - d0 || 1) * 100}%`; $("f-lo").style.left = at(lo); $("f-hi").style.left = at(hi);
  if (document.activeElement !== $("f-min")) $("f-min").value = shown(lo); if (document.activeElement !== $("f-max")) $("f-max").value = shown(hi);
  $("f-unit").textContent = m.unit === "–" ? m.label : `${m.label} [${m.unit}]`; $("f-auto").disabled = !F.limits[m.key];
}
function limit(lo, hi) { const m = F.now; if (!m || !(hi > lo)) return; F.limits[m.key] = [lo, hi]; bar(); paint(); }
$("f-scale").addEventListener("pointerdown", (e) => {
  const m = F.now; if (!m) return; const r = $("f-scale").getBoundingClientRect(), [d0, d1] = span(m), at = (p) => d0 + (d1 - d0) * Math.min(Math.max((p.clientX - r.left) / r.width, 0), 1), [lo, hi] = limits(m), low = Math.abs(at(e) - lo) < Math.abs(at(e) - hi), min = (d1 - d0) * 0.002;
  $("f-scale").setPointerCapture(e.pointerId); const move = (p) => { const [a, b] = limits(m); low ? limit(Math.min(at(p), b - min), b) : limit(a, Math.max(at(p), a + min)); }; move(e);
  $("f-scale").onpointermove = move; $("f-scale").onpointerup = $("f-scale").onpointercancel = () => { $("f-scale").onpointermove = null; };
});
$("f-min").onchange = $("f-max").onchange = () => { const a = Number($("f-min").value.replace(",", ".")), b = Number($("f-max").value.replace(",", ".")); if (b > a) limit(a, b); else bar(); };
$("f-auto").onclick = () => { delete F.limits[F.now.key]; bar(); paint(); };

// ---------------------------------------------------------------------------------------------- choices, animation, picture file
$("f-view").onchange = () => { F.view = $("f-view").value; F.position = 0; F.point = 0; play(false); showField(); };
$("f-quantity").onchange = () => { F.quantity = $("f-quantity").value; showField(); }; $("f-point").onchange = () => { F.point = Number($("f-point").value); showField(); }; $("f-slice").onchange = () => { F.slice = Number($("f-slice").value); showField(); };
$("f-pos").oninput = () => { play(false); F.position = Number($("f-pos").value); showField(); };
$("f-lines").checked = F.lines; $("f-count").value = F.count; $("f-lines").onchange = () => { F.lines = $("f-lines").checked; store.set("tf.lines", F.lines); paint(); };
$("f-count").onchange = () => { F.count = Math.min(Math.max(Math.round(Number($("f-count").value)) || 20, 2), 200); $("f-count").value = F.count; store.set("tf.count", F.count); paint(); };
async function play(on) {
  if (on === F.playing) return; F.playing = on; $("f-run").textContent = on ? "Pause" : "Animate"; if (!on) return; $("f-tip").hidden = true;
  while (F.playing && inFields()) {
    const t = performance.now(), n = Number($("f-pos").max) + 1, next = (F.position + 1) % n, seq = F.n; let m;
    try { m = await fetchField(next); } catch { break; }
    if (!F.playing) return; if (seq === F.n && m.a) { F.position = next; $("f-pos").value = next; $("f-postext").textContent = m.positionText; takeField(m); }
    await new Promise((r) => setTimeout(r, Math.max(0, 40 - (performance.now() - t)))); await new Promise(requestAnimationFrame);
  }
  if (F.playing) { F.playing = false; $("f-run").textContent = "Animate"; }
}
$("f-run").onclick = () => play(!F.playing);
const save = (blob, name) => { const a = el("a", { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); };
const fileName = (t) => t.replace(/[^\w\-.,() ]+/g, "_").slice(0, 90);
$("f-save").onclick = () => { // the picture as shown, with title and colour scale
  const m = F.now; if (!m) return; render(); const c = $("f-canvas"), k = c.width / c.getBoundingClientRect().width, out = el("canvas", { width: c.width, height: c.height + 96 * k }), x = out.getContext("2d"), css = getComputedStyle(document.documentElement), [lo, hi] = limits(m);
  x.fillStyle = css.getPropertyValue("--sheet"); x.fillRect(0, 0, out.width, out.height); x.drawImage(c, 0, 36 * k); x.fillStyle = css.getPropertyValue("--text"); x.font = `${13 * k}px "Segoe UI",sans-serif`; x.fillText(m.title, 12 * k, 22 * k, out.width - 24 * k);
  const w = Math.min(420 * k, out.width - 140 * k), y = out.height - 44 * k, map = m.a.cmap; for (let i = 0; i < w; i++) { const j = Math.round(i / w * 255) * 3; x.fillStyle = `rgb(${map[j]},${map[j + 1]},${map[j + 2]})`; x.fillRect(12 * k + i, y, 1.5, 12 * k); }
  x.fillStyle = css.getPropertyValue("--text"); x.fillText(shown(lo), 12 * k, y + 30 * k); x.textAlign = "right"; x.fillText(shown(hi), 12 * k + w, y + 30 * k); x.textAlign = "left"; x.fillText($("f-unit").textContent, 24 * k + w, y + 11 * k);
  out.toBlob((b) => save(b, `${fileName(m.view)}.png`));
};

// ---------------------------------------------------------------------------------------------- plots: the program's own, as pictures
const P = { name: store.get("tf.plot", null), names: [], n: 0, timer: 0, url: null };
async function showPlots() {
  if (!inPlots()) return;
  try { P.names = (await editor.call("graphs")).names; } catch (e) { P.names = []; $("p-note").textContent = e.message; $("p-note").hidden = false; return; }
  const groups = new Map; for (const n of P.names) { const [g, ...t] = n.split(": "); if (!groups.has(g)) groups.set(g, []); groups.get(g).push([n, t.join(": ") || g]); }
  if (!P.names.includes(P.name)) P.name = P.names.find((n) => !n.startsWith("Winding")) || P.names[0];
  $("p-list").replaceChildren(...[...groups].flatMap(([g, l]) => [el("h3", { textContent: g }), ...l.map(([n, t]) => { const b = el("button", { textContent: t[0].toUpperCase() + t.slice(1), onclick: () => { P.name = n; store.set("tf.plot", n); showPlots(); } }); b.setAttribute("aria-pressed", n === P.name); return b; })]));
  $("p-select").replaceChildren(...[...groups].map(([g, l]) => { const o = el("optgroup", { label: g }); o.append(...l.map(([n, t]) => el("option", { value: n, textContent: t, selected: n === P.name }))); return o; }));
  showPlot();
}
async function showPlot() {
  if (!inPlots() || !P.name) return; const n = ++P.n, box = $("p-box").getBoundingClientRect(), slow = setTimeout(() => $("plots").classList.add("wait"), 150);
  const width = Math.max(box.width, innerWidth <= 820 ? 640 : 900), height = Math.max(Math.min(width * box.height / box.width, width * 0.8), width * 0.5);
  try {
    const r = await editor.call("graph", { name: P.name, width, height, scale: Math.min((devicePixelRatio || 1) * Math.max(box.width / width, 0.6), 2.5), light: document.documentElement.classList.contains("light") }); if (n !== P.n) return;
    if (P.url) URL.revokeObjectURL(P.url); P.url = URL.createObjectURL(new Blob([r.bytes], { type: "image/png" })); $("p-img").src = P.url; $("p-img").alt = P.name; $("p-img").hidden = false; $("p-note").hidden = true;
  } catch (e) { if (n === P.n) { $("p-img").hidden = true; $("p-note").hidden = false; $("p-note").textContent = `This plot could not be made: ${e.message}`; } }
  finally { clearTimeout(slow); if (n === P.n) $("plots").classList.remove("wait"); }
}
$("p-select").onchange = () => { P.name = $("p-select").value; store.set("tf.plot", P.name); showPlots(); };
document.querySelectorAll("[data-kind]").forEach((b) => { b.onclick = async () => { b.disabled = true; try { const r = await editor.call("graph", { name: P.name, width: 900, height: 560, scale: 2, light: true, kind: b.dataset.kind }); save(new Blob([r.bytes]), `${fileName(P.name)}.${b.dataset.kind}`); } finally { b.disabled = false; } }; });

// what the pictures belong to has changed
function picturesChanged(results) {
  if (results) { if (F.rev !== S.results?.rev) { F.rev = S.results?.rev; F.cache.clear(); F.size = 0; play(false); F.position = 0; showField(); showPlots(); } } else if (P.name?.startsWith("Winding")) showPlot();
}
function stageShown() { if (inFields()) showField(); else play(false); if (inPlots()) showPlots(); }
