// Shows the program's window: the widgets of the worker (PySide6 stand-in) as HTML. Hovering, scrolling, typing, lists, sliders,
// tabs and the 3D camera react here at once; the worker is told afterwards and answers with what changes.
"use strict";
const $ = (t, c, p) => { const e = document.createElement(t); if (c) e.className = c; if (p) p.append(e); return e; };
const desk = document.getElementById("desk"), meas = document.getElementById("meas"), tip = document.getElementById("tip");
const all = new Map(), styles = new Map(), pix = new Map(), wins = [];
let vars = {}, theme = 0, ackd = 0, sent = 0;
const W = (id) => all.get(id);

// ---------------------------------------------------------------- events to the worker
const line = { head: null, bytes: null, ans: null, queue: [] };   // shared memory, see app_worker.js
const enc = new TextEncoder();
function emit(id, kind, data) {
  const q = line.queue, l = q[q.length - 1];
  if (l && l[1] === id && l[2] === kind && (kind === "move" || kind === "size" || kind === "slide" || kind === "cam")) { l[3] = data; push(); return l[0]; }
  if (kind === "size") { const o = q.find(e => e[1] === id && e[2] === "size"); if (o) { o[3] = data; push(); return o[0]; } }
  if (l && kind === "wheel" && l[2] === "wheel" && l[1] === id) { l[3][4] += data[4]; l[3][5] += data[5]; push(); return l[0]; }
  q.push([++sent, id, kind, data]); push(); return sent;
}
function push() {
  if (!line.head) return;
  if (Atomics.load(line.head, 0)) { Atomics.store(line.head, 2, 1); return; }        // the worker has not read the last ones yet
  if (!line.queue.length) return;
  let n = line.queue.length, b = enc.encode(JSON.stringify(line.queue));
  while (b.length > line.bytes.length && n > 1) { n = Math.ceil(n / 2); b = enc.encode(JSON.stringify(line.queue.slice(0, n))); }
  line.queue.splice(0, n); line.bytes.set(b);
  Atomics.store(line.head, 1, b.length); Atomics.store(line.head, 2, line.queue.length ? 1 : 0); Atomics.store(line.head, 0, 1); Atomics.notify(line.head, 0);
}
const behind = (w, k) => (w.no && w.no[k] || 0) > ackd;   // the user changed it after what the worker knows
const mine = (w, k, no) => { (w.no = w.no || {})[k] = no; };

// ---------------------------------------------------------------- text
const cx = document.createElement("canvas").getContext("2d"), tw = new Map(), fh = new Map();
function textW(font, t) { const k = font + "\n" + t; let v = tw.get(k); if (v === undefined) { cx.font = font; v = cx.measureText(t).width; if (tw.size > 30000) tw.clear(); tw.set(k, v); } return v; }
function fontH(font) { let v = fh.get(font); if (!v) { cx.font = font; const m = cx.measureText("x"); v = [Math.round(m.fontBoundingBoxAscent), Math.round(m.fontBoundingBoxDescent)]; fh.set(font, v); } return v; }
const cw1 = new Map();   // Qt on Windows places letters on whole pixels: the widths its layouts get
function textQ(font, t) { let m = cw1.get(font), s = 0; if (!m) cw1.set(font, m = new Map()); for (const c of t) { let v = m.get(c); if (v === undefined) { cx.font = font; m.set(c, v = Math.round(cx.measureText(c).width)); } s += v; } return s; }
const textS = (font, t) => { const l = t.split("\n"), h = fontH(font); return [Math.max(...l.map(x => Math.max(textQ(font, x), Math.ceil(textW(font, x) - 0.05)))), l.length * (h[0] + h[1])]; };
const mdiv = $("div", "", meas), mc = new Map();
function docS(w, html, cls, width) {                    // size of rich or wrapped text
  if (!html) return [0, fontH(w.font)[0] + fontH(w.font)[1]];
  const k = w.font + "|" + cls + "|" + width + "|" + html; let v = mc.get(k); if (v) return v;
  mdiv.className = cls; mdiv.style.font = w.font; mdiv.style.whiteSpace = cls.includes("rich") ? (width === null ? "nowrap" : "normal") : width === null ? "pre" : "pre-wrap"; mdiv.style.overflowWrap = "break-word";
  mdiv.style.width = width === null ? "max-content" : width === 0 ? "min-content" : width + "px"; if (width === 0) mdiv.style.overflowWrap = "normal";
  if (mdiv.k !== html || mdiv.r !== cls) { if (cls.includes("rich")) mdiv.replaceChildren(rich(html)); else mdiv.textContent = html; mdiv.k = html; mdiv.r = cls; }
  const r = mdiv.getBoundingClientRect(); v = [Math.ceil(r.width - 0.02), Math.ceil(r.height - 0.02)];
  if (mc.size > 6000) mc.clear(); mc.set(k, v); return v;
}
const TAGS = new Set("A B BIG BLOCKQUOTE BR CENTER CODE DD DIV DL DT EM FONT H1 H2 H3 H4 H5 H6 HR I IMG LI OL P PRE S SMALL SPAN STRONG SUB SUP TABLE TBODY TD TFOOT TH THEAD TR TT U UL BODY HTML HEAD STYLE NOBR".split(" "));
const ATTR = new Set("href name id title align valign bgcolor color size face width height border cellpadding cellspacing colspan rowspan style class src alt nowrap start type".split(" "));
function rich(html, imgs) {                             // text of a project may hold anything: only plain formatting gets through
  const d = new DOMParser().parseFromString(html, "text/html"), f = document.createDocumentFragment();
  const go = (a, to) => {
    for (const n of a.childNodes) {
      if (n.nodeType === 3) { to.append(n.data); continue; }
      if (n.nodeType !== 1) continue;
      if (!TAGS.has(n.tagName)) { if (!/^(SCRIPT|IFRAME|OBJECT|EMBED|SVG|MATH|TEMPLATE|NOSCRIPT|TITLE)$/i.test(n.tagName)) go(n, to); continue; }
      if (n.tagName === "STYLE") { if (imgs) { const s = $("style", "", to); s.textContent = "@scope{" + n.textContent.replace(/@import[^;]*;|url\([^)]*\)|expression/gi, "").replace(/(^|\})\s*body\b/g, "$1 :scope") + "}"; } continue; }
      const e = document.createElement(/^(BODY|HTML|HEAD)$/.test(n.tagName) ? "div" : n.tagName === "NOBR" ? "span" : n.tagName);
      if (n.tagName === "NOBR") e.style.whiteSpace = "nowrap";
      for (const { name, value } of n.attributes) {
        if (!ATTR.has(name)) continue;
        if (name === "href") { e.dataset.href = value; continue; }
        if (name === "src") { const k = imgs && imgs[value], p = k && pix.get(k); if (p) { e.src = p.url(); } else if (/^data:image\/(png|jpeg|gif|svg\+xml);/i.test(value)) e.src = value; continue; }
        if (name === "style") { e.style.cssText = value.replace(/url\([^)]*\)/gi, "none").replace(/position\s*:[^;]*/gi, ""); if (/font-size:\s*([\d.]+)pt/i.test(value)) e.style.fontSize = RegExp.$1 * 96 / 72 + "px"; continue; }
        if (name === "id" || name === "name") { e.dataset.name = value; continue; }
        if (name === "class" && !imgs) continue;
        e.setAttribute(name, value);
      }
      go(n, e); to.append(e);
    }
  };
  go(d.head, f); go(d.body, f); return f;
}

// ---------------------------------------------------------------- pictures and painting
class Pix {
  constructor(sp, bufs) {
    this.w = sp.w; this.h = sp.h; this.r = sp.r || 1; this.wait = []; this.ok = true;
    if (sp.b !== undefined) { this.blob = new Blob([bufs[sp.b]], { type: sp.m || "image/png" }); const i = new Image(); i.onload = () => { this.img = i; this.done(); }; i.onerror = () => this.done(); i.src = this.u = URL.createObjectURL(this.blob); }
    else { const c = $("canvas"); c.width = Math.max(1, sp.w); c.height = Math.max(1, sp.h); const g = c.getContext("2d"), ok = paint(g, sp.o || [], bufs, this.r, () => { g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height); paint(g, sp.o, bufs, this.r); this.u = null; this.ok = true; this.done(); }); this.img = c; this.ok = ok; }
  }
  done() { const l = this.wait; this.wait = []; for (const f of l) f(); }
  url() { return this.u || (this.u = this.img.toDataURL()); }
}
const FL = (g, b) => { if (!b) return "#0000"; if (typeof b === "string") return b; if (b[0] === "h") return b[2]; const k = b[0], a = b.slice(1), st = a.pop(); const gr = k === "l" ? g.createLinearGradient(...a) : k === "c" ? g.createConicGradient(...a) : g.createRadialGradient(...(a.length === 3 ? [a[0], a[1], 0, a[0], a[1], a[2]] : a)); for (const [t, c] of st) gr.addColorStop(Math.min(1, Math.max(0, t)), c); return gr; };
function paint(g, ops, bufs, dpr, later) {
  let pen = ["#000", 1, 0, "butt", "miter"], brush = 0, font = vars.font || '12px "Segoe UI"', alpha = 1; const st = []; let ok = true;
  g.save(); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const setP = () => { if (!pen) return false; g.strokeStyle = pen[0]; g.lineWidth = pen[1] || 1; g.setLineDash(pen[2] ? pen[2].map(v => v * (pen[1] || 1)) : []); g.lineDashOffset = (pen[5] || 0) * (pen[1] || 1); g.lineCap = pen[3] || "butt"; g.lineJoin = pen[4] || "miter"; return true; };
  const crisp = () => pen && (pen[1] || 1) % 2 === 1 ? 0.5 : 0;
  const shape = (f, off) => { g.beginPath(); f(0); if (brush) { g.fillStyle = FL(g, brush); g.fill("evenodd"); } if (setP()) { const o = off ? crisp() : 0; if (o) { g.beginPath(); f(o); } g.stroke(); } };
  const textc = () => { g.font = font; g.fillStyle = pen ? pen[0] : "#0000"; g.textBaseline = "alphabetic"; };
  for (const o of ops) {
    const [k, ...a] = o;
    switch (k) {
      case "pen": pen = a[0] === undefined || a[0] === 0 ? 0 : Array.isArray(a[0]) ? a[0] : a; break;
      case "brush": brush = a[0]; break;
      case "font": font = a[0]; break;
      case "alpha": alpha = a[0]; g.globalAlpha = alpha; break;
      case "save": st.push([pen, brush, font, alpha]); g.save(); break;
      case "restore": if (st.length) { [pen, brush, font, alpha] = st.pop(); g.restore(); } break;
      case "move": g.translate(a[0], a[1]); break;
      case "turn": g.rotate(a[0] * Math.PI / 180); break;
      case "scale": g.scale(a[0], a[1]); break;
      case "reset": g.setTransform(dpr, 0, 0, dpr, 0, 0); break;
      case "matrix": g.transform(...a); break;
      case "clip": g.clip(pathOf(a[0]).p); break;
      case "rect": shape(d => g.rect(a[0] + d, a[1] + d, a[2], a[3]), 1); break;
      case "round": shape(d => g.roundRect(a[0] + d, a[1] + d, Math.max(0, a[2]), Math.max(0, a[3]), a[4]), 0); break;
      case "oval": shape(() => g.ellipse(a[0], a[1], Math.abs(a[2]), Math.abs(a[3]), 0, 0, 7)); break;
      case "line": if (setP()) { const c = crisp() && (a[0] === a[2] || a[1] === a[3]) && Number.isInteger(a[0]) && Number.isInteger(a[1]) ? 0.5 : 0; g.beginPath(); g.moveTo(a[0] + c, a[1] + c); g.lineTo(a[2] + c, a[3] + c); g.stroke(); } break;
      case "poly": { const p = a[1], f = () => { for (let i = 0; i < p.length; i += 2) i ? g.lineTo(p[i], p[i + 1]) : g.moveTo(p[i], p[i + 1]); if (a[0]) g.closePath(); }; if (a[0]) shape(f); else if (setP()) { g.beginPath(); f(); g.stroke(); } break; }
      case "path": { const { p, t } = pathOf(a[0], g); const c = a[2]; if (a[1] & 1) { g.fillStyle = FL(g, c || brush); if (c || brush) g.fill(p, "evenodd"); for (const q of t) { g.font = q[2]; g.fillText(q[3], q[0], q[1]); } } if (a[1] & 2) { const keep = pen; if (c) pen = c; if (setP()) g.stroke(p); pen = keep; } break; }
      case "arc": { const [x, y, w, h, s, n, m] = a, r = v => -v * Math.PI / 180; const f = () => { const X = x + w / 2, Y = y + h / 2; if (m === 1) g.moveTo(X, Y); g.ellipse(X, Y, w / 2, h / 2, 0, r(s), r(s + n), n > 0); if (m) g.closePath(); }; if (m) shape(f); else if (setP()) { g.beginPath(); f(); g.stroke(); } break; }
      case "fill": g.fillStyle = FL(g, a[4]); g.fillRect(a[0], a[1], a[2], a[3]); break;
      case "erase": g.clearRect(...a); break;
      case "text": textc(); g.fillText(a[2], a[0], a[1]); break;
      case "box": { textc(); const [x, y, w, h, fl, t] = a, [as, ds] = fontH(font), lh = as + ds; let ls = t.split("\n"); if (fl & 0x1000) ls = ls.flatMap(l => wrap(font, l, w)); if (fl & 0x20 && 0) ls = [ls.join(" ")]; let Y = fl & 0x40 ? y + h - lh * ls.length : fl & 0x80 ? y + (h - lh * ls.length) / 2 : y; for (const l of ls) { const q = textW(font, l), X = fl & 2 ? x + w - q : fl & 4 ? x + (w - q) / 2 : x; g.fillText(l, X, Math.round(Y + as)); Y += lh; } break; }
      case "image": {
        const [x, y, w, h, r] = a; let im = null;
        if (Array.isArray(r)) { im = r.c; if (!im) { im = $("canvas"); im.width = r[2]; im.height = r[3]; im.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(bufs[r[1]].buffer, bufs[r[1]].byteOffset, r[2] * r[3] * 4), r[2], r[3]), 0, 0); r.c = im; } }
        else { const p = pix.get(r); if (p && p.img && (p.ok || !later)) im = p.img; else if (p && later) { p.wait.push(later); ok = false; } }
        if (im) { g.imageSmoothingEnabled = Math.abs(im.width - w * dpr) > 0.5; g.imageSmoothingQuality = "high"; g.drawImage(im, x, y, w, h); } break; }
      case "html": break;
    }
  }
  g.restore(); return ok;
}
function pathOf(o) {
  const p = new Path2D(), t = [];
  for (let i = 0; i < o.length;) switch (o[i]) {
    case "M": p.moveTo(o[i + 1], o[i + 2]); i += 3; break; case "L": p.lineTo(o[i + 1], o[i + 2]); i += 3; break;
    case "C": p.bezierCurveTo(o[i + 1], o[i + 2], o[i + 3], o[i + 4], o[i + 5], o[i + 6]); i += 7; break;
    case "T": t.push(o.slice(i + 1, i + 5)); i += 5; break; default: p.closePath(); i++;
  }
  return { p, t };
}
function wrap(font, t, w) { const out = []; let l = ""; for (const x of t.split(/(?<=[ ])/)) { if (l && textW(font, (l + x).trimEnd()) > w) { out.push(l.trimEnd()); l = x; } else l += x; } out.push(l.trimEnd()); return out; }
const margins = (i, m, p) => { i.style.paddingLeft = m[0] + p + "px"; i.style.paddingRight = m[2] + p + "px"; };
function redraw(w) {
  if (!w.w && w.cv) { w.cv.width = w.cv.height = 0; w.cv.style.width = w.cv.style.height = 0; } // (shrunk to nothing: its last picture goes)
  if (!w.ops || !w.w) return;
  let c = w.cv; if (!c) { c = w.cv = $("canvas", "paint"); w.el.insertBefore(c, [...w.el.children].find(e => e.classList.contains("q")) || null); }
  const r = devicePixelRatio || 1, cw = Math.round(w.pw * r), ch = Math.round(w.ph * r);
  if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch; } else c.getContext("2d").clearRect(0, 0, cw, ch);
  c.style.left = -w.bl + "px"; c.style.top = -w.bt + "px"; c.style.width = w.pw + "px"; c.style.height = w.ph + "px";
  paint(c.getContext("2d"), w.ops, w.bufs, r, () => redraw(w));
}

// ---------------------------------------------------------------- widgets
const L = new Items(W);
class Wd {
  constructor(id, k, cls) {
    this.id = id; this.k = k; this.cls = cls; this.s = { po: [5, 5, 0, 0], sz: [0, 0, -1, -1] }; this.kids = new Set(); this.p = null; this.x = this.y = this.w = this.h = -1; this.bl = this.bt = 0; this.font = '12px "Segoe UI"';
    const e = this.el = $("div", "q " + cls + " k-" + k); e.dataset.i = id; e.wd = this; if (MAKE[k]) MAKE[k](this); this.stale = true; this.dirty = true; this.box = [0, 0, 0, 0]; this.mg = [0, 0, 0, 0]; this.hw = new Map();
    this.frame = /\bQFrame\b/.test(cls) || k === "group"; restyle.add(this);
  }
  read() {                                              // what the style sheet makes of it
    if (!this.el.isConnected) return; const c = getComputedStyle(this.el), n = v => parseFloat(v) || 0;
    this.mg = [n(c.marginLeft), n(c.marginTop), n(c.marginRight), n(c.marginBottom)]; this.bl = n(c.borderLeftWidth); this.bt = n(c.borderTopWidth); this.bd = [this.bl, this.bt, n(c.borderRightWidth), n(c.borderBottomWidth)];
    const pd = [n(c.paddingLeft), n(c.paddingTop), n(c.paddingRight), n(c.paddingBottom)]; this.pd = pd;
    if (this.k === "tabbar" || this.k === "tabs" || this.k === "toolbar") { const o = JSON.stringify(this.part), g = (cl) => { const e = $("div", cl, this.el), z = getComputedStyle(e), v = (a) => n(z[a]); const r = { p: [v("paddingLeft") + v("borderLeftWidth"), v("paddingTop") + v("borderTopWidth"), v("paddingRight") + v("borderRightWidth"), v("paddingBottom") + v("borderBottomWidth")], b: [v("borderLeftWidth"), v("borderTopWidth"), v("borderRightWidth"), v("borderBottomWidth")], left: v("left"), font: `${z.fontWeight} ${z.fontSize} ${z.fontFamily}` }; e.remove(); return r; };
      this.part = this.k === "tabbar" ? [g("x-tab"), g("x-tab selected")] : this.k === "tabs" ? [g("x-pane"), g("x-tab-bar")] : [g("act QToolButton")]; if (o !== JSON.stringify(this.part)) this.touch(); }
    const b = this.box, nb = [0, 1, 2, 3].map(i => this.mg[i] + this.bd[i] + pd[i]), f = `${c.fontStyle === "italic" ? "italic " : ""}${c.fontWeight} ${c.fontSize} ${c.fontFamily}`, q = v => n(c.getPropertyValue(v)), mh = q("--mh") && q("--mh") + nb[1] + nb[3], mw = q("--mw") && q("--mw") + nb[0] + nb[2];
    if (f !== this.font || mh !== this.mh || mw !== this.mw || nb.some((v, i) => v !== b[i])) { this.font = f; this.mh = mh; this.mw = mw; this.box = nb; this.touch(); }
  }
  touch() { for (let w = this; w && !w.dirty; w = w.p) w.dirty = true; if (this.dirty) { for (let w = this.p; w && !w.dirty; w = w.p) w.dirty = true; } this.hc = this.mc_ = null; this.hw.clear(); need = true; }
  fresh() { if (this.dirty && this.s.lay && !this.cleared) { L.forget(this.s.lay); this.hc = this.mc_ = null; this.hw.clear(); this.cleared = true; } else if (this.dirty && !this.cleared) { this.hc = this.mc_ = null; this.hw.clear(); this.cleared = true; } }
  inner() { const c = this.s.cm || [0, 0, 0, 0], b = this.frame && this.k !== "gl" ? this.box : [0, 0, 0, 0]; const u = this.k === "group" ? this.mg[1] : 0; return [b[0] + c[0], b[1] + c[1] - u, b[2] + c[2], b[3] + c[3] + u]; }
  hint() { this.fresh(); if (this.hc) return this.hc; return this.hc = own2(this.s.sh, () => this.nat()); }
  nat() { const h = (HINT[this.k] || HINT.w)(this); return [Math.max(0, Math.ceil(h[0])), Math.max(0, Math.ceil(h[1]))]; }
  min() { this.fresh(); if (this.mc_) return this.mc_; if (this.s.mi) return this.mc_ = own2(this.s.mi, () => { const k = this.s.mi; this.s.mi = null; this.mc_ = null; const r = this.min(); this.s.mi = k; return r; }); const f = MIN[this.k]; return this.mc_ = this.s.sh && !f ? this.s.sh : f ? f(this) : this.s.lay ? HINT.w(this, "min") : this.k === "w" ? [0, 0] : this.hint(); }
  hasHfw() { const s = this.s; if (s.lay) { this.fresh(); return L.geom(s.lay).hfw; } if (this.k === "label") return !!s.wrap && !s.pm; if (this.k === "stack" && s.pg) return W(s.pg).hasHfw(); return false; }
  hfw(w) { this.fresh(); let h = this.hw.get(w); if (h === undefined) { h = Math.ceil((HFW[this.k] || HFW.w)(this, w)); this.hw.set(w, h); } return h; }
  exp() { return wantsSpace(this); }
  // its place in the parent (whole rectangle with the margin of the sheet)
  put(x, y, w, h) {
    const ox = this.p && !this.free ? this.p.bl : 0, oy = this.p && !this.free ? this.p.bt : 0, st = this.el.style;
    w = Math.max(0, w); h = Math.max(0, h);
    if (x !== this.x || ox !== this.ox) { st.left = x - ox + "px"; } if (y !== this.y || oy !== this.oy) st.top = y - oy + "px"; this.x = x; this.y = y; this.ox = ox; this.oy = oy;
    if (w !== this.w || h !== this.h || this.dirty || this.pmg !== this.mg) {
      const nw = w - this.mg[0] - this.mg[2], nh = h - this.mg[1] - this.mg[3]; this.pmg = this.mg; const sz = w !== this.w || h !== this.h;
      this.w = w; this.h = h; this.pw = nw; this.ph = nh; st.width = nw + "px"; st.height = nh + "px";
      this.fresh(); this.arrange(); this.dirty = this.cleared = false;
      if (sz) { if (this.s.ev && this.s.ev.includes("r")) emit(this.id, "size", [w, h]); if (this.cv && !this.raw) redraw(this); else if (this.cv) { this.cv.style.width = nw + "px"; this.cv.style.height = nh + "px"; } }
    }
  }
  arrange() {
    const s = this.s, w = this.w, h = this.h, A = ARR[this.k];
    if (s.lay) { const m = this.inner(); L.lay(s.lay, m[0], m[1], w - m[0] - m[2], h - m[1] - m[3], (id, a, b, c, d) => { const o = W(id); o.p === this && o.put(a, b, c, d); }); }
    if (s.abs) for (const [id, x, y, cw, ch] of s.abs) { const o = W(id); if (!o) continue; const q = cw < 0 ? o.hint() : [cw, ch]; o.put(x, y, q[0], q[1]); }
    if (A) A(this, w, h);
  }
  take(ids, box) {                                     // these widgets are its children, in this order, in the element box
    const to = box || this.el, want = ids.map(W).filter(Boolean); let at = this.cv && this.cv.parentNode === to ? this.cv : null; // (painted things lie below the children)
    for (const o of want) { if (o.p !== this) { if (o.p) o.p.kids.delete(o); o.p = this; this.kids.add(o); } if (o.el.parentNode !== to) { to.insertBefore(o.el, at ? at.nextSibling : to.firstChild); restyleTree(o); } else if (at && !(at.compareDocumentPosition(o.el) & 4)) to.insertBefore(o.el, at.nextSibling); at = o.el; }
  }
  drop(keep) { for (const o of [...this.kids]) if (!keep.has(o.id)) { this.kids.delete(o); o.p = null; o.el.remove(); } }
}
// a size the program sets itself: -1001 / -1002 stand for the natural width / height
function own2(a, f) { if (!a) return f(); if (a[0] !== -1001 && a[1] !== -1002) return a; const n = f(); return [a[0] === -1001 ? n[0] : a[0], a[1] === -1002 ? n[1] : a[1]]; }
let need = false; const restyle = new Set();
const restyleTree = (w) => { restyle.add(w); for (const k of w.kids) restyleTree(k); };
function childIds(w) {
  const s = w.s, o = [];
  if (s.lay) L.each(s.lay, i => o.push(i));
  for (const k of ["pg", "w", "cw", "bar", "corner"]) if (typeof s[k] === "number" && s[k]) o.push(s[k]);
  if (s.ws) for (const [i] of s.ws) o.push(i); if (s.acts) for (const a of s.acts) if (a.w) o.push(a.w); if (s.abs) for (const a of s.abs) o.push(a[0]); return o;
}

// sizes the widget would like to have [px], as Qt's Fusion style with this sheet gives them
const add = (a, b) => [a[0] + b[0] + b[2], a[1] + b[1] + b[3]];
const inHeight = (w, h) => h;
const paneB = (w) => w.part ? w.part[0].b : [1, 0, 1, 1];
const HINT = {
  w(w, q = "hint") { const m = w.inner(); if (!w.s.lay) return q === "min" ? [0, 0] : [0, 0]; const g = L.geom(w.s.lay)[q]; let r = [g[0] + m[0] + m[2], g[1] + m[1] + m[3]]; if (w.k === "group" && w.s.t) r[0] = Math.max(r[0], textS("bold " + w.font.replace(/^\d+ /, ""), w.s.t)[0] + 24); return r; },
  label(w) {
    const s = w.s, c = s.cm || [0, 0, 0, 0], x = 2 * s.mg + c[0] + c[2], y = 2 * s.mg + c[1] + c[3]; let r;
    if (s.pm) r = [s.pm[1], s.pm[2]];
    else if (s.rich) { r = docS(w, s.t, "rich", null); if (s.wrap) r = wrappedSize(w, r, m => docS(w, s.t, "rich", m)); }
    else if (!s.t) r = [Math.round(textW(w.font, "x")), fontH(w.font)[0] + fontH(w.font)[1]]; else { r = textS(w.font, s.t); if (s.wrap) r = wrappedSize(w, r, m => docS(w, s.t, "plain", m)); }
    return add([r[0] + x, r[1] + y], w.box);
  },
  button(w) {
    const s = w.s, f = fontH(w.font), tool = w.cls.startsWith("QToolButton") || /\bQToolButton\b/.test(w.cls); let a = [0, 0];
    const t = s.t ? textS(w.font, s.t) : [0, 0];
    if (tool) return toolButtonSize(w);
    if (s.ic) a = [s.ic[1] + (s.t ? 4 : 0), s.ic[2]]; a = [a[0] + t[0], Math.max(a[1], t[1] || f[0] + f[1])]; if (s.menu) a[0] += 12;
    return add([a[0], inHeight(w, a[1])], w.box);
  },
  check(w) { const t = textS(w.font, w.s.t); return add([16 + (w.s.t ? 6 + t[0] : 0) + (w.s.ic ? 20 : 0), Math.max(16, w.s.t ? t[1] : 0)], w.box); },
  line(w) { return add([106, fontH(w.font)[0] + fontH(w.font)[1] + 2], w.box); },
  spin(w) { return add([w.s.tw + 32, 21], w.box); },
  combo(w) {
    const s = w.s; let m = 0; const ic = s.items.some(i => i[3]);
    if (s.minc) m = s.minc * textW(w.font, "x"); if (s.adj !== 2 || !s.minc) for (const i of s.items) m = Math.max(m, textW(w.font, i[0]));
    return add([Math.ceil(m) + (ic ? s.is[0] + 4 : 0) + 24, 18], w.box);
  },
  slider(w) { return w.s.o === "h" ? [84, w.s.ticks ? 20 : 15] : [w.s.ticks ? 20 : 15, 84]; },
  progress() { return [87, 24]; },
  text() { return [256, 192]; }, table(w) { return fitTable(w) || [256, 192]; }, list() { return [256, 192]; }, tree() { return [256, 192]; }, gl() { return [640, 480]; },
  scroll: (w) => scrollSize(w),
  stack(w) { return w.s.pg ? add(W(w.s.pg).hint(), w.box) : [0, 0]; },
  tabbar(w) { let x = 0; for (const t of tabSizes(w)) x += t; return [x, tabHigh(w)]; },
  tabs: (w) => tabsSize(w),
  split(w) { const h = w.s.o === "h" ? 0 : 1; let a = [0, 0]; w.s.ws.forEach(([i], n) => { const q = W(i).hint(); a[h] += q[h] + (n ? w.s.hw : 0); a[1 - h] = Math.max(a[1 - h], q[1 - h]); }); return a; },
  toolbar(w) { const c = toolCells(w); const m = 2 * barM(w); return [c.reduce((s, d) => s + d.hint + d.space, 0) + m, Math.max(m ? 39 : 0, ...c.map(d => (d.o ? d.o.hint()[1] : d.h || 0) + m))]; },
};
HINT.radio = HINT.check; HINT.group = HINT.w; HINT.color = HINT.line; HINT.menu = () => [100, 24];
// Preferred size of a text that may wrap.
function wrappedSize(w, natural, measure) {
  const limit = w.s.sz[2] < 0 ? Infinity : w.s.sz[2];
  const sample = "abcdefghijklmnopqrstuvwxyz ";
  const char = textW(w.font, sample) / sample.length;
  // Aim at a block about five times as wide as high, 25 to 70 characters wide.
  const wide = Math.sqrt(5 * natural[0] * natural[1]);
  const target = Math.min(limit, Math.ceil(Math.max(25 * char, Math.min(70 * char, wide))));
  if (natural[0] <= target) return natural;
  const size = measure(target);
  if (size[0] <= limit) return size;
  // A single word is wider than the maximum: it gets cut off.
  return [limit, size[1]];
}

// Smallest sensible size of a wrapping label: longest word, one line.
function labelMin(w, block, hint, lineHeight) {
  return [Math.min(block[0], hint[0]), Math.min(lineHeight, hint[1])];
}

// Preferred size of a tool button.
function toolButtonSize(w) {
  const s = w.s;
  const picture = s.arrow ? [16, 16] : s.ic ? [s.ic[1], s.ic[2]] : null;
  const icon = s.sty === 1 ? null : picture;
  const showText = s.t && (s.sty !== 0 || !picture);
  let text = null;
  if (showText) {
    const size = textS(w.font, s.t);
    text = [size[0] + 2 * textW(w.font, " "), size[1]];
  }
  const gap = 4;
  let size;
  if (icon && text) {
    size = s.sty === 3
      ? [Math.max(icon[0], text[0]), icon[1] + gap + text[1]]
      : [icon[0] + gap + text[0], Math.max(icon[1], text[1])];
  } else {
    // An empty button is still one line high.
    const font = fontH(w.font);
    size = icon || text || [0, font[0] + font[1]];
  }
  const menu = s.menu === 2 ? 12 : 0;
  return add([size[0] + menu + 3, size[1] + 3], w.box);
}

// Preferred size of a scroll area: its content, up to a moderate window.
function scrollSize(w) {
  const content = W(w.s.w);
  if (!content) return [194, 130];
  const font = fontH(w.font);
  const line = font[0] + font[1];
  const frame = 2 * (w.bl || 0);
  const bar = w.s.vb === 2 ? 10 : 0;
  const size = content.hint();
  return [
    Math.min(size[0] + frame + bar, Math.round(34 * line)),
    Math.min(size[1] + frame, Math.round(23 * line)),
  ];
}

// Preferred size of a tab widget: tab row on top, page with frame below.
function tabsSize(w) {
  const hintOf = (id) => {
    const widget = id ? W(id) : null;
    return widget ? widget.hint() : [0, 0];
  };
  const bar = hintOf(w.s.bar);
  const corner = hintOf(w.s.corner);
  const page = add(hintOf(w.s.pg), paneB(w));
  // Many tabs scroll, so the row counts with 200 px at most.
  const row = Math.min(bar[0], 200) + corner[0];
  return [Math.max(row, page[0]), Math.max(bar[1], corner[1]) + page[1]];
}

// Does the widget want spare space? 1 = horizontal, 2 = vertical.
function wantsSpace(w) {
  let content = 0;
  if (w.s.lay) {
    w.fresh();
    content = L.geom(w.s.lay).exp;
  } else if (w.k === "stack") {
    const page = W(w.s.pg);
    if (page) content = page.exp();
  }
  let mask = 0;
  for (const bit of [1, 2]) {
    const policy = w.s.po[bit - 1];
    if (policy & 2 || (policy & 1 && content & bit)) mask |= bit;
  }
  return mask;
}
const MIN = {
  label(w) { const s = w.s; if (!s.wrap || s.pm) return w.hint(); const f = fontH(w.font); return labelMin(w, add(docS(w, s.t, s.rich ? "rich" : "plain", 0), w.box), w.hint(), f[0] + f[1] + w.box[1] + w.box[3]); },
  line(w) { return [28 + w.box[0] + w.box[2], w.hint()[1]]; }, slider(w) { return w.s.o === "h" ? [84, 15] : [15, 84]; },
  text: () => [76, 76], table: () => [76, 56], list: () => [76, 56], tree: () => [76, 56], gl: () => [0, 0], scroll: (w) => [76, 76], progress: (w) => [28, 24],
  stack(w) { return w.s.pg ? add(imin(W(w.s.pg)), w.box) : [0, 0]; }, tabbar: (w) => [60, tabHigh(w)],
  tabs(w) { const p = w.s.pg ? imin(W(w.s.pg)) : [0, 0], c = w.s.corner ? W(w.s.corner).hint() : [0, 0]; const q = paneB(w), b = w.s.bar ? W(w.s.bar).hint()[1] : 0; return [Math.max(p[0] + q[0] + q[2], 60 + c[0]), p[1] + Math.max(b, c[1]) + q[1] + q[3]]; },
  split(w) { const h = w.s.o === "h" ? 0 : 1; let a = [0, 0]; w.s.ws.forEach(([i], n) => { const q = imin(W(i)); a[h] += q[h] + (n ? w.s.hw : 0); a[1 - h] = Math.max(a[1 - h], q[1 - h]); }); return a; },
  combo(w) { return w.hint(); }, toolbar: (w) => [31, HINT.toolbar(w)[1]],
};
const imin = (w) => L.info({ w: w.id }).min, ihint = (w) => L.info({ w: w.id }).hint;
const HFW = {
  w(w, x) { const m = w.inner(); return w.s.lay ? L.hfw(w.s.lay, x - m[0] - m[2]) + m[1] + m[3] : w.hint()[1]; },
  label(w, x) { const b = w.box, s = w.s; return s.pm || !s.wrap ? w.hint()[1] : docS(w, s.t, s.rich ? "rich" : "plain", Math.max(1, Math.floor(x - b[0] - b[2] - 2 * s.mg - (s.cm ? s.cm[0] + s.cm[2] : 0))))[1] + b[1] + b[3] + 2 * s.mg + (s.cm ? s.cm[1] + s.cm[3] : 0); },
  stack(w, x) { return w.s.pg ? W(w.s.pg).hfw(x) : 0; },
};

// ---------------------------------------------------------------- how each kind looks and is laid out inside
const icon = (ic, box) => { const p = pix.get(ic[0]), i = $("img", "", box); if (p) { i.src = p.url(); if (!p.ok) p.wait.push(() => { i.src = p.url(); }); } i.draggable = false; i.style.width = (ic[3] || ic[1]) + "px"; i.style.height = (ic[4] || ic[2]) + "px"; return i; };
const off = (e) => !!e.closest(".disabled");
const MAKE = {
  label(w) { w.tx = $("span", "tx", w.el); },
  button(w) { w.el.setAttribute("role", "button"); },
  check(w) { w.el.setAttribute("role", "checkbox"); $("span", "x-indicator", w.el); w.tx = $("span", "", w.el); },
  radio(w) { w.el.setAttribute("role", "radio"); $("span", "x-indicator", w.el); w.tx = $("span", "", w.el); },
  group(w) { w.tt = $("div", "x-title", w.el); },
  line(w) { const i = w.in = $("input", "", w.el); i.spellcheck = false; i.autocomplete = "off"; i.oninput = () => { mine(w, "t", emit(w.id, "edit", i.value)); w.s.t = i.value; clr(w); }; i.onkeydown = (e) => { if (e.key === "Enter") emit(w.id, "enter"); }; },
  spin(w) {
    const i = w.in = $("input", "", w.el); i.spellcheck = false; i.autocomplete = "off"; i.inputMode = "decimal"; i.oninput = () => { mine(w, "t", emit(w.id, "edit", i.value)); w.s.t = i.value; };
    const step = (n) => { if (!off(w.el) && !w.s.ro) { w.no && (w.no.t = 0); emit(w.id, "step", n); } };
    i.onkeydown = (e) => { const n = { ArrowUp: 1, ArrowDown: -1, PageUp: 10, PageDown: -10 }[e.key]; if (n) { step(n); e.preventDefault(); } else if (e.key === "Enter") { emit(w.id, "enter"); i.select(); } };
    for (const [c, n] of [["up", 1], ["down", -1]]) { const b = $("div", "x-" + c + "-button", w.el); $("div", "x-" + c + "-arrow", b); let t; b.onpointerdown = (e) => { if (e.button) return; e.preventDefault(); i.focus(); step(n); b.setPointerCapture(e.pointerId); t = setTimeout(() => { t = setInterval(() => step(n), 60); }, 400); }; b.onpointerup = b.onpointercancel = () => { clearTimeout(t); clearInterval(t); }; }
  },
  combo(w) { w.tx = $("span", "tx", w.el); $("i", "x-down-arrow", $("span", "arr x-drop-down", w.el)); w.el.setAttribute("role", "combobox"); w.el.addEventListener("pointerdown", (e) => { if (e.button || off(w.el) || (e.target.tagName === "INPUT")) return; if (Date.now() - (w.shut || 0) < 150) return; drop(w); }); w.el.addEventListener("keydown", (e) => comboKey(w, e)); },
  slider(w) {
    w.gr = $("div", "x-groove", w.el); w.hd = $("div", "x-handle", w.el);
    const at = (e) => { const r = w.el.getBoundingClientRect(), h = w.s.o === "h", k = h ? (e.clientX - r.left - 7) / (r.width - 14) : 1 - (e.clientY - r.top - 7) / (r.height - 14); return Math.round(w.s.lo + (w.s.hi - w.s.lo) * Math.min(1, Math.max(0, k))); };
    const go = (v) => { v = Math.min(w.s.hi, Math.max(w.s.lo, v)); if (v !== w.s.v) { w.s.v = v; mine(w, "v", emit(w.id, "slide", v)); ARR.slider(w); } };
    w.el.addEventListener("pointerdown", (e) => { if (e.button || off(w.el)) return; w.el.setPointerCapture(e.pointerId); w.drag = true; emit(w.id, "sdown"); go(at(e)); });
    w.el.addEventListener("pointermove", (e) => { if (w.drag) go(at(e)); }); const up = () => { if (w.drag) { w.drag = false; emit(w.id, "sup"); } }; w.el.addEventListener("pointerup", up); w.el.addEventListener("pointercancel", up);
    w.el.addEventListener("keydown", (e) => { const n = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (n && !off(w.el)) { go(w.s.v + n * w.s.st); e.preventDefault(); } });
  },
  progress(w) { w.ch = $("div", "x-chunk", w.el); w.tx = $("div", "tx", w.el); },
  scroll(w) { w.sc = $("div", "sc", w.el); w.vp = $("div", "q QWidget", w.sc); w.vp.style.cssText = "left:0;top:0"; scrolls(w); },
  tabs(w) { w.pane = $("div", "x-pane", w.el); },
  split(w) { w.hs = []; },
  text(w) { w.sc = $("div", "sc", w.el); w.doc = $("div", "doc", w.sc); scrolls(w); },
  table(w) { w.sc = $("div", "sc", w.el); scrolls(w); tableEvents(w); }, list(w) { w.sc = $("div", "sc", w.el); scrolls(w); rowEvents(w); }, tree(w) { w.sc = $("div", "sc", w.el); scrolls(w); rowEvents(w); },
  gl(w) { if (window.GlView) w.gl = new GlView(w); },
  color(w) { const i = w.in = $("input", "", w.el); i.type = "color"; i.oninput = () => emit(w.id, "edit", i.value); },
};
const clr = (w) => { if (w.cl) w.cl.style.visibility = w.s.t ? "visible" : "hidden"; };
function scrolls(w) { let t = 0; w.sc.addEventListener("scroll", () => { if (!t && w.s.sigs !== 0) t = setTimeout(() => { t = 0; emit(w.id, "scrolled", Math.round(w.sc.scrollTop)); }, 120); }, { passive: true }); }
const jc = (a) => a & 4 ? "center" : a & 2 ? "flex-end" : "flex-start", ta = (a) => a & 4 ? "center" : a & 2 ? "right" : a & 8 ? "justify" : "left", va = (a) => a & 0x40 ? "flex-end" : a & 0x20 ? "flex-start" : "center";
const SHOW = {   // (widget, what changed)
  label(w, d) {
    const s = w.s, t = w.tx, st = w.el.style;
    if ("al" in d) { st.justifyContent = jc(s.al); st.alignItems = va(s.al); t.style.textAlign = ta(s.al); }
    if ("mg" in d || "cm" in d) { const c = s.cm || [0, 0, 0, 0]; t.style.margin = [c[1], c[2], c[3], c[0]].map(v => v + s.mg + "px").join(" "); }
    if ("t" in d || "rich" in d || "pm" in d || "wrap" in d) { t.className = "tx " + (s.rich ? "rich " : "") + (s.wrap ? "wr" : "no"); if (s.pm) t.replaceChildren(icon([s.pm[0], s.pm[1], s.pm[2]])); else if (s.rich) t.replaceChildren(rich(s.t)); else t.textContent = s.t; }
    if ("sel" in d) w.el.classList.toggle("sel", !!(s.sel & 1));
  },
  button(w, d) {
    const s = w.s, e = w.el, c = e.classList; c.toggle("checked", !!s.on); c.toggle("raise", !!s.raise); c.toggle("bare", !!s.bare); c.toggle("flat", !!s.flat); c.toggle("under", s.sty === 3); c.toggle("beside", s.sty === 2); if (s.ck) e.setAttribute("aria-pressed", !!s.on);
    if ("t" in d || "ic" in d || "arrow" in d || "menu" in d || "sty" in d) { const cv = w.cv; e.replaceChildren(); if (s.ic && s.sty !== 1) icon(s.ic, e); if (s.arrow) $("span", "arr", e).textContent = ["", "\u25B2", "\u25BC", "\u25C0", "\u25B6"][s.arrow]; if (s.t && !(s.sty === 0 && (s.ic || s.arrow) && /\bQToolButton\b/.test(w.cls))) $("span", "", e).textContent = s.t; if (s.menu && !/\u25BE/.test(s.t)) { const a = $("span", "arr x-menu-indicator", e); a.textContent = "\u25BC"; if (s.menu === 2) a.dataset.menu = 1; } if (cv) e.append(cv); }
  },
  check(w, d) { w.el.classList.toggle("checked", !!w.s.on); w.el.classList.toggle("part", !!w.s.part); w.el.setAttribute("aria-checked", !!w.s.on); if ("t" in d) w.tx.textContent = w.s.t; if ("ic" in d && w.s.ic) w.tx.prepend(icon(w.s.ic)); },
  group(w, d) { w.tt.replaceChildren(); if (w.s.own) return; // (it paints its title itself)
    if (w.s.ck) { const b = $("span", "bx" + (w.s.on ? " on" : ""), w.tt); b.onclick = () => emit(w.id, "click"); } w.tt.append(w.s.t); },
  line(w, d) {
    const s = w.s, i = w.in; if ("t" in d && i.value !== s.t) i.value = s.t; i.placeholder = s.ph; i.readOnly = !!s.ro; i.type = s.pw ? "password" : "text"; i.style.textAlign = ta(s.al); w.el.classList.toggle("readonly", !!s.ro); if ("tm" in d) margins(i, s.tm, 2);
    if (s.clr && !w.cl) { w.cl = $("span", "clr", w.el); w.cl.textContent = "\u2715"; w.cl.onclick = () => { i.value = ""; i.oninput(); i.focus(); }; } if (s.clr) clr(w);
  },
  spin(w, d) { const s = w.s, i = w.in; if ("tm" in d) margins(i, s.tm, 0); if ("t" in d && i.value !== s.t) { const f = document.activeElement === i, p = i.selectionStart; i.value = s.t; if (f && p !== null) i.setSelectionRange(p, p); } i.readOnly = !!s.ro; i.style.textAlign = ta(s.al); w.el.classList.toggle("nb", !!s.nb); },
  combo(w, d) {
    const s = w.s, c = s.items[s.cur_];
    if (s.ed) { if (!w.in) { w.in = $("input"); w.tx.replaceWith(w.in); w.in.oninput = () => mine(w, "tx", emit(w.id, "edit", w.in.value)); w.in.onkeydown = (e) => { if (e.key === "Enter") emit(w.id, "enter"); }; } if (!behind(w, "tx") && s.tx !== null) w.in.value = s.tx; }
    else { w.tx.replaceChildren(); if (c && c[3]) icon([c[3], s.is[0], s.is[1]], w.tx); $("span", "", w.tx).textContent = s.tx !== null && s.tx !== undefined ? s.tx : c ? c[0] : s.ph; w.tx.style.color = c && c[4] ? c[4] : ""; }
    if (w.dl && "items" in d) dropRows(w);
  },
  slider(w) { w.el.classList.add(w.s.o === "h" ? "horizontal" : "vertical"); w.gr.classList.add(w.s.o === "h" ? "horizontal" : "vertical"); w.hd.classList.add(w.s.o === "h" ? "horizontal" : "vertical"); if (w.w > 0) ARR.slider(w); },
  progress(w) { const s = w.s, run = s.lo === s.hi; w.el.classList.toggle("run", run); w.ch.style.width = run ? "" : Math.max(0, 100 * (s.v - s.lo) / (s.hi - s.lo || 1)) + "%"; w.tx.textContent = run ? "" : s.t; },
  scroll(w) { w.take(w.s.w ? [w.s.w] : [], w.vp); w.sc.style.overflowX = w.s.hb === 1 ? "hidden" : "auto"; w.sc.style.overflowY = w.s.vb === 1 ? "hidden" : w.s.vb === 2 ? "scroll" : "auto"; },
  tabbar(w, d) { if ("tabs" in d || "k" in d) tabsShow(w); },
  tabs(w, d) { if (w.s.pg) { (w.pages = w.pages || {})[W(w.s.bar)?.s.k ?? -1] = w.s.pg; } w.take([w.s.pg].filter(Boolean), w.pane); },
  split(w, d) {
    const n = w.s.ws.length; for (const h of w.hs) h.remove(); w.hs = [];
    for (let i = 1; i < n; i++) { const h = $("div", "handle " + w.s.o, w.el); w.hs.push(h); h.onpointerdown = (e) => { h.setPointerCapture(e.pointerId); const p0 = w.s.o === "h" ? e.clientX : e.clientY, s0 = [...w.sz]; h.onpointermove = (m) => { const ws = w.s.ws.map(([q]) => imin(W(q))[w.s.o === "h" ? 0 : 1]); let dl = (w.s.o === "h" ? m.clientX : m.clientY) - p0; dl = Math.max(ws[i - 1] - s0[i - 1], Math.min(s0[i] - ws[i], dl)); w.sz = [...s0]; w.sz[i - 1] += dl; w.sz[i] -= dl; w.dirty = true; need = true; soon(); }; h.onpointerup = h.onpointercancel = () => { h.onpointermove = null; emit(w.id, "moved", w.sz); }; }; }
    if ("szs" in d || "ver" in d || "ws" in d) { if (w.s.szs) { w.sz = null; } }
  },
  text(w, d) {
    const s = w.s; w.el.classList.toggle("nowrap", !!s.nowrap);
    if (!s.ro) { if (!w.ta) { w.ta = $("textarea", "", w.el); w.sc.style.display = "none"; w.ta.spellcheck = false; w.ta.oninput = () => mine(w, "h", emit(w.id, "edit", w.ta.value)); } if (w.ta.value !== s.h) w.ta.value = s.h; w.ta.placeholder = s.ph; return; }
    if (w.ta) { w.ta.remove(); w.ta = null; w.sc.style.display = ""; }
    if ("h" in d || "plain" in d || "imgs" in d) { const end = w.sc.scrollTop + w.sc.clientHeight >= w.sc.scrollHeight - 4; w.doc.className = "doc" + (s.plain ? " plain" : " rich"); if (s.plain) w.doc.textContent = s.h; else { w.doc.replaceChildren(rich(s.h, s.imgs || {})); if (w.anch) { const a = w.anch; w.anch = null; anchor(w, a); } } if (end && s.plain) w.sc.scrollTop = 1e7; }
  },
  table(w, d) { tableShow(w, d); }, list(w) { listShow(w); }, tree(w) { treeShow(w); },
  toolbar(w) { for (const b of w.ab || []) b.remove(); w.ab = []; w.s.acts.forEach((a) => { if (a.w) return w.ab.push($("i")); const b = $("div", a.sep ? "sep" : "act QToolButton" + (a.on ? " on checked" : "") + (a.en ? "" : " off"), w.el); w.ab.push(b); if (a.sep) return; b.dataset.tip = a.tip || ""; if (a.ic) icon(a.ic, b); else b.textContent = a.t; b.onclick = () => a.en && emit(w.id, "act", a.a); }); },
  gl(w, d) { w.gl && w.gl.show(d); },
  color(w) { w.in.value = w.s.t; }, menu(w) { if (w.menu) openMenu(w); },
};
SHOW.radio = SHOW.check;
const ARR = {
  slider(w) { const s = w.s, k = (s.v - s.lo) / (s.hi - s.lo || 1); if (s.o === "h") { const y = Math.round((w.ph - (s.ticks ? 5 : 0)) / 2); w.gr.style.cssText = `left:0;right:0;top:${y - 2}px`; w.hd.style.cssText = `left:${Math.round(k * (w.pw - 14))}px;top:${y - 8}px`; } else { w.gr.style.cssText = `top:0;bottom:0;left:${Math.round(w.pw / 2) - 2}px;width:4px;background:var(--line)`; w.hd.style.cssText = `top:${Math.round((1 - k) * (w.ph - 14))}px;left:${Math.round(w.pw / 2) - 8}px;width:14px;height:14px;border-radius:7px;background:#F7931E`; }
    for (const t of w.tk || []) t.remove(); w.tk = []; if (s.ticks && s.o === "h") { const n = (s.hi - s.lo) / (s.tint || 1); if (n < 80) for (let i = 0; i <= n; i++) { const t = $("div", "tick", w.el); t.style.cssText = `left:${7 + Math.round(i / n * (w.pw - 14))}px;bottom:0`; w.tk.push(t); } } },
  scroll(w) {
    const c = W(w.s.w), v = [w.pw - w.bd[0] - w.bd[2], w.ph - w.bd[1] - w.bd[3]]; if (!c) return; const t = L.info({ w: c.id }); let cw, ch;
    if (w.s.rs) { cw = Math.max(v[0], t.min[0]); const min = (x) => c.hasHfw() ? Math.max(c.hfw(x), 0) : t.min[1]; ch = min(cw); if (ch > v[1] && w.s.vb !== 1) { cw = Math.max(v[0] - 10, t.min[0]); ch = min(cw); } let hv = v[1]; if (cw > v[0] - (ch > v[1] ? 10 : 0) && w.s.hb !== 1) hv -= 10; ch = Math.max(ch, hv); if (w.s.vb === 2) cw = Math.min(cw, Math.max(v[0] - 10, t.min[0])); cw = Math.min(cw, c.s.sz[2] < 0 ? 1e6 : c.s.sz[2]); }
    else [cw, ch] = c.s.sz[2] >= 0 && c.s.sz[0] === c.s.sz[2] ? [c.s.sz[0], c.s.sz[1]] : t.hint;
    w.vp.style.width = cw + "px"; w.vp.style.height = ch + "px"; c.free = true; c.put(0, 0, cw, ch);
  },
  stack(w, x, y) { const c = W(w.s.pg), b = w.box; if (c) c.put(b[0], b[1], x - b[0] - b[2], y - b[1] - b[3]); },
  w(w, x, y) { if (w.s.cw) W(w.s.cw).put(0, 0, x, y); },
  tabbar(w) { tabsShow(w); },
  tabs(w, x, y) {
    const b = W(w.s.bar), c = W(w.s.corner), p = W(w.s.pg); let bh = 0, cw = 0; if (c) { const h = ihint(c); cw = h[0]; bh = h[1]; } if (b) bh = Math.max(bh, b.hint()[1]);
    if (c) { const h = ihint(c); c.put(x - h[0], Math.max(0, Math.trunc((bh - h[1]) / 2)), h[0], h[1]); } const lf = w.part ? w.part[1].left : 0; if (b) b.put(lf, bh - b.hint()[1], Math.min(x - cw - lf, b.hint()[0]), b.hint()[1]);
    w.pane.style.top = bh + "px"; const q = paneB(w); if (p) { p.free = true; p.put(0, 0, x - q[0] - q[2], y - bh - q[1] - q[3]); }
  },
  split(w, x, y) {
    const h = w.s.o === "h", n = w.s.ws.length, tot = (h ? x : y) - w.s.hw * (n - 1), ws = w.s.ws.map(([i]) => W(i)), k = h ? 0 : 1; let z = w.sz && w.sz.length === n ? [...w.sz] : null;
    const mn = ws.map(o => imin(o)[k]);
    if (!z) z = w.s.szs && w.s.szs.length === n ? [...w.s.szs] : ws.map(o => ihint(o)[k]);
    let sum = z.reduce((a, b) => a + b, 0), d = tot - sum; const sf = w.s.ws.map((q, i) => q[1] * z[i]), fs = sf.reduce((a, b) => a + b, 0);
    if (d) z = z.map((v, i) => fs ? v + d * sf[i] / fs : sum ? v * tot / sum : tot / n);
    for (let r = 0; r < n; r++) { let less = 0; z = z.map((v, i) => { if (v < mn[i]) { less += mn[i] - v; return mn[i]; } return v; }); if (less > 0.5) { const j = z.map((v, i) => v - mn[i]), m = j.indexOf(Math.max(...j)); z[m] -= less; } else break; }
    z = z.map(Math.round); z[n - 1] += tot - z.reduce((a, b) => a + b, 0); w.sz = z; let p = 0;
    ws.forEach((o, i) => { h ? o.put(p, 0, z[i], y) : o.put(0, p, x, z[i]); p += z[i]; if (i < n - 1) { w.hs[i].style.cssText = h ? `left:${p}px;top:0;width:${w.s.hw}px;height:${y}px` : `top:${p}px;left:0;height:${w.s.hw}px;width:${x}px`; p += w.s.hw; } });
  },
  toolbar(w, x, y) { const c = toolCells(w), m = barM(w); lineUp(c, m, x - 2 * m); w.s.acts.forEach((a, i) => { const d = c[i]; if (a.w) { const f = L.info({ w: a.w }), h = Math.min(y - 2 * m, f.max[1]); W(a.w).put(d.pos, Math.trunc((y - h) / 2), d.size, h); } else w.ab[i].style.cssText = a.sep ? `left:${d.pos + 3}px;top:8px;height:${y - 16}px` : `left:${d.pos}px;top:${m}px;width:${d.size}px;height:${y - 2 * m}px`; }); },
  table(w) { tableCols(w); }, gl(w) { w.gl && w.gl.size(); }, text() {}, 
};
const barM = (w) => w.s.gap ? 0 : 4; // (a bar with a spacing of its own has no margins)
function toolCells(w) { const l = w.s.acts.map((a) => { const d = cell(); d.empty = false; if (a.w) { const f = L.info({ w: a.w }); d.o = W(a.w); d.hint = f.hint[0]; d.min = f.min[0]; d.max = f.max[0]; d.exp = !!(f.exp & 1); } else { const q = w.part ? w.part[0].p : [2, 2, 2, 2]; d.hint = d.min = d.max = a.sep ? 6 : (a.ic ? a.ic[1] : Math.ceil(textW(w.font, a.t))) + 3 + q[0] + q[2]; d.h = a.ic ? a.ic[2] + 3 + q[1] + q[3] : 0; } d.space = w.s.gap || 1; return d; }); if (l.length) l[l.length - 1].space = 0; return l; }

// tabs
function tabSizes(w) { const [a, b] = w.part || [{ p: [11, 8, 11, 8], font: w.font }, { p: [11, 8, 11, 8], font: w.font }]; return w.s.tabs.map((t, i) => { if (!t[2]) return 0; if (w.s.szs) return w.s.szs[i][0]; const q = i === w.s.k ? b : a; return Math.max(textQ(q.font, t[0]), Math.ceil(textW(q.font, t[0]))) + q.p[0] + q.p[2] + (t[1] ? w.s.is[0] + 16 : 0); }); }
function tabHigh(w) { if (w.s.szs) return Math.max(0, ...w.s.szs.filter((_, i) => w.s.tabs[i][2]).map(z => z[1])); const q = w.part ? w.part[0] : { p: [0, 6, 0, 7], font: w.font }, f = fontH(q.font); return Math.max(f[0] + f[1], w.s.tabs.some(t => t[1]) ? w.s.is[1] : 0) + q.p[1] + q.p[3]; }
function tabsShow(w) {
  const z = tabSizes(w), tot = z.reduce((a, b) => a + b, 0), cv = w.cv, over = tot > w.w && w.w > 0; if (w.tot !== tot) { w.tot = tot; w.touch(); soon(); } w.off = over ? Math.max(0, Math.min(w.off || 0, tot - w.w + 34)) : 0;
  if (over && w.lastk !== w.s.k) { let a = 0; for (let i = 0; i < w.s.k; i++) a += z[i]; if (a < w.off) w.off = a; else if (a + z[w.s.k] > w.off + w.w - 34) w.off = a + z[w.s.k] - w.w + 34; } w.lastk = w.s.k;
  w.el.replaceChildren(); let x = -w.off; w.tr = [];
  w.s.tabs.forEach((t, i) => { w.tr[i] = [x, 0, z[i], w.h]; if (!t[2]) return; const b = $("div", "x-tab" + (i === w.s.k ? " selected" : "") + (t[3] ? "" : " off"), w.el); b.style.left = x + "px"; b.style.width = z[i] + "px"; if (w.s.szs) { b.style.opacity = 0; b.setAttribute("aria-label", t[0]); } if (t[1]) { icon([t[1], ...w.s.is], b); b.style.gap = "9px"; } b.append(t[0]); b.dataset.tip = t[4]; b.setAttribute("role", "tab"); b.onpointerdown = (e) => { if (!e.button && t[3]) pickTab(w, i); }; x += z[i]; });
  if (over) { const m = $("div", "mv", w.el); for (const [c, d] of [["\u25C0", -120], ["\u25B6", 120]]) { const b = $("span", "", m); b.textContent = c; b.onpointerdown = (e) => { e.stopPropagation(); w.off += d; tabsShow(w); }; } }
  if (cv) w.el.append(cv);
}
function pickTab(w, i) {
  if (i === w.s.k) { emit(w.id, "tab", i); return; } w.s.k = i; mine(w, "k", emit(w.id, "tab", i)); tabsShow(w);
  const t = w.p, pg = t && t.k === "tabs" && t.pages && t.pages[i]; if (pg && W(pg)) { t.s.pg = pg; t.drop(new Set(childIds(t))); t.take([pg], t.pane); t.touch(); soon(); }   // the page seen before: at once
}

// lists of combo boxes
let openDrop = null;
function drop(w) {
  closeDrop(); emit(w.id, "open"); openDrop = w; const h = w.lh = $("div", "QComboBox", desk); h.style.cssText = "position:absolute;z-index:9000;border:0;background:none;left:0;top:0;width:0;height:0"; w.dl = $("div", "drop QAbstractItemView sc", h); w.dl.style.position = "absolute"; w.dl.style.inset = "auto"; w.dl.style.font = w.font; dropRows(w);
  const r = w.el.getBoundingClientRect(), d = w.dl.getBoundingClientRect(), H = innerHeight; let wd = Math.max(r.width, w.s.vw || 0); const y = r.bottom + d.height > H && r.top > H - r.bottom ? Math.max(0, r.top - d.height) : r.bottom; w.dl.style.minWidth = wd + "px"; w.dl.style.left = Math.min(r.left, innerWidth - Math.max(wd, d.width) - 2) + "px"; w.dl.style.top = y + "px"; if (y + d.height > H) w.dl.style.maxHeight = H - y - 2 + "px";
  w.dl.querySelector(".cur")?.scrollIntoView({ block: "nearest" });
}
function dropRows(w) {
  w.dl.replaceChildren(); w.dl.style.maxHeight = 25 * Math.max(w.s.maxv, 1) + 2 + "px"; w.hi = w.s.cur_;
  w.s.items.forEach((it, i) => { if (it[6]) return; const r = $("div", (it[7] ? "sep" : "") + (i === w.hi ? " cur" : "") + (it[1] ? "" : " off"), w.dl); r.n = i; if (it[7]) return; if (it[3]) icon([it[3], w.s.is[0], w.s.is[1]], r); $("span", "", r).textContent = it[0]; if (it[2]) r.style.fontWeight = "bold"; if (it[4]) r.style.color = it[4]; if (it[5]) r.dataset.tip = it[5]; r.onpointerenter = () => it[1] && light(w, i); r.onclick = () => { if (it[1]) { choose(w, i); closeDrop(); } }; });
}
function light(w, i) { if (w.hi === i) return; w.hi = i; for (const r of w.dl.children) r.classList.toggle("cur", r.n === i); emit(w.id, "hi", i); }
function choose(w, i) { w.s.cur_ = i; if (w.s.tx !== null && !w.s.ed) w.s.tx = null; mine(w, "cur_", emit(w.id, "pick", i)); if (w.s.ed) w.s.tx = w.s.items[i][0]; SHOW.combo(w, {}); }
function closeDrop() { const w = openDrop; if (!w) return; openDrop = null; w.lh?.remove(); w.lh = w.dl = null; w.shut = Date.now(); emit(w.id, "closed"); }
function comboKey(w, e) {
  if (off(w.el)) return; const it = w.s.items, d = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (d) { let i = (w.dl ? w.hi : w.s.cur_) + d; while (it[i] && (!it[i][1] || it[i][6])) i += d; if (it[i]) { if (w.dl) { light(w, i); [...w.dl.children].find(r => r.n === i)?.scrollIntoView({ block: "nearest" }); } else choose(w, i); } e.preventDefault(); }
  else if (w.dl && e.key === "Enter") { choose(w, w.hi); closeDrop(); e.stopPropagation(); e.preventDefault(); } else if (w.dl && e.key === "Escape") { closeDrop(); e.stopPropagation(); } else if (!w.s.ed && (e.key === " " || e.key === "F4")) { w.dl ? closeDrop() : drop(w); e.preventDefault(); }
  else if (!w.s.ed && e.key.length === 1 && !e.ctrlKey) { const i = it.findIndex((x, n) => n > w.s.cur_ && x[1] && x[0].toLowerCase().startsWith(e.key.toLowerCase())), j = i < 0 ? it.findIndex(x => x[1] && x[0].toLowerCase().startsWith(e.key.toLowerCase())) : i; if (j >= 0) w.dl ? light(w, j) : choose(w, j); }
}

// tables, lists, trees
const cellCss = (e, c) => { const s = e.style; if (c[1]) { s.textAlign = ta(c[1]); } if (c[2] & 1) s.fontWeight = "bold"; if (c[2] & 2) s.fontStyle = "italic"; if (c[3]) s.color = c[3]; if (c[4]) s.background = c[4]; if (c[8]) e.dataset.tip = c[8]; if (c[5] !== undefined && !(c[5] & 32)) s.opacity = 0.6; };
const cellFill = (e, c) => { if (c[6] !== undefined && c[6] >= 0) $("span", "bx" + (c[6] ? " on" : ""), e); if (c[7]) icon([c[7], 16, 16], e); e.append(c[0]); };
function tableShow(w, d) {
  const s = w.s; w.el.classList.toggle("grid", !!s.grid); w.el.classList.toggle("ww", !!s.ww);
  if (["rows", "hl", "vl", "hh", "vh", "spans", "nc", "alt"].some(k => k in d)) {
    const t = w.tb = $("table", "QHeaderView"), top = w.sc.scrollTop, left = w.sc.scrollLeft; w.cg = $("colgroup", "", t); w.td = [];
    if (s.vl) $("col", "", w.cg); for (let c = 0; c < s.nc; c++) $("col", "", w.cg);
    if (!s.hh.off && s.nc) { const r = $("tr", "", $("thead", "", t)); if (s.vl) $("th", "x-section", r); s.hl.forEach((c, i) => { if (s.hh.hid.includes(i)) return; const h = $("th", "x-section", r); cellCss(h, c); h.style.textAlign = c[1] ? ta(c[1]) : s.hh.al ? ta(s.hh.al) : "center"; h.append(c[0]); h.dataset.col = i; if (s.hh.m[i] === 0) { const z = $("span", "rz", h); z.onpointerdown = (e) => { e.stopPropagation(); z.setPointerCapture(e.pointerId); const x0 = e.clientX, w0 = w.cw_[i]; z.onpointermove = (m) => { s.hh.w[i] = Math.max(20, w0 + m.clientX - x0); tableCols(w); }; z.onpointerup = () => { z.onpointermove = null; emit(w.id, "colw", [i, s.hh.w[i]]); }; }; } }); }
    const b = $("tbody", "", t), skip = new Set(), sp = new Map(s.spans.map(q => [q[0] + "," + q[1], q])); 
    s.rows.forEach((r, i) => {
      const tr = $("tr", s.alt && i % 2 ? "alt" : "", b); w.td[i] = []; if (s.vh.hid.includes(i)) tr.style.display = "none"; tr.style.height = (s.vh.w[i] || (s.fit ? 29 : s.vh.d)) + "px";
      if (s.vl) { const h = $("th", "x-section", tr); cellCss(h, s.vl[i]); h.append(s.vl[i][0]); }
      r.forEach((c, j) => { if (skip.has(i + "," + j) || s.hh.hid.includes(j)) return; const q = sp.get(i + "," + j), e = $("td", "", tr); w.td[i][j] = e; e.at = [i, j]; if (q) { e.rowSpan = q[2]; e.colSpan = q[3]; for (let a = 0; a < q[2]; a++) for (let z = 0; z < q[3]; z++) skip.add(i + a + "," + (j + z)); } if (c) { cellCss(e, c); s.dg ? 0 : cellFill(e, c); } });
    });
    w.sc.replaceChildren(t); w.sc.scrollTop = top; w.sc.scrollLeft = left; if (w.w > 0) tableCols(w);
  }
  if ("sel" in d || "rows" in d) { const on = new Set(s.sel.map(String)); w.td.forEach((r, i) => r.forEach((e, j) => e.classList.toggle("on", on.has(i + "," + j)))); }
}
function colHint(w, i) { const s = w.s, b = '700 ' + w.font.replace(/^\d+ /, ""); let m = s.hh.off ? 0 : textS(b, s.hl[i][0])[0] + 9; for (const r of s.rows) { const c = r[i]; if (c) m = Math.max(m, textS(c[2] & 1 ? b : w.font, c[0])[0] + 7 + (c[7] ? 20 : 0) + (c[6] >= 0 ? 18 : 0)); } return Math.ceil(m); }
function tableCols(w) {
  const s = w.s; if (!w.tb || !s.hh.m) return; const vis = [...Array(s.nc).keys()].filter(i => !s.hh.hid.includes(i)), vh = s.vl ? Math.ceil(Math.max(0, ...s.vl.map(c => textW(w.font, c[0])))) + 13 : 0; let room = w.pw - w.bd[0] - w.bd[2] - vh; const cw = {}; const last = vis[vis.length - 1];
  const body = s.rows.reduce((a, _, i) => a + (s.vh.hid.includes(i) ? 0 : s.vh.w[i] || (s.fit ? 29 : s.vh.d)), 0) + (s.hh.off ? 0 : 29); if (body > w.ph - 2 && s.vb !== 1) room -= 10;
  const str = vis.filter(i => s.hh.m[i] === 1); for (const i of vis) if (s.hh.m[i] !== 1) cw[i] = s.hh.m[i] === 3 ? colHint(w, i) : s.hh.w[i] || s.hh.d; let left = room - vis.reduce((a, i) => a + (cw[i] || 0), 0);
  str.forEach((i, n) => { const v = Math.max(20, Math.round(left / (str.length - n))); cw[i] = v; left -= v; }); if (s.hh.last && last !== undefined && !str.length && left > 0) cw[last] += left;
  w.cw_ = cw; let k = 0; const c = w.cg.children; if (s.vl) c[k++].style.width = vh + "px"; for (let i = 0; i < s.nc; i++, k++) { if (cw[i] === undefined) c[k].style.display = "none"; else c[k].style.width = cw[i] + "px"; } w.tb.style.width = vh + vis.reduce((a, i) => a + cw[i], 0) + "px";
}
function fitTable(w) { return null; }
function tableEvents(w) {
  const at = (e) => e.target.closest?.("td")?.at; let from = null;
  w.sc.addEventListener("pointerdown", (e) => { const a = at(e); if (!a || e.button) return; const c = w.s.rows[a[0]][a[1]]; if (e.target.classList.contains("bx") && c && c[5] & 16) { emit(w.id, "cellcheck", [...a, !(c[6] > 0)]); return; } from = a; emit(w.id, "cell", [...a, mods(e)]); if (w.s.edt & 4 && w.last === String(a)) editCell(w, a); w.last = String(a); });
  w.sc.addEventListener("pointerover", (e) => { const a = at(e); if (from && a && e.buttons & 1 && w.s.selm >= 2 && String(a) !== String(from)) emit(w.id, "range", [...from, ...a]); }); addEventListener("pointerup", () => { from = null; });
  w.sc.addEventListener("dblclick", (e) => { const a = at(e); if (!a) return; emit(w.id, "celldbl", a); if (w.s.edt & 3) editCell(w, a); });
  w.sc.addEventListener("click", (e) => { const h = e.target.closest?.("thead th"); if (h && h.dataset.col) emit(w.id, "head", +h.dataset.col); });
  w.el.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return; const s = w.s, c = s.sel[s.sel.length - 1]; if (!c) return; const d = { ArrowDown: [1, 0], ArrowUp: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1], Tab: [0, 1] }[e.key];
    if (d) { let r = c[0] + d[0], k = c[1] + d[1]; if (e.key === "Tab" && k >= s.nc) { k = 0; r++; } if (s.rows[r] && k >= 0 && k < s.nc) { emit(w.id, "cell", [r, k, e.shiftKey && e.key !== "Tab" ? 0x02000000 : 0]); w.td[r]?.[k]?.scrollIntoView({ block: "nearest", inline: "nearest" }); } e.preventDefault(); }
    else if ((e.key === "F2" && s.edt & 8) || (e.key.length === 1 && !e.ctrlKey && s.edt & 16)) { editCell(w, c, e.key === "F2" ? null : e.key); e.preventDefault(); }
  });
}
function editCell(w, a, text) {
  const c = w.s.rows[a[0]]?.[a[1]], e = w.td[a[0]]?.[a[1]]; if (!e || (c && !(c[5] === undefined || c[5] & 2)) || !w.s.edt || e.querySelector("input")) return;
  const i = $("input"), old = c ? c[0] : ""; i.value = text ?? old; e.replaceChildren(i); i.focus(); text ? 0 : i.select(); let fin = false;
  const end = (ok, mv) => { if (fin) return; fin = true; const v = i.value; e.replaceChildren(ok ? v : old); if (ok && v !== old) emit(w.id, "celltext", [...a, v]); if (mv) { emit(w.id, "cell", [Math.min(a[0] + mv[0], w.s.rows.length - 1), Math.min(a[1] + mv[1], w.s.nc - 1), 0]); } w.el.focus(); };
  i.onblur = () => end(true); i.onkeydown = (k) => { if (k.key === "Enter") end(true, [1, 0]); else if (k.key === "Tab") { k.preventDefault(); end(true, [0, 1]); } else if (k.key === "Escape") end(false); k.stopPropagation(); };
}
function listShow(w) { const top = w.sc.scrollTop, on = new Set(w.s.sel); w.sc.replaceChildren(); w.s.rows.forEach(([c, hid], i) => { if (hid) return; const r = $("div", "row" + (on.has(i) ? " on" : "") + (w.s.alt && i % 2 ? " alt" : ""), w.sc); r.key = i; if (c[1]) r.style.justifyContent = jc(c[1]); cellCss(r, c); if (w.s.dg) { r.classList.add("own"); r.style.height = w.s.rh[i] + "px"; r.style.color = r.style.background = ""; } else cellFill(r, c); }); w.sc.scrollTop = top; if (w.s.dg && w.cells) drawCells(w); }
// cells painted by the program (an item delegate): a canvas each
function drawCells(w) {
  const r = devicePixelRatio || 1, T = w.k === "table", rows = T ? 0 : new Map([...w.sc.querySelectorAll(".row")].map(e => [e.key, e]));
  for (const [i, j, cw, ch, ops, over, tip] of w.cells) {
    const e = T ? w.td[i]?.[j] : rows.get(i); if (!e) continue; e.classList.add("own"); if (tip) e.dataset.tip = tip; else delete e.dataset.tip;
    let c = e.querySelector("canvas"); if (!c) e.replaceChildren(c = $("canvas")); c.width = Math.round(cw * r); c.height = Math.round(ch * r); c.style.width = cw + "px"; c.style.height = ch + "px"; c.setAttribute("role", "img"); c.setAttribute("aria-label", T ? w.s.rows[i]?.[j]?.[0] ?? "" : w.s.rows[i]?.[0][0] ?? "");
    const show = (o) => { const g = c.getContext("2d"); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height); paint(g, o, w.cbufs, r, () => show(o)); };
    show(over && e.matches(":hover") ? over : ops); if (over) { e.onpointerenter = () => show(over); e.onpointerleave = () => show(ops); }
  }
}
function treeShow(w) {
  const top = w.sc.scrollTop; w.sc.replaceChildren(); w.fl = []; w.sc.classList.toggle("QHeaderView", !w.s.hoff); if (!w.s.hoff) { const h = $("div", "x-section", w.sc); h.textContent = w.s.hdr.join("   "); }
  const go = (l, n) => { for (const [id, tx, x, b, fg, fl, tp, kids, ck] of l) { const r = $("div", "row" + (id === w.s.k ? " on" : ""), w.sc); r.key = id; w.fl.push(id); r.style.paddingLeft = 4 + n * 20 + "px"; if (b) r.style.fontWeight = "bold"; if (fg) r.style.color = fg; if (tp) r.dataset.tip = tp; if (!(fl & 32)) r.style.opacity = .6; const f = $("span", "fold", r); if (kids.length) { f.textContent = x ? "\u25BE" : "\u25B8"; f.open = x; } if (ck >= 0) $("span", "bx" + (ck ? " on" : ""), r); tx.forEach((t, i) => { const q = $("span", "", r); q.textContent = t; if (i) q.style.marginLeft = "8px"; }); if (x) go(kids, n + 1); } }; go(w.s.rows, 0); w.sc.scrollTop = top;
}
function rowEvents(w) {
  const row = (e) => e.target.closest(".row"), T = w.k === "tree";
  w.sc.addEventListener("pointerdown", (e) => { const r = row(e); if (!r || e.button) return; if (e.target.classList.contains("fold") && e.target.textContent) { emit(w.id, "fold", [r.key, !e.target.open]); e.preventDefault(); return; } if (e.target.classList.contains("bx")) { emit(w.id, "rowcheck", [r.key, !e.target.classList.contains("on")]); return; } if (w.s.selm) { for (const q of w.sc.querySelectorAll(".row.on")) if (!(mods(e))) q.classList.remove("on"); r.classList.add("on"); } emit(w.id, "row", T ? r.key : [r.key, mods(e)]); });
  w.sc.addEventListener("dblclick", (e) => { const r = row(e); if (!r) return; const f = r.querySelector(".fold"); if (T && f.textContent) emit(w.id, "fold", [r.key, !f.open]); emit(w.id, "rowdbl", r.key); });
  w.el.addEventListener("keydown", (e) => { const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; const rs = [...w.sc.querySelectorAll(".row")]; let i = rs.findIndex(r => r.classList.contains("on")); if (d) { const r = rs[i + d]; if (r) { r.scrollIntoView({ block: "nearest" }); emit(w.id, "row", T ? r.key : [r.key, 0]); } e.preventDefault(); } else if (T && rs[i] && (e.key === "ArrowRight" || e.key === "ArrowLeft")) emit(w.id, "fold", [rs[i].key, e.key === "ArrowRight"]); });
}
function anchor(w, a) { const e = [...w.doc.querySelectorAll("[data-name]")].find(q => q.dataset.name === a); if (e) w.sc.scrollTop = e.getBoundingClientRect().top - w.doc.getBoundingClientRect().top; else w.anch = a; }

// ---------------------------------------------------------------- windows and menus
function winSpec(w, g) { w.g = g; if (w.k === "menu") return; const main = g.main; if (main) document.title = g.title || document.title; else if (w.tb_) w.tb_.textContent = g.title; if (g.size && !main) { w.want = g.size; } need = true; }
function showWin(w, g) {
  w.g = g; if (w.k === "menu") { openMenu(w); return; }
  if (w.host) hideWin(w); const main = g.main, plain = g.popup || g.tool || g.bare; const h = w.host = $("div", "win" + (main ? "" : plain ? " pop" : " dlg")); w.want = g.size; w.free = true;
  if (g.modal) { w.veil = $("div", "veil", desk); }
  let body = h; if (!main && !plain) { const b = $("div", "bar", h); w.tb_ = $("b", "", b); w.tb_.textContent = g.title; const x = $("button", "", b); x.textContent = "\u2715"; x.setAttribute("aria-label", "Close"); x.onclick = () => emit(w.id, "close"); b.onpointerdown = (e) => { if (e.target === x) return; b.setPointerCapture(e.pointerId); const X = e.clientX - w.wx, Y = e.clientY - w.wy; b.onpointermove = (m) => { w.moved = [Math.min(innerWidth - 60, Math.max(60 - w.w, m.clientX - X)), Math.max(0, Math.min(innerHeight - 30, m.clientY - Y))]; placeWin(w); }; b.onpointerup = () => { b.onpointermove = null; }; }; body = $("div", "body", h); const gr = $("div", "grip", h); gr.onpointerdown = (e) => { gr.setPointerCapture(e.pointerId); const X = e.clientX - w.w, Y = e.clientY - w.h; w.moved = w.moved || [w.wx, w.wy]; gr.onpointermove = (m) => { w.want = [Math.max(120, m.clientX - X), Math.max(60, m.clientY - Y)]; w.touch(); layout(); }; gr.onpointerup = () => { gr.onpointermove = null; }; }; }
  body.append(w.el); w.body = body; desk.append(h); wins.push(w); restyleTree(w); w.dirty = true; need = true; if (!main && !plain) setTimeout(() => { if (w.host && !w.el.contains(document.activeElement)) (w.el.querySelector("input:not([readonly])") ? 0 : (w.el.tabIndex = -1, w.el.focus())); }, 0);
}
function hideWin(w) { if (w.k === "menu") { closeMenu(w); return; } if (w.host) { w.host.remove(); w.veil?.remove(); w.host = w.veil = null; } const i = wins.indexOf(w); if (i >= 0) wins.splice(i, 1); w.moved = null; w.want = null; }
function placeWin(w) { const g = w.g, bar = w.tb_ && w.host.classList.contains("dlg") ? 30 : 0; let x, y; if (g.main) x = y = 0; else if (w.moved) [x, y] = w.moved; else if (g.popup || g.tool || g.bare) { [x, y] = g.pos || [(innerWidth - w.w) / 2, (innerHeight - w.h) / 2]; x = Math.max(0, Math.min(x, innerWidth - w.w - 2)); y = Math.max(0, Math.min(y, innerHeight - w.h - 2)); } else { x = Math.max(0, Math.round((innerWidth - w.w) / 2)); y = Math.max(0, Math.round((innerHeight - w.h - bar) / 2.4)); } w.wx = x; w.wy = y; w.host.style.left = x + "px"; w.host.style.top = y + "px"; if (w.body !== w.host) { w.body.style.width = w.w + "px"; w.body.style.height = w.h + "px"; } }
let menus = [];
function openMenu(w) {
  if (w.menu) { const m = w.menu; fillMenu(w, m, w.s.items, []); return; }
  const m = w.menu = $("div", "menu QMenu", desk); m.style.zIndex = 9500; menus.push(w); w.subs = []; fillMenu(w, m, w.s.items, []); const p = w.g.pos || [0, 0], r = m.getBoundingClientRect(); m.style.left = Math.max(0, Math.min(p[0], innerWidth - r.width - 2)) + "px"; m.style.top = Math.max(0, p[1] + r.height > innerHeight ? Math.max(0, innerHeight - r.height - 2) : p[1]) + "px";
}
function fillMenu(w, m, items, path) {
  const keep = m.scrollTop; m.replaceChildren(); m.style.setProperty("--ind", items.some(i => i[6]) ? "22px" : items.some(i => i[3]) ? "14px" : "0px");
  for (const it of items) {
    const [i, t, sep, ck, on, en, ic, sub, tp, key, bold] = it; if (sep) { $("hr", "x-separator", m); continue; }
    const r = $("div", "x-item" + (en ? "" : " off disabled") + (sub ? " sub" : ""), m), q = $("i", "", r); if (ck) q.textContent = on ? "\u2713" : ""; else if (ic) icon([ic, 16, 16], q); $("span", "", r).textContent = t; if (key) $("kbd", "", r).textContent = key; if (tp) r.dataset.tip = tp; if (bold) r.style.fontWeight = "bold";
    r.onpointerenter = () => { for (const o of m.children) o.classList.remove("on", "selected"); if (en) r.classList.add("on", "selected"); while (w.subs.length > path.length) w.subs.pop().remove(); if (en) emit(w.id, "hover", [...path, i]); if (sub && en) { const s = $("div", "menu QMenu", desk); s.style.zIndex = 9501 + path.length; w.subs.push(s); fillMenu(w, s, sub, [...path, i]); const a = r.getBoundingClientRect(), b = s.getBoundingClientRect(); s.style.left = (a.right + b.width > innerWidth ? a.left - b.width : a.right - 2) + "px"; s.style.top = Math.max(0, Math.min(a.top - 4, innerHeight - b.height - 2)) + "px"; } };
    r.onclick = () => { if (en && !sub) emit(w.id, "click", [...path, i]); };
  }
  m.scrollTop = keep;
}
function closeMenu(w) { if (!w.menu) return; w.menu.remove(); for (const s of w.subs) s.remove(); w.menu = null; w.subs = []; menus = menus.filter(m => m !== w); }

// ---------------------------------------------------------------- arrange everything that changed
let timer = 0; const soon = () => { if (!timer) timer = requestAnimationFrame(() => { timer = 0; layout(); }); };
function layout() {
  if (restyle.size) { const l = [...restyle]; restyle.clear(); for (const w of l) w.read(); }
  if (openDrop && !openDrop.el.isConnected) closeDrop(); // (its dialog or page is gone)
  if (!need) return; need = false;
  for (const w of wins) {
    if (w.g.main) { w.put(0, 0, innerWidth, innerHeight); w.wx = w.wy = 0; continue; }
    const f = L.info({ w: w.id }), bar = w.host.classList.contains("dlg") ? 32 : 2; let a = w.want ? [...w.want] : [...f.hint]; if (!w.want && w.hasHfw() && a[0] > 0) a[1] = Math.max(w.hfw(a[0]), w.s.sz[1]); a = a.map((v, k) => Math.max(v, k && w.hasHfw() ? 0 : f.min[k])); if (w.hasHfw()) a[1] = Math.max(a[1], w.s.lay ? w.hfw(a[0]) : 0);
    a = [Math.min(a[0], innerWidth - 4), Math.min(a[1], innerHeight - bar)]; w.free = true; w.put(0, 0, Math.round(a[0]), Math.round(a[1])); placeWin(w);
  }
}
addEventListener("resize", () => { need = true; for (const w of wins) w.dirty = true; soon(); emit(0, "screen", [innerWidth, innerHeight, devicePixelRatio]); });

// ---------------------------------------------------------------- what the worker says
const QCUR = ["default", "n-resize", "crosshair", "wait", "text", "ns-resize", "ew-resize", "nesw-resize", "nwse-resize", "move", "none", "row-resize", "col-resize", "pointer", "not-allowed", "help", "progress", "grab", "grabbing"];
const sheet0 = document.getElementById("sheet0"), sheets = document.getElementById("sheets"), wsheet = new Map();
let keys = [];
const DO = {
  new(b, id, k, cls) { all.set(id, new Wd(id, k, cls)); },
  del(b, id) { const w = W(id); if (!w) return; if (openDrop === w) closeDrop(); hideWin(w); if (w.p) { w.p.kids.delete(w); } w.el.remove(); w.gl && w.gl.free(); wsheet.get(id)?.remove(); wsheet.delete(id); all.delete(id); restyle.delete(w); },
  set(b, id, d) {
    const w = W(id); if (!w) return; const s = w.s, e = w.el;
    for (const k of ["t", "on", "cur_", "v", "k", "h", "tx"]) if (k in d && behind(w, k)) delete d[k];
    if (w.drag && "v" in d) delete d.v;
    Object.assign(s, d);
    if ("n" in d) e.dataset.n = s.n; if ("q" in d) { for (const k in w.qk || {}) delete e.dataset[k]; w.qk = {}; for (const k in s.q) { const n = "q" + k[0].toUpperCase() + k.slice(1).toLowerCase(); e.setAttribute("data-q-" + k.toLowerCase(), s.q[k]); } } if ("n" in d || "q" in d) restyleTree(w);
    if ("d" in d) { e.classList.toggle("disabled", !!s.d); e.setAttribute("aria-disabled", !!s.d); } if ("tip" in d) e.dataset.tip = s.tip; if ("cur" in d) e.style.cursor = s.cur === null ? "" : QCUR[s.cur] || "default"; if ("aria" in d && s.aria) e.setAttribute("aria-label", s.aria);
    if ("font" in d) { e.style.font = s.font || ""; restyleTree(w); } if ("fp" in d) { if (w.in || w.k === "text") 0; else if (s.fp & 1) e.tabIndex = 0; else if (s.fp & 2) e.tabIndex = -1; else e.removeAttribute("tabindex"); } if ("pal" in d) { e.style.color = s.pal ? s.pal.WindowText : ""; } if ("fill" in d || "pal" in d) e.style.background = s.fill ? (s.pal ? s.pal.Window : "var(--win)") : "";
    if ("glass" in d) e.style.pointerEvents = s.glass ? "none" : ""; if ("op" in d) e.style.opacity = s.op === 1 ? "" : s.op; if ("fr" in d && (s.fr === 4 || s.fr === 5)) { e.style.background = s.fr === 4 ? "linear-gradient(var(--line),var(--line)) center/100% 1px no-repeat" : "linear-gradient(var(--line),var(--line)) center/1px 100% no-repeat"; w.k !== "label" && !s.sh && (s.sh = s.fr === 4 ? [3, 3] : [3, 3]); }
    const own = childIds(w); if (["lay", "abs", "pg", "w", "cw", "ws", "bar", "corner", "acts"].some(k => k in d)) { w.drop(new Set(own)); }
    if (SHOW[w.k]) SHOW[w.k](w, d);
    if (s.lay && "lay" in d) { const o = []; L.each(s.lay, i => o.push(i)); w.take(o); } if ("cw" in d && s.cw) w.take([s.cw]); if ("ws" in d) w.take(s.ws.map(q => q[0])); if ("acts" in d) w.take(s.acts.filter(a => a.w).map(a => a.w)); if (("bar" in d || "corner" in d) && w.k === "tabs") w.take([s.bar, s.corner].filter(Boolean)); if (w.k === "stack" && "pg" in d && s.pg) w.take([s.pg]);
    if ("abs" in d && s.abs.length) { for (const a of s.abs) { const o = W(a[0]); if (o) { if (o.p !== w) { if (o.p) o.p.kids.delete(o); o.p = w; w.kids.add(o); } e.append(o.el); restyleTree(o); } } }
    if (w.cv && w.el.lastChild !== w.cv && !(s.abs && s.abs.length)) w.el.append(w.cv);
    const quiet = /^(tip|cur|ev|on|v|sel|k|aria|q|d|pal|op|glass|fp|ph|ro|szs|ver|fill|cam|camv|items|bg|cur_|tx|alt|t)$/; if (Object.keys(d).some(k => !quiet.test(k)) || ("t" in d && /^(label|button|check|radio|group)$/.test(w.k)) || ("items" in d && w.k === "combo") || ("ver" in d && w.k === "split")) { w.touch(); }
    if ("ev" in d && s.ev.includes("r") && w.w >= 0) emit(w.id, "size", [w.w, w.h]);
  },
  css(b, id, text, v) {
    if (!id) { sheet0.textContent = text; vars = v; for (const k in v) desk.style.setProperty("--" + k, v[k]); document.documentElement.style.setProperty("--win", v.win); for (const k in v) { tip.style.setProperty("--" + k, v[k]); document.getElementById("busy").style.setProperty("--" + k, v[k]); } tip.className = "QToolTip"; mc.clear(); for (const w of wins) restyleTree(w); return; }
    let s = wsheet.get(id); if (!s) { s = $("style", "", sheets); wsheet.set(id, s); } s.textContent = text; const w = W(id); if (w) { w.styled = /[{]/.test(text); restyleTree(w); }
  },
  show(b, id, g) { showWin(W(id), g); }, hide(b, id) { const w = W(id); w && hideWin(w); }, win(b, id, g) { winSpec(W(id), g); if (W(id).host) W(id).touch(); }, raise(b, id) { const w = W(id); if (w && w.host) { desk.append(w.host); } },
  paint(b, id, ops) { const w = W(id); if (!w) return; w.ops = ops; w.bufs = b; w.raw = ops.some(o => o[0] === "image" && Array.isArray(o[5])); todo.push(w); },
  pix(b, key, sp) { pix.set(key, new Pix(sp, b)); },
  focus(b, id) { after.push(() => { const w = W(id); if (!w) return; const t = w.in || w.ta || w.el; if (t === w.el && t.tabIndex < 0 && !t.hasAttribute("tabindex")) t.tabIndex = -1; quietFocus = true; t.focus({ preventScroll: true }); quietFocus = false; }); },
  blur() { document.activeElement?.blur(); }, select(b, id) { after.push(() => { const w = W(id); (w?.in || w?.ta)?.select(); }); },
  drop(b, id) { after.push(() => { const w = W(id); if (w && !w.dl) drop(w); }); },
  scroll(b, id, o, v) { after.push(() => { const w = W(id); if (w?.sc) o === "v" ? w.sc.scrollTop = v : w.sc.scrollLeft = v; }); },
  reveal(b, id) { after.push(() => W(id)?.el.scrollIntoView({ block: "nearest" })); }, anchor(b, id, a) { after.push(() => anchor(W(id), a)); },
  cells(b, id, l) { const w = W(id); if (!w) return; w.cells = l; w.cbufs = b; drawCells(w); },
  torow(b, id, r) { after.push(() => { const w = W(id); if (!w) return; const e = w.k === "table" ? w.td[r]?.find(Boolean) : [...w.sc.querySelectorAll(".row")].find(q => q.key === r); e?.scrollIntoView({ block: "nearest" }); }); },
  editcell(b, id, r, c) { after.push(() => editCell(W(id), [r, c])); },
  gldata(b, id, item, p, c) { W(id)?.gl?.data(item, p < 0 ? null : b[p], c < 0 ? null : b[c]); },
  cursor(b, n) { desk.style.cursor = n < 0 ? "" : QCUR[n]; document.documentElement.classList.toggle("over", n >= 0); },
  keys(b, l) { keys = l; }, url(b, u) { if (/^(https?:|mailto:)/.test(u)) open(u, "_blank", "noopener"); }, copy(b, t) { navigator.clipboard?.writeText(t).catch(() => {}); }, copysel() { document.execCommand("copy"); },
  copypix(b, k) { const p = pix.get(k); if (p) fetch(p.url()).then(r => r.blob()).then(x => navigator.clipboard.write([new ClipboardItem({ [x.type]: x })])).catch(() => {}); },
  settings(b, s) { try { localStorage.setItem("torqueforge", JSON.stringify(s)); } catch { /* private window */ } },
  tip(b, x, y, t) { t ? showTip(t, x, y) : hideTip(); },
  pickfile(b, exts, many) { const i = $("input"); i.type = "file"; i.accept = exts; i.multiple = !!many; i.onchange = () => window.sendFiles([...i.files]); i.oncancel = () => emit(0, "picked", []); i.click(); },
};
let todo = [], after = [], quietFocus = false;
function apply(ack, ops, bufs) {
  ackd = Math.max(ackd, ack); for (const [k, ...a] of ops) { const f = DO[k] || (window.MORE && MORE[k]); if (f) try { f(bufs, ...a); } catch (e) { console.error("qt", k, a, e); } else console.warn("qt: unknown", k); }
  layout(); const t = todo; todo = []; for (const w of new Set(t)) { redraw(w); } const l = after; after = []; for (const f of l) f(); layout();
}
const place = (w) => { const r = w.el.getBoundingClientRect(); return [r.left - w.mg[0], r.top - w.mg[1], w.w, w.h, w.x, w.y]; };
const ASK = {
  geo(id) { const w = W(id); return w && w.el.isConnected && w.w >= 0 ? place(w) : null; }, hint(id) { layout(); const w = W(id); if (!w) return null; w.fresh(); return w.nat(); }, hfw(id, x) { return W(id)?.hfw(x); },
  scroll(id) { const s = W(id)?.sc; return s ? [s.scrollTop, s.scrollHeight - s.clientHeight, s.scrollLeft, s.scrollWidth - s.clientWidth] : [0, 0, 0, 0]; }, viewport(id) { const s = W(id)?.sc; return s ? [s.clientWidth, s.clientHeight] : null; },
  tab(id, i) { return W(id)?.tr?.[i]; }, cols(id) { const w = W(id); return w?.cw_ ? Array.from({ length: w.s.nc }, (_, i) => w.cw_[i] || 0) : null; }, split(id) { return W(id)?.sz; },
  doc(html, width, font) { return docS({ font }, html, "rich", width > 0 ? width : null); },
  async png(k) { let p = pix.get(k); if (!p) return null; for (let i = 0; i < 200 && !p.img; i++) await new Promise(r => setTimeout(r, 10)); const c = $("canvas"); c.width = p.w; c.height = p.h; if (p.img) c.getContext("2d").drawImage(p.img, 0, 0, p.w, p.h); return c.toDataURL("image/png").split(",")[1]; },
  glpng(id) { return W(id)?.gl?.png(); },
};

// ---------------------------------------------------------------- mouse, keys, focus, tool tips
const mods = (e) => (e.shiftKey ? 0x02000000 : 0) | (e.ctrlKey || e.metaKey ? 0x04000000 : 0) | (e.altKey ? 0x08000000 : 0), QB = [1, 4, 2, 8, 16], qbs = (e) => (e.buttons & 1) | (e.buttons & 2) | (e.buttons & 4);
const wdOf = (e) => { while (e && !e.wd) e = e.parentNode; return e ? e.wd : null; }, has = (w, f) => w.s.ev && w.s.ev.includes(f);
const SOLID = /^(button|check|radio|line|spin|combo|slider|table|list|tree|tabbar|gl)$/;
const target = (e, f) => { for (let w = wdOf(e.target); w; w = w.p) { if (has(w, f)) return w; if (SOLID.test(w.k)) return null; } return null; };
const pt = (w, e) => { const r = w.el.getBoundingClientRect(); return [e.clientX - r.left + w.mg[0], e.clientY - r.top + w.mg[1], e.clientX, e.clientY]; };
let chain = [], inner = 0, held = null;
function pointer(e) {
  const l = []; for (let w = wdOf(e.target); w; w = w.p) l.unshift(w.id); const id = l[l.length - 1] || 0; if (id === inner) return;
  const a = new Set(l), b = new Set(chain), inn = l.filter(i => !b.has(i) && has(W(i), "e")), out = chain.filter(i => !a.has(i) && W(i) && has(W(i), "e")).reverse(); chain = l; inner = id; if (inn.length || out.length || l.some(i => has(W(i), "e"))) emit(0, "in", [inn, out, id, e.clientX, e.clientY]);
}
desk.addEventListener("pointerover", pointer); document.documentElement.addEventListener("pointerleave", (e) => { if (chain.length) { emit(0, "in", [[], chain.filter(i => W(i) && has(W(i), "e")).reverse(), 0, e.clientX, e.clientY]); chain = []; inner = 0; } });
desk.addEventListener("pointerdown", (e) => {
  hideTip(); if (openDrop && !openDrop.dl.contains(e.target) && !openDrop.el.contains(e.target)) closeDrop();
  if (menus.length && !e.target.closest(".menu")) { for (const m of [...menus]) emit(m.id, "close"); for (const m of [...menus]) closeMenu(m); e.stopPropagation(); }
  const top = wins[wins.length - 1]; if (top && top.g.popup && !top.host.contains(e.target)) emit(top.id, "close");
  const w = target(e, "m") || target(e, "M") || target(e, "D"); if (w && !off(w.el)) { held = w; emit(w.id, "press", [...pt(w, e), QB[e.button], qbs(e), mods(e)]); if (w.cv && !w.in) try { w.el.setPointerCapture(e.pointerId); } catch { /* gone */ } }
}, true);
addEventListener("pointermove", (e) => { let w = held; if (w ? !(has(w, "D") || has(w, "M")) : !(w = target(e, "M"))) return; emit(w.id, "move", [...pt(w, e), 0, qbs(e), mods(e)]); });
addEventListener("pointerup", (e) => { const w = held; held = null; if (w && W(w.id)) emit(w.id, "release", [...pt(w, e), QB[e.button], qbs(e), mods(e)]); }); addEventListener("pointercancel", () => { held = null; });
desk.addEventListener("dblclick", (e) => { const w = target(e, "d"); if (w) emit(w.id, "dbl", [...pt(w, e), QB[e.button], qbs(e), mods(e)]); });
desk.addEventListener("wheel", (e) => { const w = target(e, "w"); if (!w || w.k === "gl") return; e.preventDefault(); const k = e.deltaMode ? 40 : 1.2; emit(w.id, "wheel", [...pt(w, e), -e.deltaX * k, -e.deltaY * k, qbs(e), mods(e)]); }, { passive: false });
desk.addEventListener("contextmenu", (e) => { if (e.target.closest("input,textarea,.sel,.doc")) return; e.preventDefault(); for (let w = wdOf(e.target); w; w = w.p) if (w.s.ctx === 3 || w.s.ctx === 2) { emit(w.id, "menu?", pt(w, e)); return; } });
desk.addEventListener("click", (e) => {
  const a = e.target.closest?.("[data-href]"); if (a) { const w = wdOf(a); if (a.dataset.href) emit(w.id, "link", a.dataset.href); return; }
  const w = wdOf(e.target); if (!w || off(w.el)) return;
  if (w.k === "button") { if (e.target.dataset.menu) emit(w.id, "menu"); else press(w); } else if (w.k === "check") { w.s.on = w.s.on ? 0 : 1; SHOW.check(w, {}); mine(w, "on", emit(w.id, "click", w.s.on)); } else if (w.k === "radio") { if (!w.s.on) { w.s.on = 1; SHOW.check(w, {}); } emit(w.id, "click", 1); }
});
const press = (w) => emit(w.id, "click", null);
const NAMES = { " ": "Space", ArrowLeft: "Left", ArrowRight: "Right", ArrowUp: "Up", ArrowDown: "Down", Delete: "Del", Escape: "Esc", PageUp: "PgUp", PageDown: "PgDown", Insert: "Ins" };
addEventListener("keydown", (e) => {
  const seq = (e.ctrlKey || e.metaKey ? "Ctrl+" : "") + (e.altKey ? "Alt+" : "") + (e.shiftKey ? "Shift+" : "") + (NAMES[e.key] || (e.key.length === 1 ? e.key.toUpperCase() : e.key)), inText = /^(INPUT|TEXTAREA)$/.test(document.activeElement?.tagName);
  if (menus.length && e.key === "Escape") { for (const m of [...menus]) { emit(m.id, "close"); closeMenu(m); } e.preventDefault(); return; }
  if (openDrop) return;
  const w = wdOf(document.activeElement), top = wins[wins.length - 1];
  if (keys.includes(seq) && !(inText && !e.ctrlKey && !e.altKey && !/^F\d/.test(e.key)) && !(inText && /^Ctrl\+(C|V|X|A|Z|Y)$/.test(seq))) { document.activeElement?.blur?.(); if (w) w.el.focus?.(); emit(0, "shortcut", seq); e.preventDefault(); return; }
  if (top && !top.g.main) { if (e.key === "Escape") { emit(top.id, "close"); e.preventDefault(); return; } if (e.key === "Enter" && document.activeElement?.tagName !== "TEXTAREA" && w?.k !== "button") { setTimeout(() => emit(top.id, "default"), 0); } }
  if (w && !off(w.el) && (e.key === " " || e.key === "Enter") && !w.in) { if (w.k === "button") { press(w); e.preventDefault(); } else if (e.key === " " && /check|radio/.test(w.k)) { w.el.click(); e.preventDefault(); } }
  for (let q = w; q; q = q.p) if (has(q, "k")) { emit(q.id, "key", [e.key, mods(e), e.key.length === 1 ? e.key : "", e.repeat]); if (!inText && /^(Arrow|Page|Home|End| )/.test(e.key)) e.preventDefault(); break; }
});
addEventListener("keyup", (e) => { for (let q = wdOf(document.activeElement); q; q = q.p) if (has(q, "k")) { emit(q.id, "keyup", [e.key, mods(e), "", false]); break; } });
let how = "other"; addEventListener("pointerdown", () => { how = "mouse"; }, true); addEventListener("keydown", (e) => { if (e.key === "Tab") how = "tab"; }, true);
desk.addEventListener("focusin", (e) => { const w = wdOf(e.target); if (w) { if (!quietFocus) emit(w.id, "focus", how); if (w.k === "spin" && how === "tab") w.in.select(); } }); desk.addEventListener("focusout", (e) => { const w = wdOf(e.target); if (w && !quietFocus && !(e.relatedTarget && w.el.contains(e.relatedTarget))) emit(w.id, "blur"); });
let tipT = 0, tipE = null; const hideTip = () => { clearTimeout(tipT); tip.hidden = true; tipE = null; };
function showTip(t, x, y) { const r = /<\w+[^>]*>/.test(t); tip.className = "QToolTip" + (r ? " rich" : ""); if (r) tip.replaceChildren(rich(t)); else tip.textContent = t; tip.hidden = false; tip.style.left = tip.style.top = "0"; const b = tip.getBoundingClientRect(); tip.style.left = Math.max(0, Math.min(x + 2, innerWidth - b.width - 4)) + "px"; tip.style.top = (y + 21 + b.height > innerHeight ? Math.max(0, y - b.height - 6) : y + 21) + "px"; }
desk.addEventListener("pointermove", (e) => { if (e.pointerType === "touch") return; let t = e.target; while (t && t !== desk && !(t.dataset && t.dataset.tip) && !(t.wd && has(t.wd, "t"))) t = t.parentNode; if (t === desk) t = null; if (tipE && t !== tipE) hideTip(); if (!t || e.buttons) { clearTimeout(tipT); return; } if (tipE === t && !tip.hidden) return; clearTimeout(tipT); const x = e.clientX, y = e.clientY; tipT = setTimeout(() => { tipE = t; if (t.wd && has(t.wd, "t")) { const p = pt(t.wd, e); emit(t.wd.id, "tip", p); } if (t.dataset.tip) showTip(t.dataset.tip, x, y); }, 700); });
desk.addEventListener("dragover", (e) => e.preventDefault()); desk.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) window.dropFiles?.([...e.dataTransfer.files]); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => emit(0, "theme", e.matches ? "dark" : "light"));
