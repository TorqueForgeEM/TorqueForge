"use strict";
// The charts of the results, drawn as SVG from the data of the server: lines over one quantity and maps in colour
// bands. Colours come from classes of the style sheet, so they follow the light or dark setting without redrawing.
// (el() and svg() are in app.js.)

const CHART_HEIGHT = 270;
const SHADES = 10;  // colour bands of a map in the style sheet

const figure = (v) => (v === null || v === undefined ? "–"
  : v.toLocaleString("en-US", { maximumSignificantDigits: 4 }));
const quantity = (v, unit) => `${figure(v)}${unit && !unit.startsWith("°") ? " " : ""}${unit}`;
const withUnit = (axis) => (axis.unit ? `${axis.label} [${axis.unit}]` : axis.label);

function ticksOf(lo, hi, count, unit) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / Math.max(count, 1);
  const p = 10 ** Math.floor(Math.log10(raw));
  const steps = unit === "° el." && raw > 5 ? [10, 15, 30, 45, 60, 90, 180] : [1, 2, 2.5, 5, 10].map((s) => s * p);
  const step = steps.find((s) => s >= raw * 0.999) || steps.at(-1);
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * step; k += 1) out.push(Number((k * step).toPrecision(10)));
  return out;
}

const values = (rows) => rows.flat().filter((v) => v !== null);

function range(numbers) {
  let lo = Infinity, hi = -Infinity;
  for (const v of numbers) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  if (lo > hi) return [0, 1];
  return lo === hi ? [lo - (Math.abs(lo) * 0.05 || 1), hi + (Math.abs(hi) * 0.05 || 1)] : [lo, hi];
}

// the frame of a chart: scales, grid lines, tick labels and axis titles
function frame(width, x, y, xs, ys) {
  const yTicks = ticksOf(ys[0], ys[1], 5, y.unit);
  const left = 14 + 7 * Math.max(...yTicks.map((t) => figure(t).length));
  const box = { left, right: width - 22, top: 26, bottom: CHART_HEIGHT - 38 };
  const px = (v) => box.left + (v - xs[0]) / (xs[1] - xs[0]) * (box.right - box.left);
  const py = (v) => box.bottom - (v - ys[0]) / (ys[1] - ys[0]) * (box.bottom - box.top);
  const root = svg("svg", { viewBox: `0 0 ${width} ${CHART_HEIGHT}`, width, height: CHART_HEIGHT, tabindex: "0", role: "img" });
  const back = svg("g", { class: "axes" });
  for (const t of yTicks) {
    back.append(svg("line", { x1: box.left, x2: box.right, y1: py(t), y2: py(t), class: t === 0 ? "zero" : "grid" }),
      svg("text", { x: box.left - 6, y: py(t), "text-anchor": "end", "dominant-baseline": "central" }, figure(t)));
  }
  for (const t of ticksOf(xs[0], xs[1], Math.floor((box.right - box.left) / 70), x.unit)) {
    back.append(svg("line", { x1: px(t), x2: px(t), y1: box.bottom, y2: box.bottom + 4, class: "zero" }),
      svg("text", { x: px(t), y: box.bottom + 16, "text-anchor": "middle" }, figure(t)));
  }
  back.append(svg("text", { x: 2, y: 13 }, withUnit(y)),
    svg("text", { x: box.right, y: CHART_HEIGHT - 4, "text-anchor": "end" }, withUnit(x)));
  root.append(back);
  return { root, box, px, py };
}

const pathOf = (points) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");

// a box with the values under the pointer; rows: [value, name, class of the line key]
function showTip(plot, at, width, title, rows) {
  const tip = plot.querySelector(".tip");
  tip.replaceChildren(el("div", { textContent: title }), ...rows.map(([value, name, key]) => el("div", {},
    ...(key ? [el("span", { className: `key ${key}` })] : []), el("strong", { textContent: value }), ` ${name}`)));
  tip.hidden = false;
  tip.style.left = `${at < width / 2 ? at + 12 : Math.max(at - 12 - tip.offsetWidth, 0)}px`;
}

function hideTip(plot, marks) {
  plot.querySelector(".tip").hidden = true;
  marks.replaceChildren();
}

// the pointer and the arrow keys move the same mark; move(event) and step(key) show it
function interact(root, plot, marks, move, step) {
  root.addEventListener("pointermove", (ev) => {
    const r = root.getBoundingClientRect();
    move(ev.clientX - r.left, ev.clientY - r.top);
  });
  root.addEventListener("pointerleave", () => hideTip(plot, marks));
  root.addEventListener("blur", () => hideTip(plot, marks));
  root.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") hideTip(plot, marks);
    else if (ev.key.startsWith("Arrow") && step(ev.key)) ev.preventDefault();
  });
}

function nearest(list, v) {
  let best = 0;
  for (let i = 1; i < list.length; i += 1) if (Math.abs(list[i] - v) < Math.abs(list[best] - v)) best = i;
  return best;
}

// ------------------------------------------------------------------------------------------------ lines
function drawLines(c, plot, width) {
  const xs = range(values(c.series.map((s) => s.x)));
  let ys = range(values(c.series.map((s) => s.y)));
  if (c.x.unit === "rpm" && ys[0] >= 0) ys = [0, ys[1]];
  const room = 0.06 * (ys[1] - ys[0]);
  ys = [ys[0] === 0 ? 0 : ys[0] - room, ys[1] + room];
  const { root, box, px, py } = frame(width, c.x, c.y, xs, ys);
  c.series.forEach((s, k) => {
    let d = "", pen = false;
    s.x.forEach((x, i) => {
      if (x === null || s.y[i] === null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${px(x).toFixed(1)} ${py(s.y[i]).toFixed(1)}`;
      pen = true;
    });
    root.append(svg("path", { d, class: `line s${k + 1}` }));
  });
  const marks = svg("g");
  root.append(marks);
  let at = -1;
  const longest = c.series.reduce((a, b) => (b.x.length > a.x.length ? b : a));
  const show = (i) => {
    at = i;
    const x = longest.x[i];
    marks.replaceChildren(svg("line", { x1: px(x), x2: px(x), y1: box.top, y2: box.bottom, class: "cross" }));
    const rows = c.series.map((s, k) => {
      const j = s === longest ? i : nearest(s.x, x);
      if (s.y[j] !== null) marks.append(svg("circle", { cx: px(s.x[j]), cy: py(s.y[j]), r: 4, class: `dot s${k + 1}` }));
      return [quantity(s.y[j], c.y.unit), c.series.length > 1 ? s.name : "", c.series.length > 1 ? `s${k + 1}` : ""];
    });
    showTip(plot, px(x), width, `${c.x.label} ${quantity(x, c.x.unit)}`, rows);
  };
  interact(root, plot, marks,
    (x) => show(nearest(longest.x, xs[0] + (x - box.left) / (box.right - box.left) * (xs[1] - xs[0]))),
    (key) => {
      if (key !== "ArrowLeft" && key !== "ArrowRight") return false;
      show(Math.min(Math.max(at + (key === "ArrowRight" ? 1 : -1), 0), longest.x.length - 1));
      return true;
    });
  return root;
}

// ------------------------------------------------------------------------------------------------ maps
// the part of a polygon [[x, y, z], …] with z above (sign 1) or below (sign -1) a limit
function clip(polygon, limit, sign) {
  const out = [];
  polygon.forEach((b, i) => {
    const a = polygon.at(i - 1);
    const da = sign * (a[2] - limit), db = sign * (b[2] - limit);
    if (da * db < 0) out.push(a.map((v, k) => v + (b[k] - v) * da / (da - db)));
    if (db >= 0) out.push(b);
  });
  return out;
}

const shade = (band, bands) => `b${bands > 1 ? Math.round(band * (SHADES - 1) / (bands - 1)) : 4}`;

function bandPaths(grid, levels, px, py) {
  const paths = Array.from({ length: levels.length + 1 }, () => []);
  const point = (i, j) => [px(grid.x[i][j]), py(grid.y[i][j]), grid.z[i][j]];
  for (let i = 0; i + 1 < grid.z.length; i += 1) {
    for (let j = 0; j + 1 < grid.z[i].length; j += 1) {
      const [a, b, c, d] = [point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)];
      for (const triangle of [[a, b, c], [a, c, d]]) {
        if (triangle.some((p) => p[2] === null)) continue;
        const z = triangle.map((p) => p[2]);
        const lo = Math.min(...z), hi = Math.max(...z);
        for (let k = 0; k <= levels.length; k += 1) {
          if ((k > 0 && hi < levels[k - 1]) || (k < levels.length && lo > levels[k])) continue;
          let part = triangle;
          if (k > 0 && lo < levels[k - 1]) part = clip(part, levels[k - 1], 1);
          if (k < levels.length && hi > levels[k]) part = clip(part, levels[k], -1);
          if (part.length > 2) paths[k].push(`${pathOf(part)}Z`);
        }
      }
    }
  }
  return paths.map((p) => p.join(""));
}

function drawMap(c, plot, width) {
  const over = c.line ? c.line.y.filter((v) => v !== null) : [];
  const xs = range(values(c.grid.x)), ys = range([...values(c.grid.y), ...over]);
  const { root, box, px, py } = frame(width, c.x, c.y, xs, ys);
  const bands = c.levels.length + 1;
  const areas = bandPaths(c.grid, c.levels, px, py).map((d, k) => svg("path", { d, class: `band ${shade(k, bands)}` }));
  root.prepend(...areas);
  if (c.line) {
    const points = c.line.x.map((x, i) => [x, c.line.y[i]]).filter(([, y]) => y !== null).map(([x, y]) => [px(x), py(y)]);
    root.append(svg("path", { d: pathOf(points), class: "line limit" }));
  }
  const marks = svg("g");
  root.append(marks);
  let at = [0, 0];
  const show = (i, j) => {
    at = [i, j];
    const x = c.grid.x[i][j], y = c.grid.y[i][j];
    marks.replaceChildren(svg("circle", { cx: px(x), cy: py(y), r: 5, class: "dot pick" }));
    showTip(plot, px(x), width, c.z.label, [[quantity(c.grid.z[i][j], c.z.unit), "", ""],
      [quantity(x, c.x.unit), c.x.label, ""], [quantity(y, c.y.unit), c.y.label, ""]]);
  };
  interact(root, plot, marks, (mx, my) => {
    if (mx < box.left - 8 || mx > box.right + 8 || my < box.top - 8 || my > box.bottom + 8) return hideTip(plot, marks);
    let best = null, least = 900;  // (at most 30 pixels away)
    c.grid.z.forEach((row, i) => row.forEach((z, j) => {
      if (z === null) return;
      const d = (px(c.grid.x[i][j]) - mx) ** 2 + (py(c.grid.y[i][j]) - my) ** 2;
      if (d < least) { least = d; best = [i, j]; }
    }));
    return best ? show(...best) : hideTip(plot, marks);
  }, (key) => {
    const [di, dj] = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, 0], ArrowDown: [-1, 0] }[key];
    let [i, j] = [at[0] + di, at[1] + dj];
    while (c.grid.z[i]?.[j] === null) { i += di; j += dj; }
    if (c.grid.z[i]?.[j] !== undefined) show(i, j);
    return true;
  });
  return root;
}

function mapKey(c) {
  const bands = c.levels.length + 1;
  const boxes = Array.from({ length: bands }, (_, k) => el("li", {}, el("span", { className: `swatch ${shade(k, bands)}` }),
    k === 0 ? (bands > 1 ? `< ${figure(c.levels[0])}` : "constant") : `≥ ${figure(c.levels[k - 1])}`));
  if (c.line) boxes.push(el("li", {}, el("span", { className: "key limit" }), c.line.name));
  return el("ul", { className: "keys" }, el("li", { textContent: withUnit(c.z) }), ...boxes);
}

// ------------------------------------------------------------------------------------------------ data tables
function dataTable(c) {
  let head, rows;
  if (c.kind === "map") {
    const every = Math.max(1, Math.ceil(c.grid.z.length / 12)), across = Math.max(1, Math.ceil(c.grid.z[0].length / 12));
    head = [c.x, c.y, c.z].map(withUnit);
    rows = [];
    for (let i = 0; i < c.grid.z.length; i += every) {
      for (let j = 0; j < c.grid.z[i].length; j += across) {
        if (c.grid.z[i][j] !== null) rows.push([c.grid.x[i][j], c.grid.y[i][j], c.grid.z[i][j]]);
      }
    }
  } else if (c.series.every((s) => String(s.x) === String(c.series[0].x))) {
    head = [withUnit(c.x), ...c.series.map((s) => (c.series.length > 1 ? `${s.name} [${c.y.unit}]` : withUnit(c.y)))];
    rows = c.series[0].x.map((x, i) => [x, ...c.series.map((s) => s.y[i])]);
  } else {
    head = ["Series", withUnit(c.x), withUnit(c.y)];
    rows = c.series.flatMap((s) => s.x.map((x, i) => [s.name, x, s.y[i]]));
  }
  const cell = (v) => el("td", { textContent: typeof v === "string" ? v : figure(v) });
  return el("table", {}, el("thead", {}, el("tr", {}, ...head.map((t) => el("th", { scope: "col", textContent: t })))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map(cell)))));
}

// ------------------------------------------------------------------------------------------------ a chart
const resized = new ResizeObserver((entries) => {
  for (const { target, contentRect } of entries) target.redraw?.(Math.round(contentRect.width));
});

function makeChart(c) {
  const tip = el("div", { className: "tip", hidden: true });
  const plot = el("div", { className: "plot" }, tip);
  let drawn = 0;
  plot.redraw = (width) => {
    if (width < 120 || width === drawn) return;
    drawn = width;
    plot.querySelector("svg")?.remove();
    tip.hidden = true;
    const root = c.kind === "map" ? drawMap(c, plot, width) : drawLines(c, plot, width);
    root.setAttribute("aria-label", `${c.title}. The arrow keys move through the values.`);
    plot.prepend(root);
  };
  resized.observe(plot);
  const parts = [el("figcaption", {}, el("strong", { textContent: c.title }), c.note ? ` ${c.note}` : ""), plot];
  if (c.kind === "map") parts.push(mapKey(c));
  else if (c.series.length > 1) {
    parts.push(el("ul", { className: "keys" }, ...c.series.map((s, k) => el("li", {},
      el("span", { className: `key s${k + 1}` }), s.name))));
  }
  const data = el("details", {}, el("summary", { textContent: c.kind === "map" ? "Data (a selection of the points)" : "Data" }));
  data.addEventListener("toggle", () => {
    if (data.open && data.children.length === 1) data.append(el("div", { className: "data" }, dataTable(c)));
  });
  return el("figure", { className: "chart" }, ...parts, data);
}
