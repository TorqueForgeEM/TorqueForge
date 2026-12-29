// Sizes and places boxes in rows, columns, grids, forms and wrapping rows; written from a description of the behaviour, contains no code of Qt.
"use strict";

const LAYOUT_CELL_SIZE_UNLIMITED = 524287; // largest size of a cell or layout
const LAYOUT_WIDGET_SIZE_UNLIMITED = 16777215; // a widget maximum of this size means "no limit"

const { Items, lineUp, cell } = (() => {
  const UNLIMITED = LAYOUT_CELL_SIZE_UNLIMITED;
  const MAY_GROW = 1, WANTS_ROOM = 2, MAY_SHRINK = 4, IGNORE_HINT = 13; // size policy bits and the one special value
  const ALIGN_H = 0x1f, RIGHT = 2, CENTRE_H = 4;
  const ALIGN_V = 0x1e0, BOTTOM = 0x40, CENTRE_V = 0x80;
  const NO_MARGINS = [0, 0, 0, 0];
  const HEIGHTS_KEPT = 64; // widths remembered per layout
  const LABEL_STRETCH = 1.75; // a form label gets at most this multiple of its preferred height

  // ---------------------------------------------------------------- one line of cells

  function cell(st = 0, min = 0) {
    return { st, hint: min, min, max: UNLIMITED, exp: false, empty: true, space: 0, pos: 0, size: 0 };
  }

  // Working memory of lineUp, shared by all calls (lineUp never calls itself).
  let exact, floor, ceiling, base, rate, member, kinks;
  let capacity = 0;

  function reserve(n) {
    if (n <= capacity) return;
    capacity = Math.max(32, 2 * n);
    [exact, floor, ceiling, base, rate] = Array.from({ length: 5 }, () => new Float64Array(capacity));
    member = new Int32Array(capacity);
    kinks = new Float64Array(2 * capacity);
  }

  const sizeAtLevel = (k, level) => Math.min(ceiling[k], Math.max(floor[k], base[k] + rate[k] * level));

  function totalAtLevel(count, level) {
    let total = 0;
    for (let k = 0; k < count; k++) total += sizeAtLevel(k, level);
    return total;
  }

  // Every member k has the size base + rate * level, held between floor and ceiling. The total rises with the level and is straight
  // between the kinks (where a member meets a bound), so the level that gives `target` lies on the segment found by bisection.
  function findLevel(count, target) {
    for (let k = 0; k < count; k++) {
      kinks[2 * k] = (floor[k] - base[k]) / rate[k];
      kinks[2 * k + 1] = (ceiling[k] - base[k]) / rate[k];
    }
    const sorted = kinks.subarray(0, 2 * count).sort();
    let below = 0, above = sorted.length - 1;
    while (above - below > 1) {
      const middle = (below + above) >> 1;
      if (totalAtLevel(count, sorted[middle]) < target) below = middle;
      else above = middle;
    }
    const low = totalAtLevel(count, sorted[below]);
    const high = totalAtLevel(count, sorted[above]);
    if (high <= low) return sorted[above];
    return sorted[below] + (sorted[above] - sorted[below]) * (target - low) / (high - low);
  }

  function setMember(k, index, from, to, start, slope) {
    member[k] = index;
    floor[k] = from;
    ceiling[k] = to;
    base[k] = start;
    rate[k] = slope;
  }

  function fillMembers(count, target) {
    const level = findLevel(count, target);
    for (let k = 0; k < count; k++) exact[member[k]] = sizeAtLevel(k, level);
  }

  const wantedSize = c => (c.st > 0 ? c.min : Math.max(c.min, c.hint));
  const isPlainEmpty = c => c.empty && !c.exp && !(c.st > 0);

  // Who may grow, in order of preference. The last group is everybody (see growCells for plain empty cells).
  const GROWS_FIRST = [c => c.st > 0, c => c.exp, () => true];

  // Shares out room beyond the wanted sizes, group after group; returns the room that nobody can take.
  function growCells(cells, from, n, room) {
    let onlyPlainEmpty = true;
    let used = 0;
    for (let i = 0; i < n; i++) {
      used += exact[i];
      if (!isPlainEmpty(cells[from + i])) onlyPlainEmpty = false;
    }
    for (let group = 0; group < GROWS_FIRST.length && used < room; group++) {
      let count = 0, now = 0, most = 0;
      for (let i = 0; i < n; i++) {
        const c = cells[from + i];
        if (!GROWS_FIRST[group](c) || (isPlainEmpty(c) && !onlyPlainEmpty)) continue;
        const top = Math.max(exact[i], c.max);
        if (top === exact[i]) continue;
        setMember(count++, i, exact[i], top, 0, group === 0 ? c.st : 1);
        now += exact[i];
        most += top;
      }
      if (!count) continue;
      const target = Math.min(most, room - used + now);
      if (target === most) for (let k = 0; k < count; k++) exact[member[k]] = ceiling[k];
      else fillMembers(count, target);
      used += target - now;
    }
    return room - used;
  }

  // Turns the exact sizes into whole numbers. The rounding error is carried along, so the total stays right; whole sizes are kept.
  function writeWholeSizes(cells, from, n) {
    let carry = 0;
    for (let i = 0; i < n; i++) {
      let size = exact[i];
      if (!Number.isInteger(size)) {
        const due = size + carry;
        size = Math.max(0, Math.floor(due + 0.500001));
        carry = due - size;
      }
      cells[from + i].size = size;
    }
  }

  // Gives n cells from index `from` a size and a position inside the interval that starts at `pos` and is `space` long.
  function lineUp(cells, pos, space, from = 0, n = cells.length - from) {
    if (n <= 0) return;
    reserve(n);
    let gaps = 0, joints = 0, lastFilled = -1, sumMin = 0, sumWanted = 0;
    for (let i = 0; i < n; i++) {
      const c = cells[from + i];
      sumMin += c.min;
      sumWanted += exact[i] = wantedSize(c);
      if (c.empty) continue;
      if (lastFilled >= 0) {
        gaps += cells[from + lastFilled].space;
        joints++;
      }
      lastFilled = i;
    }

    const room = Math.max(0, space - gaps);
    let nobodys = 0;
    if (room < sumMin) { // one common upper limit on the minima
      for (let i = 0; i < n; i++) setMember(i, i, 0, cells[from + i].min, 0, 1);
      fillMembers(n, room);
    } else if (room < sumWanted) { // everybody gives up the same amount, but keeps the minimum
      for (let i = 0; i < n; i++) setMember(i, i, cells[from + i].min, exact[i], exact[i], 1);
      fillMembers(n, room);
    } else if (room > sumWanted) {
      nobodys = growCells(cells, from, n, room);
    }
    writeWholeSizes(cells, from, n);

    const share = Math.floor(nobodys / (joints + 2)); // before, after and in every gap
    let at = pos + share;
    for (let i = 0; i < n; i++) {
      const c = cells[from + i];
      c.pos = at;
      at += c.size;
      if (!c.empty && i < lastFilled) at += c.space + share;
    }
  }

  // Sum of one property ("hint", "min" or "max") along a line, with the gaps between non-empty cells.
  function sumAlong(cells, key, from = 0, n = cells.length - from) {
    let total = 0, waitingGap = 0;
    for (let i = from; i < from + n; i++) {
      const c = cells[i];
      total += c[key];
      if (c.empty) continue;
      total += waitingGap;
      waitingGap = c.space;
    }
    // The gap after the last non-empty cell is still waiting and does not count.
    return total;
  }

  // ---------------------------------------------------------------- limits of items that share one size

  // Items are ranked: wanting extra room beats being visible beats being empty. Only the highest rank present sets the limit.
  const RANK_NONE = -1, RANK_EMPTY = 0, RANK_FILLED = 1, RANK_WANTS = 2;

  const newShared = () => ({ hint: 0, min: 0, max: UNLIMITED, rank: RANK_NONE, empty: true });

  function shareSize(shared, hint, min, max, wants, empty) {
    const rank = wants ? RANK_WANTS : empty ? RANK_EMPTY : RANK_FILLED;
    if (rank > shared.rank) {
      shared.rank = rank;
      shared.max = max;
    } else if (rank === shared.rank) {
      shared.max = rank === RANK_WANTS ? Math.max(shared.max, max) : Math.min(shared.max, max);
    }
    shared.hint = Math.max(shared.hint, hint);
    shared.min = Math.max(shared.min, min);
    if (!empty) shared.empty = false;
  }

  // ---------------------------------------------------------------- helpers for items and layouts

  const isWidget = item => item.w !== undefined;
  const isNested = item => item.l !== undefined;
  const wants = (info, axis) => (info.exp & (1 << axis)) !== 0;
  const expBits = (horizontal, vertical) => (horizontal ? 1 : 0) | (vertical ? 2 : 0);
  const marginsOf = L => L.m || NO_MARGINS;
  const gapOf = (L, axis) => (Array.isArray(L.sp) ? L.sp[axis] : L.sp) || 0;

  function eachItem(L, visit) {
    for (const entry of L.i) {
      if (L.t !== "f") visit(entry);
      else {
        if (entry[0]) visit(entry[0]);
        if (entry[1]) visit(entry[1]);
      }
    }
  }

  // Limits of a widget on one axis: [hint, min, max, lower bound, upper bound].
  function widgetAxis(axis, hint, least, settings, extraLower) {
    const policy = settings.po[axis];
    const given = settings.sz[2 + axis];
    const upper = given < 0 ? LAYOUT_WIDGET_SIZE_UNLIMITED : given;
    const lower = Math.max(0, settings.sz[axis], extraLower || 0);
    const natural = Math.max(0, hint, least);
    const ignored = policy === IGNORE_HINT;
    const wanted = ignored ? lower : Math.max(lower, Math.min(upper, natural));

    let min = lower;
    if (lower === 0 && !ignored) min = policy & MAY_SHRINK ? Math.max(0, least) : natural;

    let max = wanted;
    if (upper < LAYOUT_WIDGET_SIZE_UNLIMITED) max = Math.min(UNLIMITED, upper);
    else if (policy & MAY_GROW) max = UNLIMITED;
    return [wanted, Math.min(min, upper), max, lower, upper];
  }

  // The same limits, except that an aligned item leaves the rest of its area free: no maximum and no wish for room on that axis.
  function relaxAligned(info, align) {
    const freeH = (align & ALIGN_H) !== 0, freeV = (align & ALIGN_V) !== 0;
    if (!freeH && !freeV) return info;
    return {
      ...info,
      max: [freeH ? UNLIMITED : info.max[0], freeV ? UNLIMITED : info.max[1]],
      exp: info.exp & ~expBits(freeH, freeV),
    };
  }

  function spacerInfo(item, dir) {
    if (item.fix !== undefined) {
      const along = [dir !== "v", dir !== "h"];
      const size = along.map(yes => (yes ? item.fix : 0));
      return { hint: size, min: size, max: along.map(yes => (yes ? item.fix : UNLIMITED)), exp: 0, empty: true, hfw: false };
    }
    // In a grid `p` is the position, so the policy is missing: the size is then a minimum that does not ask for more.
    const policy = item.p && item.p.length === 2 ? item.p : [MAY_GROW, MAY_GROW];
    const isStretch = item.sp[0] === 0 && item.sp[1] === 0 && policy[0] === 7 && policy[1] === 7;
    let exp = expBits(policy[0] & WANTS_ROOM, policy[1] & WANTS_ROOM);
    if (isStretch && dir) exp &= dir === "h" ? 1 : 2; // a stretch acts only along the line
    return {
      hint: item.sp,
      min: item.sp.map((size, axis) => (policy[axis] & MAY_SHRINK ? 0 : size)),
      max: item.sp.map((size, axis) => (policy[axis] & MAY_GROW ? UNLIMITED : size)),
      exp, empty: true, hfw: false,
    };
  }

  // Each kind of layout has the same three functions, all working inside the margins:
  //   measure(items, L)                      -> { hint, min, max, exp, empty, hfw, ...own data }
  //   height(items, L, g, w)                 -> height for the width w (called only if the layout has height-for-width)
  //   arrange(items, L, g, x, y, w, h, out)  -> places the content

  // ---------------------------------------------------------------- rows and columns

  const rowOrColumn = {
    measure(items, L) {
      const axis = L.t === "h" ? 0 : 1, across = 1 - axis;
      const shared = newShared();
      const infos = [], cells = [];
      let exp = false, hfw = false;
      for (const item of L.i) {
        const info = items.info(item, L.t);
        const c = cell(items.stretch(item, axis), info.min[axis]);
        c.hint = info.hint[axis];
        c.max = info.max[axis];
        c.exp = c.st > 0 || wants(info, axis);
        c.empty = info.empty;
        c.space = gapOf(L, axis);
        shareSize(shared, info.hint[across], info.min[across], info.max[across], wants(info, across), info.empty);
        exp = exp || c.exp;
        hfw = hfw || info.hfw;
        infos.push(info);
        cells.push(c);
      }
      const both = (along, other) => (axis === 0 ? [along, other] : [other, along]);
      return {
        hint: both(sumAlong(cells, "hint"), shared.hint),
        min: both(sumAlong(cells, "min"), shared.min),
        max: both(cells.length ? sumAlong(cells, "max") : UNLIMITED, shared.max),
        exp: expBits(...both(exp, shared.rank === RANK_WANTS)),
        empty: shared.empty, hfw, infos, cells,
      };
    },

    height(items, L, g, w) {
      if (L.t === "v") {
        rowOrColumn.askHeights(items, L, g, w);
        return sumAlong(g.cells, "hint");
      }
      lineUp(g.cells, 0, w);
      let tallest = 0;
      for (let i = 0; i < L.i.length; i++) {
        tallest = Math.max(tallest, items.heightOf(L.i[i], g.infos[i], Math.min(g.cells[i].size, g.infos[i].max[0])));
      }
      return tallest;
    },

    // In a column the items with height-for-width ask for exactly the height that belongs to the width.
    askHeights(items, L, g, w) {
      for (let i = 0; i < L.i.length; i++) {
        const info = g.infos[i];
        if (info.hfw) g.cells[i].hint = g.cells[i].min = items.heightOf(L.i[i], info, Math.min(w, info.max[0]));
      }
    },

    arrange(items, L, g, x, y, w, h, out) {
      const { cells, infos } = g;
      const isRow = L.t === "h";
      if (!isRow && g.hfw) rowOrColumn.askHeights(items, L, g, w);
      lineUp(cells, isRow ? x : y, isRow ? w : h);
      for (let i = 0; i < cells.length; i++) {
        if (isRow) items.place(L.i[i], infos[i], cells[i].pos, y, cells[i].size, h, out);
        else items.place(L.i[i], infos[i], x, cells[i].pos, w, cells[i].size, out);
      }
    },
  };

  // ---------------------------------------------------------------- grid

  const lastIndex = table => Object.keys(table || {}).reduce((last, key) => Math.max(last, Number(key)), -1);

  // Enlarges the lines from `first` on until together they have room for an item that covers `span` of them.
  function widenFor(lines, first, span, key, need) {
    if (sumAlong(lines, key, first, span) >= need) return;
    lineUp(lines, 0, need, first, span);
    if (sumAlong(lines, "size", first, span) < need) { // the maxima forbid it: share out without them, they are raised below
      const covered = lines.slice(first, first + span);
      const limits = covered.map(line => line.max);
      for (const line of covered) line.max = UNLIMITED;
      lineUp(lines, 0, need, first, span);
      covered.forEach((line, i) => { line.max = limits[i]; });
    }
    for (let i = first; i < first + span; i++) {
      const line = lines[i];
      line[key] = Math.max(line[key], line.size);
      line.hint = Math.max(line.hint, line.min);
      line.max = Math.max(line.max, line.hint);
    }
  }

  const grid = {
    measure(items, L) {
      const spots = L.i.map(({ p = [0, 0] }) => ({
        first: [p[1], p[0]], // column, row
        span: [Math.max(1, p[3] || 1), Math.max(1, p[2] || 1)],
      }));
      const makeLines = axis => {
        const tables = axis === 0 ? [L.cs, L.cm] : [L.rs, L.rm];
        let count = 1 + Math.max(...tables.map(lastIndex));
        for (const { first, span } of spots) count = Math.max(count, first[axis] + span[axis]);
        return Array.from({ length: count }, () => ({ ...cell(), rank: RANK_NONE, touched: false }));
      };
      const infos = L.i.map(item => items.info(item));
      const g = { infos, spots, cols: makeLines(0), rows: makeLines(1), settledFor: -1 };
      grid.measureLines(items, L, g, 0, false);
      grid.measureLines(items, L, g, 1, false);
      const pair = make => [make(g.cols), make(g.rows)];
      return Object.assign(g, {
        hint: pair(lines => sumAlong(lines, "hint")),
        min: pair(lines => sumAlong(lines, "min")),
        max: pair(lines => (L.i.length ? sumAlong(lines, "max") : UNLIMITED)),
        exp: expBits(...pair(lines => lines.some(line => line.exp))),
        empty: infos.every(info => info.empty),
        hfw: infos.some(info => info.hfw),
      });
    },

    // Collects the limits of all columns (axis 0) or rows (axis 1). With `forWidth` the columns have their final sizes and items with
    // height-for-width take the height that belongs to their column area.
    measureLines(items, L, g, axis, forWidth) {
      const lines = axis === 0 ? g.cols : g.rows;
      const minima = (axis === 0 ? L.cm : L.rm) || {}, factors = (axis === 0 ? L.cs : L.rs) || {};
      lines.forEach((line, i) => {
        Object.assign(line, newShared());
        line.touched = false;
        line.hint = line.min = minima[i] || 0;
        line.st = 0;
        line.space = gapOf(L, axis);
      });

      const spanning = [];
      for (let k = 0; k < L.i.length; k++) {
        const info = g.infos[k], first = g.spots[k].first[axis], span = g.spots[k].span[axis];
        let hint = info.hint[axis], min = info.min[axis];
        if (forWidth && info.hfw) hint = min = items.heightOf(L.i[k], info, Math.min(grid.areaSize(g, k, 0), info.max[0]));
        for (let i = first; i < first + span; i++) lines[i].touched = true;
        if (span === 1) {
          shareSize(lines[first], hint, min, info.max[axis], wants(info, axis), info.empty);
          lines[first].st = Math.max(lines[first].st, items.stretch(L.i[k], axis));
        } else {
          if (!info.empty) for (let i = first; i < first + span; i++) lines[i].empty = false;
          spanning.push({ first, span, hint, min });
        }
      }

      lines.forEach((line, i) => {
        if (factors[i] > 0) line.st = factors[i];
        line.exp = line.st > 0 || line.rank === RANK_WANTS;
        if (!line.touched && !(line.st > 0)) line.max = line.min;
        line.hint = Math.max(line.hint, line.min);
        line.max = Math.max(line.max, line.hint);
      });
      for (const { first, span, hint, min } of spanning) {
        widenFor(lines, first, span, "min", min);
        widenFor(lines, first, span, "hint", Math.max(hint, min));
      }
    },

    areaSize(g, k, axis) {
      const lines = axis === 0 ? g.cols : g.rows, { first, span } = g.spots[k];
      const last = lines[first[axis] + span[axis] - 1];
      return last.pos + last.size - lines[first[axis]].pos;
    },

    // Columns are kept relative to the left edge, so that a second call with the same width has nothing to do.
    settle(items, L, g, w) {
      if (g.settledFor === w) return;
      lineUp(g.cols, 0, w);
      if (g.hfw) grid.measureLines(items, L, g, 1, true);
      g.settledFor = w;
    },

    height(items, L, g, w) {
      grid.settle(items, L, g, w);
      return sumAlong(g.rows, "hint");
    },

    arrange(items, L, g, x, y, w, h, out) {
      grid.settle(items, L, g, w);
      lineUp(g.rows, y, h);
      for (let k = 0; k < L.i.length; k++) {
        const { first } = g.spots[k];
        const width = grid.areaSize(g, k, 0), height = grid.areaSize(g, k, 1);
        items.place(L.i[k], g.infos[k], x + g.cols[first[0]].pos, g.rows[first[1]].pos, width, height, out);
      }
    },
  };

  // ---------------------------------------------------------------- form

  const WRAP_NEVER = 0, WRAP_ALWAYS = 2;

  const form = {
    measure(items, L) {
      const side = item => (item ? { item, info: items.info(item), st: items.stretch(item, 1) } : null);
      const rows = [];
      for (const [label, field, span] of L.i) {
        if (!label && !field) continue;
        // A spanning row with one item only treats it as a field over the full width.
        const [left, right] = span && !field ? [null, side(label)] : [side(label), side(field)];
        rows.push({ left, right, beside: Boolean(left && right && !span) });
      }
      const g = { rows, wrap: L.wrap || WRAP_NEVER, gap: gapOf(L, 0), lineGap: gapOf(L, 1), settledFor: -1, lines: null };

      let labels = 0, fieldHint = 0, fieldMin = 0, wideHint = 0, wideMin = 0, widestMin = 0, anyBeside = false;
      let hfw = g.wrap !== WRAP_NEVER, empty = true;
      for (const { left, right, beside } of rows) {
        for (const part of [left, right]) {
          if (!part) continue;
          const { info } = part;
          hfw = hfw || info.hfw;
          empty = empty && info.empty;
          widestMin = Math.max(widestMin, info.min[0]);
          if (beside && g.wrap !== WRAP_ALWAYS) continue;
          wideHint = Math.max(wideHint, info.hint[0]);
          wideMin = Math.max(wideMin, info.min[0]);
        }
        if (!beside || g.wrap === WRAP_ALWAYS) continue;
        anyBeside = true;
        labels = Math.max(labels, left.info.hint[0]);
        fieldHint = Math.max(fieldHint, right.info.hint[0]);
        fieldMin = Math.max(fieldMin, right.info.min[0]);
      }
      const start = anyBeside ? labels + g.gap : 0;
      g.labels = labels;
      const hintWidth = Math.max(start + fieldHint, wideHint);
      const minWidth = g.wrap === WRAP_NEVER ? Math.max(start + fieldMin, wideMin) : widestMin;

      const lines = form.linesFor(items, g, hintWidth, false);
      return Object.assign(g, {
        hint: [hintWidth, sumAlong(lines, "hint")],
        min: [minWidth, sumAlong(lines, "min")],
        max: [UNLIMITED, UNLIMITED],
        exp: expBits(true, lines.some(line => line.exp)),
        empty, hfw,
      });
    },

    // The label column: the widest label, or with wrapping the widest one that still has room for its field beside it.
    labelColumn(g, w) {
      if (g.wrap === WRAP_NEVER) return g.labels;
      let widest = 0;
      if (g.wrap === WRAP_ALWAYS) return widest;
      for (const { left, right, beside } of g.rows) {
        if (beside && left.info.hint[0] + g.gap + right.info.min[0] <= w) widest = Math.max(widest, left.info.hint[0]);
      }
      return widest;
    },

    // The lines of the form for a width: a row that wraps gives two. `forWidth` false: preferred heights instead of height-for-width.
    linesFor(items, g, w, forWidth) {
      const column = form.labelColumn(g, w), start = column + g.gap;
      const lines = [];
      for (const { left, right, beside } of g.rows) {
        const wraps = g.wrap === WRAP_ALWAYS || (g.wrap !== WRAP_NEVER
          && beside && (left.info.hint[0] > column || start + right.info.min[0] > w));
        if (beside && !wraps) lines.push(form.makeLine(items, g, left, column, right, start, Math.max(0, w - start), forWidth));
        else {
          if (left) lines.push(form.makeLine(items, g, left, w, null, 0, 0, forWidth));
          if (right) lines.push(form.makeLine(items, g, null, 0, right, 0, w, forWidth));
        }
      }
      return lines;
    },

    makeLine(items, g, label, labelRoom, field, fieldX, fieldRoom, forWidth) {
      const shared = newShared();
      const line = Object.assign(cell(), { label, labelWidth: 0, labelHeight: 0, field, fieldX, fieldWidth: 0 });
      const add = (part, width) => {
        const { item, info, st } = part;
        const exactHeight = forWidth && info.hfw;
        const hint = exactHeight ? items.heightOf(item, info, width) : info.hint[1];
        shareSize(shared, hint, exactHeight ? hint : info.min[1], info.max[1], st > 0 || wants(info, 1), info.empty);
        line.st = Math.max(line.st, st);
        return hint;
      };
      if (label) {
        line.labelWidth = Math.min(labelRoom, label.info.hint[0]);
        line.labelHeight = add(label, line.labelWidth);
      }
      if (field) {
        const fixedWidth = isWidget(field.item) && !items.mayGrowWide(field.item);
        line.fieldWidth = fixedWidth ? Math.min(fieldRoom, field.info.hint[0]) : fieldRoom;
        add(field, Math.min(line.fieldWidth, field.info.max[0]));
      }
      line.min = shared.min;
      line.hint = Math.max(shared.hint, shared.min);
      line.exp = shared.rank === RANK_WANTS;
      line.max = line.exp ? Math.max(shared.max, line.hint) : line.hint; // other lines never get more than they ask for
      line.empty = false; // every line of a form has its gap
      line.space = g.lineGap;
      return line;
    },

    settle(items, g, w) {
      if (g.settledFor !== w) g.lines = form.linesFor(items, g, w, true);
      g.settledFor = w;
      return g.lines;
    },

    height(items, L, g, w) {
      return sumAlong(form.settle(items, g, w), "hint");
    },

    arrange(items, L, g, x, y, w, h, out) {
      const lines = form.settle(items, g, w);
      lineUp(lines, y, Math.min(h, sumAlong(lines, "max"))); // what the lines cannot take stays empty at the bottom
      for (const line of lines) {
        const { label, field } = line;
        if (label) {
          const most = wants(label.info, 1) ? line.size : Math.floor(LABEL_STRETCH * line.labelHeight);
          items.place(label.item, label.info, x, line.pos, line.labelWidth, Math.min(line.size, most), out);
        }
        if (field) items.place(field.item, field.info, x + line.fieldX, line.pos, line.fieldWidth, line.size, out);
      }
    },
  };

  // ---------------------------------------------------------------- wrapping row

  const flow = {
    measure(items, L) {
      const g = { infos: L.i.map(item => items.info(item, "h")), settledFor: -1, boxes: L.i.map(() => ({ x: 0, y: 0, w: 0, h: 0 })), total: 0 };
      const shared = newShared();
      let width = 0, filled = 0;
      for (const info of g.infos) {
        shareSize(shared, info.hint[1], info.min[1], UNLIMITED, false, info.empty);
        width += info.hint[0];
        if (!info.empty) filled++;
      }
      return Object.assign(g, {
        hint: [width + Math.max(0, filled - 1) * gapOf(L, 0), shared.hint],
        min: [g.infos.reduce((most, info) => Math.max(most, info.min[0]), 0), shared.min],
        max: [UNLIMITED, UNLIMITED],
        exp: 0, empty: shared.empty, hfw: true,
      });
    },

    // Finds the boxes of all items relative to the top left corner. Empty items bring no gap.
    settle(items, L, g, w) {
      if (g.settledFor === w) return;
      g.settledFor = w;
      const gapH = gapOf(L, 0), gapV = gapOf(L, 1);
      let rowStart = 0, right = 0, tallest = 0, top = 0, filled = false;
      const closeRow = end => {
        let shift = 0;
        for (let i = rowStart; i < end; i++) {
          const box = g.boxes[i];
          if (L.i[i].r) shift = Math.max(0, w - right); // from here on the row stands at the right end
          box.x += shift;
          box.y = top + Math.floor((tallest - box.h) / 2);
        }
      };
      for (let i = 0; i < L.i.length; i++) {
        const info = g.infos[i], box = g.boxes[i];
        box.w = Math.min(info.hint[0], w);
        box.h = items.heightOf(L.i[i], info, box.w);
        let gap = filled && !info.empty ? gapH : 0;
        if (i > rowStart && right + gap + box.w > w) {
          closeRow(i);
          top += tallest + gapV;
          rowStart = i;
          right = tallest = gap = 0;
          filled = false;
        }
        box.x = right + gap;
        right = box.x + box.w;
        tallest = Math.max(tallest, box.h);
        filled = filled || !info.empty;
      }
      closeRow(L.i.length);
      g.total = top + tallest;
    },

    height(items, L, g, w) {
      flow.settle(items, L, g, w);
      return g.total;
    },

    arrange(items, L, g, x, y, w, h, out) {
      flow.settle(items, L, g, w);
      L.i.forEach((item, i) => {
        const box = g.boxes[i];
        if (isWidget(item)) out(item.w, x + box.x, y + box.y, box.w, box.h);
        else if (isNested(item)) items.lay(item.l, x + box.x, y + box.y, box.w, box.h, out);
      });
    },
  };

  const KINDS = { h: rowOrColumn, v: rowOrColumn, g: grid, f: form, flow };

  // ---------------------------------------------------------------- the class for the page

  class Items {
    constructor(widget) {
      this.widget = widget;
    }

    // Size limits of one item; `dir` is the direction of the line it stands in ("h", "v" or nothing in grids and forms).
    info(item, dir) {
      if (isNested(item)) return relaxAligned(this.geom(item.l), item.a || 0);
      if (!isWidget(item)) return spacerInfo(item, dir);
      const widget = this.widget(item.w);
      const hint = widget.hint(), least = widget.min();
      const across = widgetAxis(0, hint[0], least[0], widget.s, widget.mw);
      const down = widgetAxis(1, hint[1], least[1], widget.s, widget.mh);
      return relaxAligned({
        hint: [across[0], down[0]], min: [across[1], down[1]], max: [across[2], down[2]],
        exp: widget.exp(), empty: false, hfw: Boolean(widget.hasHfw()),
        lowest: down[3], highest: down[4], // bounds of the height for a width
      }, item.a || 0);
    }

    stretch(item, axis) {
      return item.s || (isWidget(item) && this.widget(item.w).s.po[2 + axis]) || 0;
    }

    mayGrowWide(item) {
      return (this.widget(item.w).s.po[0] & MAY_GROW) !== 0;
    }

    // Size limits of a layout with its margins, kept in L.g until forget().
    geom(L) {
      if (L.g) return L.g;
      const g = KINDS[L.t].measure(this, L);
      const [left, top, right, bottom] = marginsOf(L);
      const margin = [left + right, top + bottom];
      for (const axis of [0, 1]) {
        g.hint[axis] += margin[axis];
        g.min[axis] += margin[axis];
        g.max[axis] = Math.min(UNLIMITED, Math.max(g.min[axis], g.max[axis] + margin[axis]));
      }
      g.heights = new Map();
      L.g = g;
      return g;
    }

    forget(L) {
      delete L.g;
      eachItem(L, item => { if (isNested(item)) this.forget(item.l); });
    }

    each(L, f) {
      eachItem(L, item => {
        if (isWidget(item)) f(item.w);
        else if (isNested(item)) this.each(item.l, f);
      });
    }

    // Total height of a layout for a total width.
    hfw(L, w) {
      const g = this.geom(L);
      if (!g.hfw) return g.hint[1];
      let height = g.heights.get(w);
      if (height === undefined) {
        const [left, top, right, bottom] = marginsOf(L);
        height = KINDS[L.t].height(this, L, g, Math.max(0, w - left - right)) + top + bottom;
        if (g.heights.size >= HEIGHTS_KEPT) g.heights.clear();
        g.heights.set(w, height);
      }
      return height;
    }

    // Height of one item for a width; items without height-for-width keep their hint.
    heightOf(item, info, w) {
      if (!info.hfw) return info.hint[1];
      if (isNested(item)) return this.hfw(item.l, w);
      const height = Math.ceil(this.widget(item.w).hfw(w));
      return height < 0 ? info.hint[1] : Math.max(info.lowest, Math.min(info.highest, height));
    }

    lay(L, x, y, w, h, out) {
      const g = this.geom(L);
      const [left, top, right, bottom] = marginsOf(L);
      KINDS[L.t].arrange(this, L, g, x + left, y + top, Math.max(0, w - left - right), Math.max(0, h - top - bottom), out);
    }

    // Places one item in its area. Aligned: at most the hint, moved to that side. Otherwise as large as allowed, left and centred vertically.
    place(item, info, x, y, w, h, out) {
      const nested = isNested(item);
      if (!nested && !isWidget(item)) return;
      const alignH = (item.a || 0) & ALIGN_H, alignV = (item.a || 0) & ALIGN_V;

      let width = w;
      if (alignH) width = Math.min(w, info.hint[0]);
      else if (!nested) width = Math.min(w, info.max[0]);

      let height = h;
      if (alignV) height = Math.min(h, this.heightOf(item, info, width));
      else if (!nested && h > info.max[1]) {
        // The hint sets the maximum of a widget that may not grow, but wrapped text may need more than the hint.
        height = Math.min(h, info.hfw ? Math.max(info.max[1], this.heightOf(item, info, width)) : info.max[1]);
      }

      if (alignH & RIGHT) x += w - width;
      else if (alignH & CENTRE_H) x += Math.floor((w - width) / 2);
      if (alignV & BOTTOM) y += h - height;
      else if (!alignV || alignV & CENTRE_V) y += Math.floor((h - height) / 2);

      if (nested) this.lay(item.l, x, y, width, height, out);
      else out(item.w, x, y, width, height);
    }
  }

  return { Items, lineUp, cell };
})();

if (typeof module !== "undefined") module.exports = { Items, lineUp, cell };
