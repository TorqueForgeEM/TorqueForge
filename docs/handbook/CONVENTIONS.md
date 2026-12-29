# Handbook chapters – how to write them

The handbook (German) is built by `docs/handbook/build.py` into the help of the program (`torqueforge/help`, shown in
the program by the "?" buttons and the Help window). `docs/handbook/book.json` lists the chapters in order.

## A chapter

One file `docs/handbook/chapters/<nnn>_<name>.html`, an HTML fragment (no `<html>`/`<body>`), starting with
`<h1 id="ch-<name>">Title</h1>`. `<h2>` and `<h3>` are its numbered sections, `<h4>` unnumbered. Rendering is Qt rich
text (QTextBrowser): plain HTML 4 – paragraphs, lists, tables, `<b>`, `<i>`, `<code>`; no CSS layout, no JavaScript,
no SVG.

* **Targets** – `id="…"` on a heading (`ch-…` chapters, `sec-…` sections), on a figure div, on a table caption
  (`tab-…`) or on an equation (`eq-…`). Ids must be unique over the whole handbook (`grep -o 'id="[^"]*"'`).
* **References** – `{ref:ID}` becomes the linked number: `Kapitel&nbsp;{ref:ch-eff}`, `Abschnitt&nbsp;{ref:sec-cal}`,
  `Abbildung&nbsp;{ref:fig-ac-methods}`, `Tabelle&nbsp;{ref:tab-ac-settings}`, `Gl.&nbsp;({ref:eq-ac-scale})`.
* **Math (TeX)** – inline `<span class="m">\hat I_s</span>`, display `<div class="eq" id="eq-x">P = \frac32 R I^2</div>`,
  several lines `<div class="eq align">a &amp;= b,\\ c &amp;= d</div>` (`&` is ignored, one line per `\\`). Write `&amp;`
  for `&`, `&lt;` for `<`. Matplotlib mathtext draws it: no `\begin{…}` environments (cases, matrices), no `$` inside
  `\text{}`; `\frac`, `\sqrt{}`, `\sum`, `\int`, `\hat`, `\bm`, `\text{}`, Greek, sub/superscripts are fine.
* **Figures** – PNG in `docs/handbook/figures/`:
  `<div class="figure" id="fig-x"><img src="figures/x.png" width="85%"><p class="caption">What it shows, from which
  model/run.</p></div>`. Numbering is automatic.
* **Tables** – `<p class="tcaption" id="tab-x">Caption</p>` followed by
  `<table class="data" width="100%" cellspacing="0" cellpadding="4"><tr><th>…</th></tr><tr><td>…</td></tr></table>`
  (`<td class="num">` for numbers, right-aligned).
* **Boxes** – `<div class="note"><p class="boxtitle">Hinweis</p><p>…</p></div>`; assumptions/limits:
  `<div class="assume"><p class="boxtitle">Annahmen</p>…</div>`.
* **Code** – `<pre class="code">…</pre>` (escaped HTML).
* **GUI names** – `<b class="ui">Efficiency Map</b>` (the English labels of the program), files
  `<code class="file">femm/efficiency.py</code>`.

## Content rules

* Every statement, formula and number comes from the code (cite the module/function) or from a measured run/report in
  the repository. Say which model underlies a result: FEMM 2D magnetostatic (multistatic), the own FE solver of
  `torqueforge_transient`, an analytical formula, the mechanics FE, …; state assumptions and limits.
* Diagrams that explain a method or show validation are welcome; make them with matplotlib in a script
  `docs/handbook/make_figures_<topic>.py` (white background, 150 dpi, readable font sizes ≥ 9 pt at 85 % width, no
  titles inside the image – the caption says it) and commit the PNG. Use data from the repository (reports, runs);
  never invent numbers.
* German text, the program's English GUI labels as they appear.

## Check

```
.venv/Scripts/python.exe docs/handbook/build.py --out <a scratch folder>
```

prints missing references, formulas it could not draw and missing images. Open the HTML pages of the output in a
browser or look at the generated text to check them.
