# English handbook – how the chapters are translated

The German handbook (`docs/handbook/chapters/*.html`) has an English edition in `docs/handbook/chapters_en/` with
the **same file names**. `docs/handbook/build.py` builds both into the Help window (book `handbuch` German, book
`handbook` English); the user switches the language in the Help window. Read `docs/handbook/CONVENTIONS.md` first:
the markup is the same.

## Rules

* Translate the whole text into clear technical English in **British spelling**, the spelling of the program's
  labels and help texts (colour, normalised, modelled, demagnetisation).
  Keep the content complete – no summarising, nothing left out, nothing added.
* Keep **every id** (`id="…"` on headings, figures, table captions, equations) and every `{ref:…}` unchanged: the
  references work in both editions by these ids.
* Keep the markup, the TeX of the math (`<span class="m">`, `<div class="eq">`), code, file names, GUI labels
  (`<b class="ui">…</b>` are the program's English labels already) and the API names unchanged. In math, German
  decimal commas become points (`0{,}5` → `0.5`); `\text{…}` content is translated.
* Words before references: `Kapitel&nbsp;{ref:x}` → `Chapter&nbsp;{ref:x}`, `Abschnitt` → `Section`, `Abbildung` →
  `Figure`, `Tabelle` → `Table`, `Gl.&nbsp;({ref:x})` → `Eq.&nbsp;({ref:x})`, `Anhang` → `Appendix`.
* Box titles: `Hinweis` → `Note`, `Annahmen` / `Annahmen und Grenzen` → `Assumptions` / `Assumptions and limits`.
* Numbers: `1&#8239;000` thousands spacing may stay; decimal commas in the text become points (`0,5` → `0.5`).
* Terms: Betriebspunkt – operating point; Kennfeld – map; Verlustkennfeld – loss map; Wirkungsgradkennfeld –
  efficiency map; Flusskennfeld – flux map; Feldschwächung – field weakening; Strang – phase; Zweig – parallel path;
  Spule – coil; Nut – slot; Zahn – tooth; Joch – yoke; Polpaarzahl – number of pole pairs; Erregerwicklung – field
  winding; Erregerstrom – field current; Blech – lamination (sheet); Stapelfaktor – stacking factor;
  Entmagnetisierung – demagnetisation (keep the program's spelling "demagnetisation"); Lastprofil – load profile;
  Fahrzyklus – drive cycle; Rechenzeit – computing time; Lösung (FEMM) – solution; Lage (Rotorlage) – rotor position;
  Wickelkopf – end winding; Bandage – sleeve; Keil – wedge; Polseparator – pole separator.

## Figures

The figures are shared. A figure whose image contains **German text** gets an English variant
`figures/<name>_en.png`; the English book uses it automatically when it exists (no change of the `src`). Make it
with the figure's script (`docs/handbook/make_figures_*.py`): add a language argument (default German, the existing
image unchanged) and write the `_en` image next to it. Figures from program plots (English labels) need nothing.

## Check

`.venv/Scripts/python.exe docs/handbook/build.py --out <scratch folder>` builds both editions; references to chapters
that are not translated yet are reported missing – only your chapters must be free of errors.
