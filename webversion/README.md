# TorqueForge in the browser

The browser version of TorqueForge: the program runs as Python in WebAssembly (Pyodide), the 2D field solver is the
C++ code in `native/`, compiled to WebAssembly. Everything is computed in the user's browser; nothing is sent to a server.

The browser version has only the built-in 2D field solver. FEMM is not included, so its texts leave out the FEMM option;
projects that were saved with FEMM as the solver are computed with the built-in one.

## Pages

| Page | Content |
|---|---|
| `app.html` | Full version: the window of the desktop program (same code), all machine classes, 3D views |
| `mini.html` | Small version for radial-flux machines; layouts `?look=canvas`, `?look=tap`, `?look=sheet` |
| `ui.html` | Plain web interface for radial-flux machines, the basis of `mini.html` |
| `index.html` | Minimal test page: one calculation, with times and memory |

Not available in the browser: 3D field solutions with NGSolve (all calculations of the transverse-flux machines, 3D and
hybrid models of the axial-flux machines), STEP export and starting MATLAB. The program says so where it applies; the
project can be saved and computed on the desktop.

## Build

Needed in this folder, not in the repository: Pyodide in `web/pyodide/` (version in `VERSIONS.txt`), the Emscripten SDK in
`tools/emsdk/` and a Python environment with `ezdxf` in `tools/venv/`. `. ./env.sh` sets the paths.

1. `bash link_own.sh` compiles `../native` to `web/tfcore.js` and `web/tfcore.wasm` (only after a change of `native/`).
2. `python pack.py [commit]` packs the **committed** state of the program (default `HEAD`):
   - `web/torqueforge.zip` (the program), `web/qtweb.zip` (the window layer), `web/ezdxf.zip` (loaded with the first DXF
     file) and `web/later/` (help figures and data sheets, loaded when they are opened);
   - the texts go through `web_texts.py`; figures in `figures/` replace those of the help. `pack.py` stops if a text still
     names FEMM: add a rule to `web_texts.py`;
   - `patch_pyodide.py` corrects addresses in Pyodide for more than 2 GB of memory.

## Serve

`python serve.py [port]` serves `web/` on http://127.0.0.1:8791 (this computer only). Any other web server must send the
headers `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`: the workers share
memory (`SharedArrayBuffer`).

## Structure

| Path | Content |
|---|---|
| `qtweb/PySide6/` | Stand-in for PySide6: `torqueforge/gui` and `torqueforge3d/gui.py` run on it unchanged. Its internal names begin with `_q_` |
| `qtweb/app_window.py` | What the page needs beside the window code: calculation in a worker, files as downloads, saving in the browser |
| `web/app.js`, `app_worker.js`, `app_start.py` | Start of the full version, its workers and the number of field solvers (`WORKERS`, at most 8) |
| `web/qt.js`, `qt_gl.js`, `qt.css` | Display of the window as HTML and WebGL; the look comes from the program's style sheet (`qtweb/PySide6/qss.py`) |
| `web/qt_layout.js` | Layout of rows, grids and forms, written from a description of the behaviour |
| `web/solver_worker.js`, `tfcore_box.js`, `own_shim.py` | The field solver in its workers and its calls from Python |
| `web/solver_shim.py` | Several field solutions at the same time without threads |
| `web/speed.py` | Faster versions of some functions of the program with the same results |
| `web/ui*`, `web/mini*` | The pages `ui.html` and `mini.html`; `ui_backend.py` calls `torqueforge.web.service` |
| `shim/` | Comparison of a browser run with the desktop, download of Pyodide packages |

Some files replace functions of the program at run time and must follow changes of them:

| Program | Browser version |
|---|---|
| `FemmStudy._run`, `_Instance.solve` | `solver_shim.install_parallel` |
| `slices.FemmPool.run`, `_solve_slice` (axial flux) | `solver_shim.install_slices` |
| `OwnSession.mi_analyze`, functions of the native library | `own_shim.py` |
| parameters of the functions replaced in `speed.py` | `speed.py` (`tests/test_demag.py` of the program compares the short circuit) |

## Tests

Run in this folder after `. ./env.sh`; results go to `out/`. The desktop side needs the Python environment of the program.

| Command | Checks |
|---|---|
| `node tests/own_wasm.mjs <type>`, `python tests/own_case.py <type>` | field solver, browser and desktop |
| `node tests/own_run.mjs <type> <analyses>` | a whole run |
| `node tests/own_slices.mjs`, `python tests/own_slices.py` | 2.5D slices of an axial-flux machine |
| `python tests/make_reference.py`, `make_demag.py` | desktop references for the comparisons below |
| `python tests/fields_dump.py qt`, `node tests/fields_wasm.mjs`, `python tests/fields_compare.py out/fields_wasm.npz` | all field pictures |
| `node tests/run_wasm.mjs <name> <analyses>`, then `python tests/thermal_compare.py` or `demag_compare.py` | thermal model, demagnetisation |
| `python tests/speed_test.py` | `web/speed.py` against the original functions |
| `node ui/backend_test.mjs` | calls of `ui.html` |
| `node tests/exchange.mjs <type> <section.name=value> …`, `python tests/exchange_desktop.py <type>`, `node tests/exchange.mjs <type> back` | project files from the browser to the desktop and back |
| `node tests/big_memory.mjs` | more than 2 GB of memory |
| `python qtweb/try_desktop.py`, `qtweb/check_names.py`, `qtweb/geo.py` | the window without a browser, name clashes, positions of all widgets against Qt |

Tests of the full version in a browser without a window (`python serve.py 8793` must run); the log is
`out/stress/<name>.jsonl`, summed up by `python tests/stress_sum.py "out/stress/*.jsonl"`:

- `node tests/stress.mjs <name> <minutes>` – random use with real mouse and key events;
- `node tests/stress.mjs <name> 0 8793 "types 1/4"` – every machine type shown, saved and opened (part 1 of 4);
- `"runs 1/4"` – every type solved with all analyses; `"flux3d 1/2"` – axial and transverse flux.

A machine solved anew in the browser and on the desktop can differ in the last digits: the mathematical functions and the
GEOS version differ, and with them the order of the geometry and the mesh. With the same drawing commands the mesh is
identical.
