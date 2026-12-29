"""TorqueForge project files (``.tqf``): all inputs and the results of a session.

A project file is a ZIP archive (any ZIP tool opens it)::

    meta.json                  format id and version, app version, time stamp
    inputs.json                the inputs (plain JSON, indented: readable and diffable)
    results/tree.json          the solved study and the results of the 3D machine classes as object trees (only with
                               results)
    results/<k>.npy            its NumPy arrays, one member each (only with results)

``meta.json`` and ``inputs.json`` come first, so the inputs of a damaged or truncated file are still recovered from
the local ZIP headers. Every member carries its own CRC-32 (checked by :mod:`zipfile` on reading).

Results are pure data, never code: the tree is JSON and the arrays are ``.npy`` read with ``allow_pickle=False``.
Objects are rebuilt only from an exact list of TorqueForge result classes (:data:`RESULT_CLASSES`) by setting their
attributes – no constructor or other function named in the file is ever called, so a foreign file cannot run code.
If results cannot be restored (e.g. a later version changed their classes), the project still opens with all inputs
and the analyses are simply run again.

The axial- and transverse-flux machines keep their results (curves, key figures, field pictures, flux maps …) in trees
of their own, one per section of the inputs (``"afm"``, ``"tfm"``; :attr:`Project.machine_results`, made by
:meth:`torqueforge3d.evaluation3d.Evaluation3d.stored_results`). All trees share the arrays.

Size: the per-position fields of a rotation (``SweepResult``) are most of a project. Fields that follow exactly from
other stored fields are not written but rebuilt on loading, each one only after it was checked bit for bit at saving
(:func:`_pack_sweep`): ``|B| = hypot(B_x, B_y)``, the second half of a half-wave symmetric period (sign flip of the
stator part) and H from B (the B–H relation of the base solution, :class:`torqueforge.femm.runner._HFromB`). Arrays
that ``zlib`` cannot shrink (dense floats) are stored uncompressed, the others deflated; equal arrays of different
results (the mesh of every analysis) are stored once.

Files of earlier formats (before the ZIP container) are refused with a message: there is no migration. Only material
grades whose database id was changed are read with their present id (:mod:`torqueforge.materials.renamed`).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib
import io
import json
import logging
import os
import re
import struct
import types
import zipfile
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import __version__
from .materials.renamed import DATA_REVISION, merged_grades, revised_grades, with_current_ids

FORMAT_ID = "TorqueForge project"
FORMAT_VERSION = 3  # (1, 2: the single-binary format of earlier versions – not read)
SUFFIX = ".tqf"
_OLD_MAGIC = b"TORQUEFORGE\x1a"  # the binary format of earlier versions

META, INPUTS, TREE = "meta.json", "inputs.json", "results/tree.json"

# the only classes a results block may contain: module -> class names
RESULT_CLASSES: dict[str, tuple[str, ...]] = {
    "torqueforge.femm.runner": ("StudyResult", "FemmResult", "SweepResult"),
    "torqueforge.thermal.section_fe": ("SectionModel",),
    "torqueforge.femm.model": ("FemmModel", "Symmetry", "CoilSide"),
    "torqueforge.femm.sketch": ("Sketch", "Segment", "Arc", "Label"),
    "torqueforge.femm.fluxmap": ("FluxMapResult", "PolarFluxMap", "CurrentAngleSweep", "FieldFluxMaps",
                                 "TorqueSpeedResult"),
    "torqueforge.femm.efficiency": ("LossMapResult", "EfficiencyMap"),
    "torqueforge.femm.losses": ("LossMaterial", "CoreLoss", "IronLossResult", "IronLossModel"),
    "torqueforge.femm.magnet_losses": ("MagnetLossData", "MagnetLossResult"),
    "torqueforge.femm.sleeve": ("SleeveLossData", "SleeveLossResult", "SleeveMaterial"),
    "torqueforge.femm.wedge": ("WedgeLossData", "WedgeLossResult"),
    "torqueforge.femm.friction": ("FrictionModel", "FrictionGeometry"),
    "torqueforge.femm.demag": ("DemagResult", "DemagCase", "DemagData", "DemagEvaluation", "DemagCaseEval",
                               "DemagMap", "ShortCircuitMap"),
    "torqueforge.femm.short_circuit": ("ShortCircuitResult",),
    "torqueforge.femm.mechanics": ("MechResult", "MechMaterial"),
    "torqueforge.femm.snapshots": ("FieldSnapshots", "FieldSnapshot"),
    # the drive-cycle losses stored with the efficiency maps (StudyResult.derived)
    "torqueforge.loadprofile": ("ProfileResult", "LoadProfile", "DriveCycle"),
    # AC losses of the stator winding (resolved conductors)
    "torqueforge_transient.ac_multistatic": ("AcOperatingPoint", "AcMapData"),
    "torqueforge_transient.ac_losses": ("AcResult",),
    "torqueforge_transient.ac_winding": ("WindingDetail",),
    # the axial- and transverse-flux machines: studies, flux maps and demagnetisation check (with the classes above)
    "torqueforge3d.afm.study": ("AfmStudyResult",),
    "torqueforge3d.tfm.study": ("TfmStudyResult",),
    "torqueforge3d.tfm.evaluation": ("TfmResult",),
    "torqueforge3d.analyses3d": ("PointResult", "MagnetSamples"),
    "types": ("SimpleNamespace",),
}
MACHINE_NAMES = {"afm": "axial-flux", "tfm": "transverse-flux"}  # sections with results of their own (messages)


class ProjectError(Exception):
    """Not a TorqueForge project, damaged, of an earlier format or written by a newer version."""


@dataclass
class Project:
    inputs: dict  # everything to restore the session (see the main window)
    results: object | None = None  # the solved study (StudyResult) or None
    machine_results: dict = field(default_factory=dict)  # section ("afm", "tfm") -> results of the 3D machine class
    app_version: str = __version__
    format_version: int = FORMAT_VERSION
    saved: str = ""  # ISO time stamp
    warnings: list[str] = field(default_factory=list)  # e.g. results that could not be restored


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple | set):
        return list(obj)
    raise TypeError(f"{type(obj).__name__} is not storable in a project file")


# ---------------------------------------------------------------------- results as data
def _class_name(cls) -> str | None:
    names = RESULT_CLASSES.get(cls.__module__, ())
    return f"{cls.__module__}:{cls.__qualname__}" if cls.__qualname__ in names else None


_ARRAYS = "arrays"  # key of the shared arrays in the memo of _encode (object keys are ids: ints)
_SWEEP = "torqueforge.femm.runner:SweepResult"
_SKETCH = "torqueforge.femm.sketch:Sketch"


def _encode(obj, arrays: list, memo: dict):
    """JSON-able tree of ``obj``; NumPy arrays go to ``arrays``, result objects are shared by reference, and so is an
    array that several results share (e.g. the fields of a skewed rotor's middle slice and of its rotation): stored
    once, read back as one array again."""
    if type(obj).__name__ == "LossShape" and type(obj).__module__ == "torqueforge.femm.losses":
        # the exponent α of a loss map with what its integrals were computed with (coefficients over B, method)
        return {"__ls__": [_encode(x, arrays, memo) for x in obj.__reduce__()[1]]}
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, np.generic):
        return _encode(obj.item(), arrays, memo)
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            return {"__oa__": [list(obj.shape), [_encode(x, arrays, memo) for x in obj.ravel()]]}
        shared = memo.setdefault(_ARRAYS, {})  # id -> (array, index): the array is kept, so its id stays its own
        if id(obj) not in shared:
            arrays.append(obj)
            shared[id(obj)] = (obj, len(arrays) - 1)
        return {"__nd__": shared[id(obj)][1]}
    if isinstance(obj, list):
        return [_encode(x, arrays, memo) for x in obj]
    if isinstance(obj, tuple):
        return {"__t__": [_encode(x, arrays, memo) for x in obj]}
    if isinstance(obj, set | frozenset):
        return {"__s__": [_encode(x, arrays, memo) for x in obj]}
    if isinstance(obj, complex):
        return {"__c__": [obj.real, obj.imag]}
    if isinstance(obj, dict):
        return {"__d__": [[_encode(k, arrays, memo), _encode(v, arrays, memo)] for k, v in obj.items()]}
    name = _class_name(type(obj))
    if name is None:
        raise TypeError(f"{type(obj).__module__}.{type(obj).__qualname__} cannot be stored in a project file")
    if id(obj) in memo:
        return {"__ref__": memo[id(obj)]}
    memo[id(obj)] = len(memo)
    state = {k: without_folders(v, k) if isinstance(v, str) else v for k, v in vars(obj).items()}
    node = {"__o__": name, "id": memo[id(obj)]}
    if name == _SKETCH:
        state["parts"] = []  # (polygons for the repair while the model is built: not needed afterwards)
    if name == _SWEEP:
        state, derived = _pack_sweep(obj, state, memo)
        node["s"] = _encode(state, arrays, memo)
        if derived:
            node["dv"] = derived
        return node
    node["s"] = _encode(state, arrays, memo)
    return node


class _Classes:
    """The classes of :data:`RESULT_CLASSES` by their name in the file. A module is imported when a file names one of
    its classes: a radial-flux project does not need the 3D package."""

    def get(self, name: str):
        module, _, cls = str(name).partition(":")
        return getattr(importlib.import_module(module), cls) if cls in RESULT_CLASSES.get(module, ()) else None


def _classes() -> _Classes:
    return _Classes()


def _decode(node, arrays, memo: dict, classes: _Classes):
    if node is None or isinstance(node, bool | int | float | str):
        return node
    if isinstance(node, list):
        return [_decode(x, arrays, memo, classes) for x in node]
    if not isinstance(node, dict) or len(node) not in (1, 3, 4):
        raise ValueError("unexpected entry in the results")
    if "__nd__" in node:
        return arrays[int(node["__nd__"])]
    if "__oa__" in node:
        shape, items = node["__oa__"]
        out = np.empty(len(items), dtype=object)
        out[:] = [_decode(x, arrays, memo, classes) for x in items]
        return out.reshape([int(s) for s in shape])
    if "__t__" in node:
        return tuple(_decode(x, arrays, memo, classes) for x in node["__t__"])
    if "__s__" in node:
        return {_decode(x, arrays, memo, classes) for x in node["__s__"]}
    if "__ls__" in node:
        from .femm.losses import LossShape

        return LossShape(*(_decode(x, arrays, memo, classes) for x in node["__ls__"]))
    if "__c__" in node:
        re, im = node["__c__"]
        return complex(float(re), float(im))
    if "__d__" in node:
        return {_decode(k, arrays, memo, classes): _decode(v, arrays, memo, classes) for k, v in node["__d__"]}
    if "__ref__" in node:
        return memo[int(node["__ref__"])]
    if "__o__" in node:
        cls = classes.get(node["__o__"])
        if cls is None:
            raise ValueError(f"'{node['__o__']}' is not allowed in a project file")
        # no constructor of a result class: the attributes are set directly
        obj = cls() if cls is types.SimpleNamespace else object.__new__(cls)
        memo[int(node["id"])] = obj
        state = _decode(node["s"], arrays, memo, classes)
        if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
            raise ValueError("unexpected object state in the results")
        obj.__dict__.update(state)
        if node.get("dv"):
            if node["__o__"] != _SWEEP:
                raise ValueError("unexpected derived fields in the results")
            _unpack_sweep(obj, node["dv"], memo)
        return obj
    raise ValueError("unexpected entry in the results")


# ---------------------------------------------------------------------- fields that follow from others
# The per-position step lists of a SweepResult, in the order they are rebuilt (a field is derived from earlier ones).
_STEP_FIELDS = ("b_vec_steps", "a_steps", "j_steps", "b_steps", "h_vec_steps")
_DERIVED = "derived"  # key of the decode-side cache in the memo of _decode (object keys are ints)


def _flip_sign(base) -> np.ndarray | None:
    """θ + 180° el. of a half-wave symmetric machine: the stator field reverses, the rotor field (rotor frame) stays
    (:meth:`torqueforge.femm.runner.FemmSolver.rotation_jobs`) – the sign per element."""
    from .femm.model import ROTOR_GROUPS

    groups = getattr(base, "element_groups", None)
    if groups is None:
        return None
    return np.where(np.isin(groups, ROTOR_GROUPS), 1.0, -1.0).astype(np.float32)


def _flip(v: np.ndarray, sign: np.ndarray) -> np.ndarray:
    return v * (sign[:, None] if v.ndim == 2 else sign)


def _hypot(v: np.ndarray) -> np.ndarray:
    return np.hypot(v[:, 0], v[:, 1])


def _same(a, b) -> bool:
    return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
            and np.array_equal(a, b))


def _h_of(sweep, memo: dict):
    """H from B on the mesh of ``sweep.base`` (or None)."""
    key = ("h_of", id(sweep.base))
    if key not in memo:
        from .femm.runner import _HFromB

        try:
            h_of = _HFromB(sweep.base.model, sweep.base)
            memo[key] = (sweep.base, h_of if h_of.ok else None)  # (the base kept: its id stays its own)
        except Exception:  # noqa: BLE001 – no B–H data: H is stored as it is
            memo[key] = (sweep.base, None)
    return memo[key][1]


def _pack_sweep(sweep, state: dict, memo: dict) -> tuple[dict, dict]:
    """The state of a rotation without the step fields that follow exactly from others, and how to rebuild them:
    ``{field: [[index, recipe, source index], …]}`` with the recipes ``flip`` (θ + 180° el. of the position
    ``source`` of the same field), ``hypot`` (|B| of ``b_vec_steps[source]``) and ``h`` (H of
    ``b_vec_steps[source]``). Every recipe is checked bit for bit here; a field that differs is stored as it is."""
    base = state.get("base")
    sign = _flip_sign(base)
    derived: dict[str, list] = {}
    lists = {name: state.get(name) for name in _STEP_FIELDS}
    for name, steps in lists.items():
        if not isinstance(steps, list) or len(steps) < 2:
            continue
        n = len(steps)
        out = list(steps)
        recipes = []
        for k in range(1, n):
            x = steps[k]
            if not isinstance(x, np.ndarray) or x.dtype.hasobject:
                continue
            got = None
            if sign is not None and n % 2 == 0 and k >= n // 2 and len(sign) == len(x):
                src = steps[k - n // 2]
                if isinstance(src, np.ndarray) and _same(x, _flip(src, sign)):
                    got = ["flip", k - n // 2]
            bv = lists.get("b_vec_steps")
            if got is None and name == "b_steps" and isinstance(bv, list) and k < len(bv) \
                    and isinstance(bv[k], np.ndarray) and bv[k].ndim == 2 and _same(x, _hypot(bv[k])):
                got = ["hypot", k]
            if got is None and name == "h_vec_steps" and isinstance(bv, list) and k < len(bv) \
                    and isinstance(bv[k], np.ndarray) and base is not None:
                h_of = _h_of(sweep, memo)
                if h_of is not None and _same(x, h_of(bv[k])):
                    got = ["h", k]
            if got is not None:
                recipes.append([k, *got])
                out[k] = None
        if name == "b_steps" and isinstance(steps[0], np.ndarray) and isinstance(lists.get("b_vec_steps"), list) \
                and _same(steps[0], _hypot(lists["b_vec_steps"][0])):
            recipes.insert(0, [0, "hypot", 0])
            out[0] = None
        if recipes:
            derived[name] = recipes
            state[name] = out
    return state, derived


def _unpack_sweep(sweep, derived: dict, memo: dict) -> None:
    """Rebuild the step fields of :func:`_pack_sweep` (shared sources give shared results, as they were saved)."""
    cache = memo.setdefault(_DERIVED, {})
    sign = None
    for name in _STEP_FIELDS:
        recipes = derived.get(name)
        if not recipes:
            continue
        steps = getattr(sweep, name)
        if not isinstance(steps, list):
            raise ValueError("unexpected derived fields in the results")  # noqa: TRY004 – reported as unreadable
        for k, recipe, src in recipes:
            k, src = int(k), int(src)
            if recipe == "flip":
                if sign is None:
                    sign = _flip_sign(sweep.base)
                source = steps[src]
                key = ("flip", id(source), id(sweep.base))
                if key not in cache:
                    cache[key] = (source, _flip(source, sign))
            elif recipe == "hypot":
                source = sweep.b_vec_steps[src]
                key = ("hypot", id(source))
                if key not in cache:
                    cache[key] = (source, _hypot(source))
            elif recipe == "h":
                source = sweep.b_vec_steps[src]
                key = ("h", id(source), id(sweep.base))
                if key not in cache:
                    h_of = _h_of(sweep, memo)
                    if h_of is None:
                        raise ValueError("H cannot be rebuilt from B")
                    cache[key] = (source, h_of(source))
            else:
                raise ValueError(f"unknown derived field '{recipe}' in the results")
            steps[k] = cache[key][1]


# ---------------------------------------------------------------------- arrays
_SAMPLE = 1 << 14  # bytes of a float array tried with zlib before it is compressed


def _deflate(a: np.ndarray) -> bool:
    """Whether zlib is worth it for ``a``: integers, booleans and small arrays always; dense floats only if a sample
    shrinks well (e.g. current densities: constant per coil, zero elsewhere)."""
    if a.nbytes <= _SAMPLE or a.dtype.kind in "biuSU":
        return True
    raw = memoryview(np.ascontiguousarray(a).reshape(-1).view(np.uint8))
    mid = (len(raw) // 2) & ~0xF
    sample = bytes(raw[:_SAMPLE // 2]) + bytes(raw[mid:mid + _SAMPLE // 2])
    return len(zlib.compress(sample, 1)) < 0.7 * len(sample)


def _fingerprint(a: np.ndarray) -> tuple:
    """Key of equal arrays (the same mesh of several results): dtype, shape and a hash of the start; equality itself
    is checked with ``np.array_equal`` (a matching start is only a candidate)."""
    raw = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    return a.dtype.str, a.shape, hashlib.blake2b(raw[:4096].tobytes(), digest_size=16).digest()


def _write_results(zf: zipfile.ZipFile, results, machine_results: dict | None = None) -> None:
    arrays: list[np.ndarray] = []
    shared: dict = {}  # the arrays of all trees (every tree numbers its objects itself)
    tree = _encode(results, arrays, {_ARRAYS: shared})
    machines = {k: _encode(v, arrays, {_ARRAYS: shared}) for k, v in (machine_results or {}).items()}
    members: list[int] = []  # array index -> member number
    by_print: dict[tuple, list[int]] = {}  # fingerprint -> member numbers (arrays already written)
    written: list[np.ndarray] = []
    for a in arrays:
        key = _fingerprint(a)
        hit = next((m for m in by_print.get(key, ()) if np.array_equal(written[m], a)), None)
        if hit is None:
            hit = len(written)
            written.append(a)
            by_print.setdefault(key, []).append(hit)
            info = zipfile.ZipInfo(f"results/{hit}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            if _deflate(a):
                info.compress_type = zipfile.ZIP_DEFLATED
                info._compresslevel = 1  # (fast: the gain of a higher level is small; ``compress_level`` from 3.13)
            with zf.open(info, "w", force_zip64=a.nbytes > (1 << 30)) as fh:
                # (ascontiguousarray gives a single number, shape (), the shape (1,))
                np.lib.format.write_array(fh, np.ascontiguousarray(a) if a.ndim else a, allow_pickle=False)
        members.append(hit)
    # an array equal to an earlier one of another result is read back as a copy: separate objects stay separate
    seen: set[int] = set()
    index = []
    for m in members:
        index.append(m if m not in seen else -1 - m)
        seen.add(m)
    doc = json.dumps({"arrays": index, "tree": tree} | ({"machines": machines} if machines else {}), allow_nan=True,
                     separators=(",", ":"))
    zf.writestr(zipfile.ZipInfo(TREE, date_time=(1980, 1, 1, 0, 0, 0)), doc, compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=6)


def _read_results(zf: zipfile.ZipFile, failed: dict[str, Exception] | None = None) -> tuple[object, dict]:
    """``(the solved study or None, results of the 3D machine classes by section)``. A tree that cannot be restored is
    left out and its error goes to ``failed`` (section, "" for the study); without ``failed`` it is raised."""
    doc = with_current_ids(json.loads(zf.read(TREE).decode("utf-8")))
    loaded: dict[int, np.ndarray] = {}
    arrays = []
    for m in doc["arrays"]:
        m = int(m)
        k = m if m >= 0 else -1 - m
        if k not in loaded:
            with zf.open(f"results/{k}.npy") as fh:
                loaded[k] = np.lib.format.read_array(fh, allow_pickle=False)
        arrays.append(loaded[k] if m >= 0 else loaded[k].copy())
    out = {}
    for name, tree in {"": doc["tree"], **(doc.get("machines") or {})}.items():
        try:
            out[name] = _decode(tree, arrays, {}, _classes())
        except Exception as e:
            if failed is None:
                raise
            failed[name] = e
    return out.pop("", None), out


def results_to_bytes(results) -> bytes:
    """``results`` as the results members of a project (a ZIP archive in memory)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        _write_results(zf, results)
    return buf.getvalue()


def results_from_bytes(raw: bytes):
    """The results of :func:`results_to_bytes`."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        return _read_results(zf)[0]


# ---------------------------------------------------------------------- file
_FULL_PATH = re.compile(r"^([A-Za-z]:[\\/]|[\\/])")


def without_folders(value, key: str = ""):
    """The inputs with the names of files (keys ``path``, ``source``, ``fem_file``) in place of their full paths: a project
    file is handed on, and a full path tells the user name and the folders of its author. The data of these files are in
    the project, so nothing reads them again."""
    if isinstance(value, dict):
        return {k: without_folders(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_folders(v) if isinstance(v, (dict, list, tuple)) else v for v in value]
    if key in ("path", "source", "fem_file") and isinstance(value, str) and _FULL_PATH.match(value):
        return re.split(r"[\\/]", value)[-1]
    return value


def save(path: str, inputs: dict, results=None, machine_results: dict | None = None) -> None:
    """Write a project file (atomically: a temporary file is renamed at the end). ``results``: the solved study;
    ``machine_results``: those of the 3D machine classes by section (:attr:`Project.machine_results`)."""
    machine_results = {k: v for k, v in (machine_results or {}).items() if v}
    with_results = results is not None or bool(machine_results)
    meta = {"format": FORMAT_ID, "format_version": FORMAT_VERSION, "app_version": __version__,
            "saved": _dt.datetime.now().isoformat(timespec="seconds"), "results": with_results,
            "material_data": DATA_REVISION}
    text = json.dumps(without_folders(inputs), default=_json_default, indent=1, ensure_ascii=False)
    tmp = path + ".tmp"
    try:
        with zipfile.ZipFile(tmp, "w") as zf:
            zf.writestr(META, json.dumps(meta, indent=1), compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr(INPUTS, text, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            if with_results:
                _write_results(zf, results, machine_results)
        os.replace(tmp, path)
    except BaseException:  # (e.g. a read-only or locked project file: the old file stays, no copy is left behind)
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _salvage(data: bytes) -> dict[str, bytes]:
    """The intact leading members of a ZIP whose directory is lost (a truncated file), from their local headers."""
    out, pos = {}, 0
    while data[pos:pos + 4] == b"PK\x03\x04" and pos + 30 <= len(data):
        _sig, _ver, flags, method, _t, _d, crc, n_comp, _n, n_name, n_extra = struct.unpack_from(
            "<4s5H3I2H", data, pos)
        name = data[pos + 30:pos + 30 + n_name].decode("utf-8", "replace")
        start = pos + 30 + n_name + n_extra
        if flags & 0x08 or n_comp == 0xFFFFFFFF or start + n_comp > len(data):
            break
        raw = data[start:start + n_comp]
        try:
            body = zlib.decompress(raw, -15) if method == zipfile.ZIP_DEFLATED else raw
        except zlib.error:
            break
        if method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) or zlib.crc32(body) & 0xFFFFFFFF != crc:
            break
        out[name] = body
        pos = start + n_comp
    return out


def _check_meta(meta) -> None:
    if not isinstance(meta, dict) or meta.get("format") != FORMAT_ID:
        raise ProjectError("Not a TorqueForge project file.")
    version = meta.get("format_version")
    if not isinstance(version, int) or version > FORMAT_VERSION:
        raise ProjectError(f"The project was saved with a newer TorqueForge (file format {version}, app "
                           f"{meta.get('app_version', '?')}); this version reads format {FORMAT_VERSION}. Please "
                           f"update TorqueForge.")


def _inputs_of(raw: bytes) -> dict:
    try:
        inputs = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise ProjectError(f"The project inputs cannot be read: {e}") from e
    if not isinstance(inputs, dict):
        raise ProjectError("The project inputs cannot be read: not a set of inputs.")
    return with_current_ids(inputs)


def unknown_grades_note(inputs: dict) -> str:
    """The magnet and lamination grades of ``inputs`` that are not in the material database (a file of a later version
    or edited by hand): they are replaced by the default grades – said, not silently. "" if there are none."""
    from .femm.materials import DEFAULT_LAMINATION, DEFAULT_MAGNET, grade_key, magnet_key

    found = []
    for group in ((inputs or {}).get("materials") or {}).values():
        for k, v in (group or {}).items() if isinstance(group, dict) else ():
            if not isinstance(v, str):
                continue
            if k == "magnet" and magnet_key(v) != v:
                found.append(f"magnet grade '{v}' → {DEFAULT_MAGNET}")
            elif k.endswith("_steel") and grade_key(v) != v:
                found.append(f"lamination '{v}' → {DEFAULT_LAMINATION}")
    if not found:
        return ""
    return ("Not in the material database, replaced by the default grade: " + "; ".join(found)
            + ". Check the Materials step.")


def load(path: str, with_results: bool = True) -> Project:
    """Read a project file. Inputs always come back; results only if they can be restored."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data.startswith(_OLD_MAGIC):
        raise ProjectError("This project was saved in an earlier TorqueForge file format, which this version does not "
                           "support. Open it in the TorqueForge version it was made with and export the model as a "
                           "script, or build the model again.")
    if not data.startswith(b"PK\x03\x04"):
        raise ProjectError("Not a TorqueForge project file.")
    damaged = False
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError, ValueError):
        zf, damaged = None, True
    if zf is not None:
        try:
            meta = json.loads(zf.read(META).decode("utf-8"))
            raw_inputs = zf.read(INPUTS)
        except KeyError as e:
            raise ProjectError("Not a TorqueForge project file.") from e
        except (zipfile.BadZipFile, zlib.error, OSError, ValueError) as e:
            raise ProjectError(f"The project file is damaged; its inputs cannot be recovered ({e}).") from e
    else:
        found = _salvage(data)
        if META not in found or INPUTS not in found:
            raise ProjectError("The project file is damaged or truncated; its inputs cannot be recovered either.")
        try:
            meta = json.loads(found[META].decode("utf-8"))
        except ValueError as e:
            raise ProjectError("The project file is damaged; its inputs cannot be recovered either.") from e
        raw_inputs = found[INPUTS]
    _check_meta(meta)
    project = Project(inputs=_inputs_of(raw_inputs), app_version=str(meta.get("app_version", "?")),
                      format_version=int(meta["format_version"]), saved=str(meta.get("saved", "")))
    if damaged:
        project.warnings.append("The project file is damaged (truncated). Its inputs were recovered (their part is "
                                "intact); the results are not used – run the analyses again and save the project "
                                "under a new name.")
        project.inputs["done"] = {}
    try:
        grades = unknown_grades_note(project.inputs)
    except Exception:  # noqa: BLE001 – inputs that cannot be read: reported when they are applied
        grades = ""
    if grades:
        project.warnings.append(grades)
    merged = merged_grades(json.loads(raw_inputs.decode("utf-8")))
    if merged:  # (other data: the stored results do not belong to the grades the inputs name now)
        text = "No longer in the material database, replaced: " + "; ".join(f"'{a}' → '{b}'" for a, b in merged.items()) + "."
        if with_results and zf is not None and TREE in zf.namelist():
            text += " The stored results were computed with the earlier data and are not used – run the analyses again."
            with_results = False
        project.warnings.append(text + " Check the Materials step.")
        project.inputs["done"] = {}
    if with_results and zf is not None and TREE in zf.namelist() and meta.get("material_data", 1) != DATA_REVISION:
        revised = revised_grades(project.inputs)
        if revised:  # (the grade keeps its name, its data changed)
            with_results = False
            project.warnings.append("The material data of " + ", ".join(f"'{g}'" for g in revised) + " changed since this "
                                    "project was saved. The stored results were computed with the earlier data and are "
                                    "not used – run the analyses again.")
            project.inputs["done"] = {}
    if with_results and zf is not None and TREE in zf.namelist():
        failed: dict[str, Exception] = {}
        try:
            project.results, project.machine_results = _read_results(zf, failed)
        except Exception as e:  # noqa: BLE001 – the inputs are still usable
            failed[""] = e
        for section, e in failed.items():
            # (an internal detail – e.g. a missing array member – means nothing to the user: in the log only; the
            # reader's own refusals, "… is not allowed in a project file", are said)
            logging.getLogger(__name__).warning("Results of %s could not be restored", path, exc_info=e)
            why = (str(e) if "project file" in str(e) else f"the package {e.name} is not installed"
                   if isinstance(e, ModuleNotFoundError) else
                   f"damaged or written by another version: {type(e).__name__}")
            what = f"{MACHINE_NAMES.get(section, section)} results" if section else "results"
            project.warnings.append(f"The stored {what} could not be restored ({why}); the inputs are loaded – run "
                                    f"the analyses again.")
    return project
