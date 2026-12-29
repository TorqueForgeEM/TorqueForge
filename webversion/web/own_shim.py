"""The program's own 2D field solver in the browser: its library as WebAssembly instead of ``tfcore.dll``.

``native.lib()`` becomes :class:`_Lib`, which has the functions of the library and runs them in this thread
(``tfcore_box.js``). The field solutions of several sessions run at the same time in the workers of the page:
``mi_analyze`` only starts one, the first look at its result (``sol``) waits for it. ``native.py`` and ``session.py`` are
unchanged. **If ``OwnSession.mi_analyze`` or a function of the library changes, this file has to follow.**"""
import json
import struct

import js
import numpy as np
from pyodide.ffi import JsException, to_js

import solver_shim

_free_later: dict = {}  # worker -> systems it can drop
_created: dict = {}  # handle of a system -> its tf_create call (header, blobs)
_there: dict = {}  # worker -> systems it has


def _pack(calls: list) -> bytes:
    blobs, heads = [], []
    for head, data in calls:
        heads.append(head)
        blobs += data
    h = json.dumps(heads).encode()
    out = [struct.pack("<II", 0, len(h)), h, bytes(-(8 + len(h)) % 8)]
    for b in blobs:
        out += [b, bytes(-len(b) % 8)]
    return b"".join(out)


def _reply(b: bytes) -> tuple:
    result, fine = struct.unpack_from("<dd", b)
    if not fine:
        raise RuntimeError("Own field solver: " + bytes(b[16:]).decode("utf-8", "replace"))
    return int(result), 16


def _call(f: str, args: list) -> tuple:
    """Header and blobs of a call: arrays go in, ``("o", array)`` comes back, ``("x", array)`` both."""
    a, blobs = [], []
    for v in args:
        kind, arr = v if isinstance(v, tuple) else ("b", v)
        if isinstance(arr, np.ndarray):
            a.append({kind: arr.nbytes})
            if kind != "o":
                blobs.append(np.ascontiguousarray(arr).tobytes())
        elif isinstance(arr, bytes):
            a.append({"b": len(arr)})
            blobs.append(arr)
        else:
            a.append(float(arr) if isinstance(arr, float) else int(arr))
    return {"f": f, "a": a}, blobs


def _fill(reply: bytes, at: int, arrays: list) -> None:
    for x in arrays:
        x[...] = np.frombuffer(reply, x.dtype, x.size, at).reshape(x.shape)
        at += -(-x.nbytes // 8) * 8


def _here(calls: list) -> bytes:
    return js.tfExec(to_js(_pack(calls))).to_bytes()


class _Lib:
    """The functions of the library as ``native.py`` calls them (its ``_p`` hands the arrays over as they are)."""

    def _run(self, f, *args):
        reply = _here([_call(f, args)])
        result, at = _reply(reply)
        _fill(reply, at, [v[1] for v in args if isinstance(v, tuple)])
        return result

    def tf_mesh(self, path, status):
        name = path.decode("utf-8")
        with open(name, "rb") as fh:
            data = fh.read()
        s = np.zeros(1, np.int32)
        head = {"f": "tf_mesh", "a": [{"file": len(data), "name": "/m" + name[-4:]}, {"o": 4}]}
        reply = _here([(head, [data])])
        h, at = _reply(reply)
        _fill(reply, at, [s])
        status._obj.value = int(s[0])
        return h

    def tf_mesh_free(self, h):
        self._run("tf_mesh_free", h)

    def tf_mesh_size(self, h, n):
        self._run("tf_mesh_size", h, ("o", n))

    def tf_mesh_get(self, h, *out):
        self._run("tf_mesh_get", h, *(("o", x) for x in out))

    def tf_mesh_ages(self, h, names, *out):
        self._run("tf_mesh_ages", h, ("o", np.frombuffer(names, np.uint8)), *(("o", x) for x in out))

    def tf_create(self, *args):
        *given, info = args
        call = _call("tf_create", [*given, ("o", info)])
        reply = _here([call])
        h, at = _reply(reply)
        _fill(reply, at, [info])
        _created[h] = call
        return h

    def tf_free(self, h):
        self._run("tf_free", h)
        _created.pop(h, None)
        for k, have in _there.items():
            if h in have:
                have.discard(h)
                _free_later.setdefault(k, []).append(h)

    def tf_solve(self, h, j, turns, a, tol, max_it, out):
        return self._run("tf_solve", h, j, turns, ("x", a), float(tol), max_it, ("o", out))

    def tf_gap(self, h, k, rin, rout, a, ri, ro, dt, br, bt):
        self._run("tf_gap", h, k, float(rin), float(rout), a, float(ri), float(ro), float(dt), ("o", br), ("o", bt))


def _start(k: int, h: int, j, turns, a, tol: float, max_it: int) -> bool:
    """The same as ``tf_solve``, in worker ``k`` and without waiting; the system goes there with its first solution.
    False: the model is larger than the memory shared with the worker (nothing was sent)."""
    calls = [({"f": "tf_free", "a": [{"h": old}], "free": old}, []) for old in _free_later.get(k, [])]
    have = _there.setdefault(k, set())
    new = h not in have
    if new:
        head, blobs = _created[h]
        calls.append((head | {"as": h}, blobs))
    head, blobs = _call("tf_solve", [0, j, turns, ("x", a), float(tol), max_it, ("o", np.zeros(4))])
    head["a"][0] = {"h": h}
    try:
        js.workerPost(k, to_js(_pack([*calls, (head, blobs)])))
    except JsException:
        return False
    _free_later.pop(k, None)
    if new:
        have.add(h)
    return True


class _Kick:
    """(a solution of the own solver is on its way as soon as it is asked for: nothing left to send)"""

    @staticmethod
    def kick():
        return None


def install():
    from torqueforge.femm import own
    from torqueforge.femm.own import native, session

    lib = _Lib()
    native.lib = lambda: lib
    native._p = lambda a: a
    native.available = own.available = lambda: True

    class OwnSession(session.OwnSession):
        _sock = _Kick
        _slot = _job = _sol = None

        def __init__(self, **k):
            if self._slot is None and solver_shim._free:
                self._slot = solver_shim._free.popleft()
            super().__init__(**k)

        def close(self):
            self._drop()
            super().close()
            if self._slot is not None:
                solver_shim._free.append(self._slot)
                self._slot = None

        def _drop(self):
            if self._job is not None:
                self._job = None
                js.workerWait(self._slot)

        @property
        def sol(self):
            if self._job is not None:
                (s, j, turns, a), self._job = self._job, None
                reply = js.workerWait(self._slot).to_bytes()
                out = np.zeros(4)
                status, at = _reply(reply)
                _fill(reply, at, [a, out])
                if status:  # a start that does not fit: again from zero (this raises if it fails as well)
                    a, info = s.solve(j, turns)
                else:
                    info = {"iterations": int(out[0]), "residual": out[1], "step": out[2], "factorisations": int(out[3])}
                s.remember(j, turns, a)
                self._sol = session._Solution(self, s, a, turns, info)
            return self._sol

        @sol.setter
        def sol(self, value):
            self._drop()
            self._sol = value

        def mi_analyze(self, *window):
            if self._slot is None:
                return super().mi_analyze(*window)
            s, d = self._system(), self.doc
            number = {m["name"]: m for m in d.materials}
            j = np.array([number[q.prop]["j"] * 1e6 for q in self._blocks()])
            by_name = {b["name"]: b for b in d.bounds}
            turns = np.ascontiguousarray(
                s.turns([(by_name[g.name]["ia"], by_name[g.name]["oa"]) for g in s.mesh.gaps]), float)
            s.check_currents(j)
            start = s.nearest(j, turns)
            a = np.zeros(len(s.mesh.nodes)) if start is None else np.array(start, float)
            self.sol = None
            if not _start(self._slot, s._h, j, turns, a, 1e-6, 60):
                return super().mi_analyze(*window)  # solved here, one after the other
            self._job = s, j, turns, a

    own.OwnSession = OwnSession
