import itertools

import numpy as np
from PySide6 import bridge
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QSizePolicy, QWidget, _mounted

from . import Vector

_q_ids = itertools.count(1)


class MeshData:
    def __init__(self, vertexes=None, faces=None, edges=None, vertexColors=None, faceColors=None):
        self.v, self.f, self.vc, self.fc = vertexes, faces, vertexColors, faceColors
    def vertexes(self, *_q_a): return self.v
    def faces(self): return self.f
    def corners(self):
        """Position array (one entry per triangle corner) and its colours (uint8)."""
        v = np.asarray(self.v)
        n = 0 if self.f is None else len(self.f)
        plain = self.f is not None and n * 3 == len(v) and (n == 0 or self.f[0][0] == 0 and self.f[-1][2] == len(v) - 1)
        if self.fc is not None: c = np.repeat(np.asarray(self.fc), 3, axis=0)
        elif self.vc is not None: c = np.asarray(self.vc).reshape(-1, 4)
        else: c = np.ones((len(v), 4), np.float32)
        if not plain and self.f is not None:
            i = np.asarray(self.f).ravel(); v = v.reshape(-1, 3)[i]; c = c if self.fc is not None else c[i]
        return v, (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


class GLGraphicsItem:
    kind = "mesh"
    def __init__(self, **_q_k):
        self.id, self._q_view, self._q_vis, self._q_depth, self._q_m, self._q_gl = next(_q_ids), None, True, 0, np.eye(4), {}
        self._q_col, self._q_w, self._q_pos_new, self._q_col_new, self._q_src = None, 1.0, True, True, None
    def _q_ch(self): self._q_view is not None and self._q_view._q_dirt()
    def view(self): return self._q_view
    def setGLOptions(self, o): self._q_gl = dict(o) if isinstance(o, dict) else {"translucent": {3042: True, 2929: True}, "opaque": {2929: True}, "additive": {3042: True}}[o]; self._q_ch()
    def updateGLOptions(self, o): self._q_gl.update(o); self._q_ch()
    def setDepthValue(self, d): self._q_depth = d; self._q_ch()
    def depthValue(self): return self._q_depth
    def setVisible(self, on): self._q_vis = bool(on); self._q_ch()
    def visible(self): return self._q_vis
    def show(self): self.setVisible(True)
    def hide(self): self.setVisible(False)
    def resetTransform(self): self._q_m = np.eye(4); self._q_ch()
    def transform(self): return self._q_m
    def _q_apply(self, t, local): self._q_m = self._q_m @ t if local else t @ self._q_m; self._q_ch()
    def translate(self, x, y, z, local=False): t = np.eye(4); t[:3, 3] = x, y, z; self._q_apply(t, local)
    def scale(self, x, y, z, local=True): self._q_apply(np.diag([x, y, z, 1.0]), local)
    def rotate(self, deg, x, y, z, local=False):
        a = np.array([x, y, z], float); a /= np.linalg.norm(a); r = np.radians(deg)
        k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        t = np.eye(4); t[:3, :3] += np.sin(r) * k + (1 - np.cos(r)) * k @ k
        self._q_apply(t, local)
    def update(self): self._q_ch()
    def paint(self): pass
    def initializeGL(self): pass
    def _q_state(self):
        o = self._q_gl
        off = o.get("glPolygonOffset") if o.get(32823) else None
        return [self.id, self.kind, int(self._q_vis), self._q_depth, [round(float(v), 9) for v in self._q_m.T.ravel()], int(bool(o.get(3042))),
                int(o.get("glDepthMask", (1,))[0]), list(off) if off else 0, self._q_col, self._q_w]


class GLMeshItem(GLGraphicsItem):
    def __init__(self, meshdata=None, vertexes=None, faces=None, **kw):
        super().__init__(); self._q_md = None
        self.setGLOptions(kw.get("glOptions", "opaque"))
        if meshdata is not None or vertexes is not None: self.setMeshData(meshdata=meshdata, vertexes=vertexes, faces=faces, **{k: v for k, v in kw.items() if k in ("faceColors", "vertexColors")})
    def setMeshData(self, meshdata=None, **kw):
        md = meshdata or MeshData(**kw)
        if md.v is not self._q_src: self._q_src, self._q_pos_new = md.v, True
        self._q_md, self._q_col_new = md, True
        self._q_ch()
    def _q_data(self):
        v, c = self._q_md.corners()
        return np.asarray(v, np.float32) if self._q_pos_new else None, c


class GLLinePlotItem(GLGraphicsItem):
    kind = "lines"
    def __init__(self, pos=None, color=(1, 1, 1, 1), width=1.0, mode="line_strip", antialias=False, glOptions="additive", **_q_k):
        super().__init__(); self.setGLOptions(glOptions); self._q_p = None; self._q_mode = mode
        self.setData(pos=pos, color=color, width=width)
    def setData(self, pos=None, color=None, width=None, mode=None, **_q_k):
        if pos is not None: self._q_p, self._q_pos_new = np.asarray(pos, np.float32), True
        if color is not None:
            c = QColor(color).getRgbF() if isinstance(color, (str, QColor)) else color
            if np.ndim(c) == 1: self._q_col = [float(v) for v in c]
        if width is not None: self._q_w = float(width)
        self._q_ch()
    def _q_data(self):
        p = self._q_p
        if self._q_mode != "lines": p = np.repeat(p, 2, axis=0)[1:-1]
        return p, None


class GLScatterPlotItem(GLLinePlotItem): kind = "points"
class GLGridItem(GLGraphicsItem):
    kind = "grid"
    def _q_data(self): return None, None
GLAxisItem = GLGridItem


class GLViewWidget(QWidget):
    _q_kind = "gl"
    _q_pol = (QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    frameSwapped = Signal()
    def __init__(self, *a, **kw):
        self.items, self._q_bg, self._q_cv = [], "#000", 0
        self.opts = {"center": Vector(0, 0, 0), "distance": 10.0, "fov": 60, "elevation": 30, "azimuth": 45, "rotationMethod": "euler"}
        super().__init__(*a, **kw)
        self._q_focus_pol = 11
    def setBackgroundColor(self, *c): self._q_bg = QColor(*c).css(); self._q_dirt()
    def addItem(self, i): self.items.append(i); i._q_view = self; i._q_pos_new = i._q_col_new = True; self._q_dirt()
    def removeItem(self, i): i in self.items and self.items.remove(i); i._q_view = None; self._q_dirt()
    def clear(self): [self.removeItem(i) for i in list(self.items)]
    def setCameraPosition(self, pos=None, distance=None, elevation=None, azimuth=None, **_q_k):
        for k, v in dict(center=pos, distance=distance, elevation=elevation, azimuth=azimuth).items():
            if v is not None: self.opts[k] = v
        self._q_cv += 1
        self._q_dirt()
    def cameraParams(self): return dict(self.opts)
    def orbit(self, a, e): self.setCameraPosition(azimuth=self.opts["azimuth"] + a, elevation=min(max(self.opts["elevation"] + e, -90), 90))
    def update(self, *_q_a): self._q_dirt()
    def _q_spec(self):
        for i in self.items:
            if i._q_pos_new or i._q_col_new:
                p, c = i._q_data()
                bridge.send("gldata", self._q_id, i.id, bridge.attach(np.ascontiguousarray(p, np.float32).tobytes()) if p is not None and i._q_pos_new else -1, bridge.attach(c.tobytes()) if c is not None else -1)
                i._q_pos_new = i._q_col_new = False
        o = self.opts; c = o["center"]
        return super()._q_spec() | {"items": [i._q_state() for i in self.items], "bg": self._q_bg, "cam": [float(v) for v in (c.x(), c.y(), c.z(), o["distance"], o["fov"], o["elevation"], o["azimuth"])], "camv": self._q_cv}
    def _q_on(self, k, d):
        if k == "cam":
            o = self.opts; o["center"] = Vector(*d[:3]); o["distance"], o["fov"], o["elevation"], o["azimuth"] = d[3:]
            self._q_sent["cam"] = list(d)
    def grabFramebuffer(self):
        from PySide6.QtGui import QImage
        im = QImage()
        s = bridge.ask("glpng", self._q_id) if self._q_id in _mounted else None
        if s:
            import base64
            im.loadFromData(base64.b64decode(s))
        return im
    def readQImage(self): return self.grabFramebuffer()
