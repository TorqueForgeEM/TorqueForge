"""Lamination steels and magnets: B–H curves coupled with the iron-loss data.

A lamination grade is one consistent material: its B–H curve (for the FEMM model) and its loss data
(sheet thickness, conductivity, density, fitted loss coefficients, stacking factor) belong together, so the
stator and the rotor each select one grade and get both.

* **Laminations** come from TorqueForge's material database (``torqueforge.materials``): typical B–H curve and
  the Bertotti coefficients fitted to its typical losses P(B, f); every grade has a data sheet
  (PDF).
* **FEMM library**: used for the shaft steel 1010.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .. import materials as matdb
from .losses import LossMaterial

MU0 = 4e-7 * math.pi


def matlib_path() -> str | None:
    """Path of FEMM's material library (matlib.dat); without FEMM: the materials of it that TorqueForge names itself."""
    roots = [os.environ.get("FEMM_DIR", ""), r"C:\femm-qt", r"C:\femm42", r"C:\Program Files\femm42"]
    for root in filter(None, roots):
        for sub in ("bin", ""):
            p = os.path.join(root, sub, "matlib.dat")
            if os.path.isfile(p):
                return p
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "own", "matlib.dat")
    return p if os.path.isfile(p) else None


@dataclass(frozen=True)
class LibraryMaterial:
    """One block of the FEMM material library."""

    name: str
    mu_r: float
    hc: float  # coercivity [A/m] (magnets)
    sigma: float  # conductivity [MS/m]
    d_lam: float  # lamination thickness [mm] (0: solid)
    lam_fill: float  # stacking factor
    b: np.ndarray  # B–H curve [T] (empty: linear)
    h: np.ndarray  # [A/m]

    @property
    def nonlinear(self) -> bool:
        return len(self.b) > 1

    @property
    def br(self) -> float:
        """Remanence of a linear magnet B_r = μ0·μr·H_c [T]."""
        return MU0 * self.mu_r * self.hc


@lru_cache(maxsize=1)
def library() -> dict[str, LibraryMaterial]:
    """All blocks of FEMM's matlib.dat by name (empty without FEMM)."""
    path = matlib_path()
    if path is None:
        return {}
    out: dict[str, LibraryMaterial] = {}
    with open(path, encoding="latin-1") as fh:
        lines = fh.read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "<BeginBlock>":
            props, pts = {}, []
            i += 1
            while i < len(lines) and lines[i].strip() != "<EndBlock>":
                line = lines[i].strip()
                if line.startswith("<") and "=" in line:
                    key, val = line.split("=", 1)
                    props[key.strip().strip("<>").lower()] = val.strip().strip('"')
                    if key.strip() == "<BHPoints>":
                        for _ in range(int(float(val))):
                            i += 1
                            pts.append([float(x) for x in lines[i].split()[:2]])
                i += 1
            name = props.get("blockname", "")
            f = lambda k, d=0.0, props=props: float(props.get(k, d) or d)
            arr = np.array(pts) if pts else np.zeros((0, 2))
            out[name] = LibraryMaterial(name, f("mu_x", 1.0), f("h_c"), f("sigma"), f("d_lam"), f("lamfill", 1.0),
                                        arr[:, 0], arr[:, 1])
        i += 1
    return out


LOSS_MODELS = (("bertotti_b", "Bertotti, coefficients over B (fit to all data points)"),
               ("bertotti", "Bertotti, constant coefficients (fit B ≤ 1.5 T)"),
               ("bertotti_classic", "Bertotti, constant, k_c classical (π²σd²/6ρ)"))
DEFAULT_LOSS_MODEL = "bertotti_b"
B_REF_TABLE = 1.5  # [T] coefficients over B: the constant k_x of the LossMaterial are those at this flux density
FIT_WARN = 0.2  # max relative fit error above which the grade info marks a loss model's fit as poor


@dataclass(frozen=True)
class Lamination:
    """A lamination grade of the material database: B–H curve (database id) and loss data."""

    key: str
    bh: str  # material database id with the B–H curve
    loss: LossMaterial
    source: str  # where the data come from
    material: matdb.SoftMaterial

    @property
    def label(self) -> str:
        return self.material.label


def _table(c: dict) -> tuple[float, float, float, float, tuple]:
    """Coefficients over B (model ``bertotti_b``) as ``(α, k_h, k_c, k_e, kb)``: the k_x at ``B_REF_TABLE`` (else their
    largest value) and ``kb`` = (nodes, φ_h, φ_c, φ_e) with φ_x = k_x(B)/k_x."""
    grid = np.asarray(c["B"], float)
    refs, phis = [], []
    for key in ("k_h", "k_c", "k_e"):
        t = np.asarray(c[key], float)
        ref = float(np.interp(B_REF_TABLE, grid, t)) or float(t.max())
        refs.append(ref)
        phis.append(tuple(float(x) for x in (t / ref if ref > 0 else 0.0 * t)))
    return float(c.get("alpha", 2.0)), *refs, (tuple(float(x) for x in grid), *phis)


def _loss_material(m: matdb.SoftMaterial, model: str = DEFAULT_LOSS_MODEL) -> LossMaterial:
    """Loss data of a database grade with the coefficients of the fitted model (``bertotti_b`` / ``bertotti`` /
    ``bertotti_classic``; a grade without the model: ``bertotti``); P_ref = the measured P at 1.5 T / 50 Hz."""
    p15 = round(m.p_at(1.5, 50.0) or 0.0, 4)
    base = (m.name, m.thickness_mm, m.conductivity_ms_m, m.density, p15, 1.5, 50.0)
    c = m.loss_models.get(model)
    if model == "bertotti_b" and c and c.get("B"):
        alpha, k_h, k_c, k_e, kb = _table(c)
        return LossMaterial(*base, alpha=alpha, k_e=k_e, stacking=m.stacking, kh_fit=k_h, kc_fit=k_c, kb=kb)
    if c is None or model == "bertotti_b":
        c = m.loss_models.get("bertotti") or {}
    return LossMaterial(*base, alpha=float(c.get("alpha", 2.0)), k_e=float(c.get("k_e", 0.0)), stacking=m.stacking,
                        kh_fit=c.get("k_h"), kc_fit=c.get("k_c"))


def _percent(x: float) -> str:
    return f"{100 * x:.1f} %" if x < 0.1 else f"{100 * x:.0f} %"


def fit_quality(m: matdb.SoftMaterial) -> str:
    """How well the tool's loss models reproduce the measured losses of a grade (rms / max relative error, in the
    fit range and above it), and up to which B the losses were measured – above, every model extrapolates."""
    from ..materials.lossfit import measured_range

    parts = []
    for key, label in (("bertotti_b", "over B"), ("bertotti", "constant"), ("bertotti_classic", "k_c classical")):
        c = m.loss_models.get(key)
        if not c:
            continue
        txt = f"{label} {_percent(c['rms_rel'])} / {_percent(c['max_rel'])}"
        if c.get("n_out"):
            txt += f" (B ≤ {c['b_max']:g} T), {_percent(c['rms_out'])} / {_percent(c['max_out'])} above"
        if max(c["max_rel"], c.get("max_out", 0.0)) > FIT_WARN:
            txt += " – <b>poor fit</b>"
        parts.append(txt)
    rng = measured_range(m.loss_data)
    if not rng:
        return ""
    picks = []  # the curves nearest to 50 Hz, 400 Hz, 1 kHz and the highest frequency
    for target in (50.0, 400.0, 1000.0, rng[-1][0]):
        f, b = min(rng, key=lambda r: abs(math.log(r[0] / target)))
        if (f, b) not in picks:
            picks.append((f, b))
    meas = ", ".join(f"{b:.2f} T at {f / 1e3:g} kHz" if f >= 1000 else f"{b:.2f} T at {f:g} Hz" for f, b in picks)
    measured = "measured" in m.source.get("kind", "")  # (else: typical values of a generic grade)
    return (f"Fit to the {'measured losses' if measured else 'loss data'} (rms / max error): {'; '.join(parts)}.<br>"
            f"{'Measured' if measured else 'Loss data'} up to {meas} – "
            "above, the loss model extrapolates.")


def _source(m: matdb.SoftMaterial) -> str:
    s = m.source
    text = (f"{m.manufacturer}: {s.get('kind', '')} – loss "
            f"coefficients fitted to these P(B, f); data sheet {os.path.basename(m.datasheet)}")
    quality = fit_quality(m)
    return f"{text}<br>{quality}" if quality else text


@lru_cache(maxsize=1)
def laminations() -> dict[str, Lamination]:
    """The laminations of the material database (with loss data) by id."""
    return {k: Lamination(k, k, _loss_material(m), _source(m), m)
            for k, m in matdb.laminations().items() if m.loss_models}


DEFAULT_LAMINATION = "m330-35a"


def grade_key(grade: str | None) -> str:
    """Database id of a lamination grade value (unknown -> the default)."""
    if grade in laminations() or grade in ("linear", "custom"):
        return grade
    return DEFAULT_LAMINATION


def lamination_choices() -> tuple[tuple[str, str], ...]:
    return (*((k, g.label) for k, g in laminations().items()),
            ("linear", "Linear μr (loss data below)"),
            ("custom", "Custom: B–H curve of a database material + loss data"))


def _sub(m: matdb.SoftMaterial) -> str:
    """Sub-group of a list entry: the alloy for cobalt-iron, else the sheet thickness."""
    if m.grade_class == "CoFe" or m.category == "solid":
        return m.raw.get("trade_name", m.name)
    return f"{m.thickness_mm:.2f} mm"


def _groups(keys: list[str]) -> tuple:
    """((class header, ((sub-group, (ids…)), …) or (ids…)), …) of database materials in list order; a class with
    a single sub-group is not subdivided."""
    mats = matdb.soft_materials()
    out = []
    for c, label in matdb.CLASS_LABELS.items():
        ks = [k for k in keys if mats[k].grade_class == c]
        subs: dict[str, list[str]] = {}
        for k in ks:
            subs.setdefault(_sub(mats[k]), []).append(k)
        if len(subs) > 1:
            order = sorted(subs) if c in ("CoFe", "solid") else list(subs)  # alloys by name, thicknesses ascending
            out.append((label, tuple((s, tuple(subs[s])) for s in order)))
        elif ks:
            out.append((label, tuple(ks)))
    return tuple(out)


def lamination_groups() -> tuple:
    """Groups of the lamination list (M, HP, NO, CoFe with sub-groups) and the own-data entries."""
    return (*_groups(list(laminations())), ("Own data", ("linear", "custom")))


def bh_groups() -> tuple:
    return _groups([k for k, m in matdb.soft_materials().items() if len(m.bh_h) > 1])


def bh_choices() -> tuple[tuple[str, str], ...]:
    """Materials with a B–H curve for the custom lamination (laminations and solid materials)."""
    return tuple((k, m.label) for k, m in matdb.soft_materials().items() if len(m.bh_h) > 1)


def lamination(values: dict, part: str) -> tuple[str | None, float | None, LossMaterial]:
    """``(B–H database id or None, linear μr or None, loss data)`` of the ``part`` ("stator"/"rotor")
    lamination from the Materials values."""
    v = lambda k, d=None: values.get(f"{part}_{k}", d)
    grade = grade_key(v("steel", DEFAULT_LAMINATION))
    common = {"stacking": float(v("stacking", 0.97)), "factor": float(values.get(f"cal_fe_{part}", 1.0))}
    if grade in laminations():
        g = laminations()[grade]
        return g.bh, None, replace(_loss_material(g.material, v("loss_model", DEFAULT_LOSS_MODEL)), **common)
    loss = LossMaterial(f"{part} ({grade})", float(v("thickness", 0.5)), float(v("conductivity", 2.27)),
                        float(v("density", 7650.0)), float(v("p_ref", 3.3)), float(v("b_ref", 1.5)),
                        float(v("f_ref", 50.0)), alpha=float(v("alpha", 2.0)), k_e=float(v("k_e", 0.0)), **common)
    if grade == "linear":
        return None, float(v("mu_r", 4000.0)), loss
    bh = v("bh")
    return (bh if bh in matdb.soft_materials() else DEFAULT_LAMINATION), None, loss


def custom_values(grade: str, part: str) -> dict:
    """Materials values that start a custom lamination of ``part`` from the database grade ``grade``: its B–H curve
    and its loss data in the custom form (thickness, conductivity, density, P_ref at 1.5 T / 50 Hz, and α, k_e of the
    fit with the classical k_c – the structure of the custom model); empty for a grade without loss data."""
    g = laminations().get(grade_key(grade))
    if g is None:
        return {}
    m = g.material
    c = m.loss_models.get("bertotti_classic") or m.loss_models.get("bertotti") or {}
    k = lambda key: f"{part}_{key}"
    return {k("bh"): g.bh, k("thickness"): m.thickness_mm, k("conductivity"): m.conductivity_ms_m,
            k("density"): m.density, k("p_ref"): g.loss.p_ref, k("b_ref"): 1.5, k("f_ref"): 50.0,
            k("alpha"): float(c.get("alpha", 2.0)), k("k_e"): float(c.get("k_e", 0.0))}


def bh_curve(name: str | None, mu_r: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(H [A/m], B [T]) of a database material (or a FEMM library steel), or of a linear material (μr) up to
    2.4 T."""
    if name is None:
        h = np.logspace(0, 6, 200)
        b = MU0 * (mu_r or 1.0) * h
        keep = b <= 2.4
        return h[keep], b[keep]
    m = matdb.soft_materials().get(name)
    if m is not None:
        return m.bh_curve()
    lib = library().get(name)
    if lib is None or not lib.nonlinear:
        return np.zeros(0), np.zeros(0)
    return lib.h, lib.b


def calibrated_curve(h, b, k_h: float) -> tuple[np.ndarray, np.ndarray]:
    """B–H curve with the saturation calibration k_H: the polarisation J = B − μ0·H needs k_H times the field,
    B'(H) = J(H/k_H) + μ0·H – the points (k_H·H, J + μ0·k_H·H). The vacuum part μ0·H is not scaled, so the slope in
    deep saturation stays μ0 and B never exceeds J_s + μ0·H."""
    h, b = np.asarray(h, float), np.asarray(b, float)
    k_h = float(k_h)
    return h * k_h, b - MU0 * h + MU0 * k_h * h


def spec_curve(spec: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(H, B) a FEMM material spec of the model gets (database curve or FEMM library; with the calibration
    ``h_scale`` = k_H, see :func:`calibrated_curve`) from (0, 0); None if the material is linear."""
    name = spec.get("curve") or spec.get("library")
    if not name:
        return None
    h, b = bh_curve(name)
    if len(h) < 2:
        return None
    keep = h > 0
    return calibrated_curve(np.concatenate([[0.0], h[keep]]), np.concatenate([[0.0], b[keep]]),
                            float(spec.get("h_scale", 1.0)))


def iron_spec(name: str, lam_fill: float, h_scale: float = 1.0) -> dict:
    """FEMM material spec of a steel: database materials with their own B–H curve, else the FEMM library entry."""
    key = "curve" if name in matdb.soft_materials() else "library"
    return {key: name, "lam_fill": lam_fill} | ({"h_scale": h_scale} if h_scale != 1.0 else {})


SHAFT_STEEL = "1010 Steel (hot rolled)"  # FEMM library steel: the magnetic shaft


def shaft_choices() -> tuple[tuple[str, str], ...]:
    """Shaft materials: non-magnetic or steel (FEMM's 1010 steel). Solid materials of the database are not
    offered."""
    return (("Air", "Non-magnetic"), (SHAFT_STEEL, "Steel (1010)"))


DEFAULT_MAGNET = "n42"


def magnet_key(grade: str | None) -> str:
    """Database id of a magnet grade value (unknown -> the default)."""
    return grade if grade == "custom" or grade in matdb.magnets() else DEFAULT_MAGNET


def magnet_choices() -> tuple[tuple[str, str], ...]:
    return (*((k, m.label) for k, m in matdb.magnets().items()), ("custom", "Custom (B_r, μr, H_cJ, coefficients)"))


def magnet_groups() -> tuple:
    """Groups of the magnet list: NdFeB by temperature class (N, M, H, SH, …), sub-grouped by the X / Z variants;
    ferrite by standard / raised coercivity."""
    db = matdb.magnets()
    ndfeb = []
    for cls, label in matdb.MAGNET_CLASSES.items():
        subs: dict[str, list[str]] = {}
        for k, m in db.items():
            if m.material == "NdFeB" and m.temperature_class == cls:
                subs.setdefault(matdb.MAGNET_VARIANTS.get(m.variant, m.variant), []).append(k)
        if len(subs) > 1:
            ndfeb.append((label, tuple((v, tuple(ks)) for v, ks in subs.items())))
        elif subs:
            ndfeb.append((label, tuple(next(iter(subs.values())))))
    ferrite = [(label, tuple(k for k, m in db.items() if m.material == "Ferrite" and m.temperature_class == cls))
               for cls, label in matdb.FERRITE_CLASSES.items()]
    out = [(matdb.MAGNET_FAMILIES["NdFeB"], tuple(ndfeb)), (matdb.MAGNET_FAMILIES["Ferrite"], tuple(ferrite))]
    return (*(g for g in out if g[1]), ("Own data", ("custom",)))


def magnet_grades() -> dict:
    """Catalogue data of the database grades by name: ``{"br", "hcb", "hcj", "bhmax", "alpha_br", "alpha_hcj",
    "tw_max", "mu_r"}`` (SI units: T, A/m, J/m³; coefficients in %/K, temperature in °C)."""
    return {m.name: m.grade_dict() for m in matdb.magnets().values()}


def magnet_grade_data(values: dict) -> dict | None:
    """Catalogue data of the selected grade (None for custom)."""
    m = matdb.magnets().get(magnet_key(values.get("magnet")))
    return m.grade_dict() if m else None


def magnet_density(values: dict) -> float:
    """Density [kg/m³] of the selected magnet grade (custom: sintered NdFeB, 7500)."""
    m = matdb.magnets().get(magnet_key(values.get("magnet")))
    return m.density if m else 7500.0


def magnet_conductivity(grade: str | None) -> float | None:
    """Electrical conductivity [MS/m] a magnet grade brings along (None for custom)."""
    m = matdb.magnets().get(magnet_key(grade))
    return m.conductivity_ms_m if m else None


def magnet_properties(values: dict, grade: str | None = None) -> dict | None:
    """Linear magnet of the Materials values: ``{"br_20", "mu_r", "br", "hc", "factor"}`` – ``br`` / ``hc`` at the
    magnet temperature (Operating Point) and with the calibration factor k_Br. Database grades bring their own
    B_r, μr and α(B_r)."""
    grade = magnet_key(grade or values.get("magnet"))
    alpha = float(values.get("magnet_alpha_br", -0.12))
    if grade == "custom":
        mu_r, br20 = float(values.get("magnet_mu_r", 1.05)), float(values.get("magnet_br", 1.25))
    else:
        m = matdb.magnets()[grade]
        mu_r, br20, alpha = m.mu_r, m.br, m.alpha_br
    temp = float(values.get("magnet_temp", 20.0))
    factor = (1.0 + alpha / 100.0 * (temp - 20.0)) * float(values.get("cal_br", 1.0))
    br = br20 * max(factor, 0.0)
    return {"br_20": br20, "mu_r": mu_r, "br": br, "hc": br / (MU0 * mu_r), "factor": factor, "temp": temp}


def magnet_name(grade: str | None) -> str:
    key = magnet_key(grade)
    return "Custom" if key == "custom" else matdb.magnets()[key].name


def magnet_knee(values: dict, grade: str | None = None) -> tuple[float, float]:
    """(knee field H_k = k·H_cJ(T) [A/m], maximum working temperature T_w,max [°C], NaN for custom) of a magnet at
    its temperature – the same data as the demagnetisation check (catalogue values, custom: the inputs)."""
    key = magnet_key(grade or values.get("magnet"))
    m = matdb.magnets().get(key)
    hcj20, a_hcj = ((m.hcj, m.alpha_hcj) if m else (float(values.get("magnet_hcj", 955.0)) * 1e3,
                                                    float(values.get("magnet_alpha_hcj", -0.6))))
    temp = float(values.get("magnet_temp", 20.0))
    hcj = hcj20 * max(1.0 + a_hcj / 100.0 * (temp - 20.0), 0.0)
    return float(values.get("magnet_knee", 0.9)) * hcj, (m.tw_max if m else float("nan"))


def magnet_line(values: dict, grade: str | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Demagnetisation line of a magnet at its temperature (second quadrant): (H [A/m] ≤ 0, B [T], label). The
    linear model holds down to the knee H_k(T) = k·H_cJ(T): the line ends there (or at H_c, B = 0, if the knee lies
    beyond); the label names the knee and warns above the maximum working temperature."""
    grade = grade or values.get("magnet")
    m = magnet_properties(values, grade)
    hk, tw_max = magnet_knee(values, grade)
    label = (f"{magnet_name(grade)} at {m['temp']:g} °C (B_r = {m['br']:.3g} T, H_c = {m['hc'] / 1e3:.0f} kA/m, "
             f"μr = {m['mu_r']:g}")
    end = m["hc"]
    if hk < m["hc"]:
        end = hk
        label += f"; linear down to the knee H_k = {hk / 1e3:.0f} kA/m"
    label += ")"
    if m["factor"] <= 0.0:
        label += " – B_r would be negative at this temperature: set to 0"
    if math.isfinite(tw_max) and m["temp"] > tw_max:
        label += f" – above T_w,max = {tw_max:g} °C"
    h = np.linspace(-end, 0.0, 50)
    return h, MU0 * m["mu_r"] * (h + m["hc"]), label
