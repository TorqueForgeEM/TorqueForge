"""TFM reference machines of Kaiser, Schmid, Parspour (IEMDC 2023): rebuild and compare with Table II.

The paper publishes the main dimensions (pole pairs, air-gap diameter, d_i/d_o, active length), the materials, the
operating point (10 A/mm² rms, fill 0.6, i_q only, 30 rpm) and the results (torque, ripple, losses, efficiency, power
factor, masses), not the inner dimensions of the cores. :func:`torqueforge3d.tfm.params.template` estimates them from
Fig. 1 and the published masses and copper losses.

``--fit``: the uncertain inner dimensions (core widths, I-core chamfer, pole / claw heights, claw shape) are adjusted
(Nelder–Mead on the coarse mesh) so that torque and power factor match Table II – a *reconstruction* consistent with the
published data, not the original geometry. The fitted values are written to ``reference_machines.json`` next to this file; the
comparison (normal mesh, 12 positions per half period) is printed.

    python -m torqueforge3d.tfm.reference_machines [--fit] [--machines is_ui,os_ui,is_cp,os_cp]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from torqueforge3d.tfm.params import PAPER, PAPER_TABLE, TEMPLATES, check, current_for_density, template
from torqueforge3d.tfm.study import compare_paper, run_rotation

FIT_FILE = Path(__file__).parent / "reference_machines.json"


def _stator_total(p: dict) -> float:
    top = p["h_claw"] if p["core"] == "cp" else p["h_pole"]
    return top + p["h_win"] + p["h_back"]


# the free inner dimensions: (key, lower, upper) – in units of the parameter, or relative ("rel:" to another key)
FREE = {
    "ui": (("alpha_U", 0.35, 0.95), ("alpha_I", 0.25, 0.95), ("L_I_top", 0.25, 1.0), ("b_tip", 0.5, 1.3),
           ("h_pole", 2.0, 8.0)),
    "cp": (("alpha_root", 0.5, 1.0), ("alpha_tip", 0.05, 0.9), ("l_claw", 0.6, 0.95), ("h_claw", 1.5, 6.0),
           ("h_cut", 0.0, 0.6)),
}


def apply(p0: dict, x: np.ndarray) -> dict:
    """The parameters with the free values ``x`` (relative ones scaled: L_I_top by L_ph, b_tip by b_leg, l_claw by
    L_ph, h_cut by h_win – the depth of a rectangular side-wall cut-out as wide as the space between the claw roots, 0:
    none –, alpha_tip by alpha_root); the stator back absorbs a change of the pole / claw height."""
    p = dict(p0)
    core = "cp" if p["core"] == "cp" else "ui"
    total = _stator_total(p0)
    for (key, _lo, _hi), v in zip(FREE[core], x, strict=True):
        v = float(v)
        if key == "L_I_top":
            p[key] = v * p["L_ph"]
        elif key == "b_tip":
            p[key] = v * p["b_leg"]
        elif key == "l_claw":
            p[key] = v * p["L_ph"]
        elif key == "h_cut":
            p.update({"cut_shape": "rect", "h_cut": v * p["h_win"], "alpha_cut": 0.0} if v > 0
                     else {"cut_shape": "none"})
        elif key == "alpha_tip":
            p[key] = v * p["alpha_root"]
        else:
            p[key] = v
    top = p["h_claw"] if core == "cp" else p["h_pole"]
    p["h_back"] = total - top - p["h_win"]
    p["current"] = current_for_density(p, 10.0)
    return p


def start(p0: dict) -> np.ndarray:
    core = "cp" if p0["core"] == "cp" else "ui"
    out = []
    for key, lo, hi in FREE[core]:
        v = {"L_I_top": (p0.get("L_I_top") or p0["L_ph"]) / p0["L_ph"], "b_tip": (p0.get("b_tip") or p0["b_leg"]) /
             p0["b_leg"], "l_claw": p0["l_claw"] / p0["L_ph"],
             "h_cut": 0.0 if p0["cut_shape"] == "none" else p0["h_cut"] / p0["h_win"],
             "alpha_tip": p0["alpha_tip"] / p0["alpha_root"]}.get(key, p0.get(key))
        out.append(min(max(float(v), lo), hi))
    return np.array(out)


def fit(key: str, *, maxfev: int = 45, positions: int = 6, log=print) -> dict:
    from scipy.optimize import minimize

    p0 = template(key)
    p0["mesh3d_quality"] = "coarse"
    core = "cp" if p0["core"] == "cp" else "ui"
    bounds = FREE[core]
    lo = np.array([b[1] for b in bounds])
    hi = np.array([b[2] for b in bounds])
    t = PAPER_TABLE[key]
    x0 = start(p0)
    best = {"cost": math.inf}

    def cost(y):
        x = lo + (hi - lo) * np.clip(y, 0.0, 1.0)
        pen = float(np.sum((y - np.clip(y, 0, 1)) ** 2)) * 10
        p = apply(p0, x)
        if check(p) or p["h_back"] < 1.0:
            return 10.0 + pen
        try:
            m = run_rotation(p, positions=positions, psi_pm=False).metrics()
        except Exception as e:  # noqa: BLE001 – a mesh failure at an odd shape: not a candidate
            log(f"   failed: {e}")
            return 10.0 + pen
        c = (m["torque"] / t["T"] - 1) ** 2 + ((m["power_factor"] - t["pf"]) / 0.1) ** 2 * 0.25 + pen
        log(f"   {key} x={np.round(x, 3).tolist()} T={m['torque']:.2f} pf={m['power_factor']:.3f} cost={c:.4f}")
        if c < best["cost"]:
            best.update(cost=c, x=x.tolist(), torque=m["torque"], pf=m["power_factor"])
        return c

    y0 = (x0 - lo) / (hi - lo)
    simplex = [y0] + [np.clip(y0 + 0.25 * np.eye(len(y0))[i] * (1 if y0[i] < 0.6 else -1), 0, 1) for i in range(len(y0))]
    minimize(cost, y0, method="Nelder-Mead", options={"maxfev": maxfev, "initial_simplex": np.array(simplex),
                                                      "xatol": 1e-3, "fatol": 1e-4})
    pfit = apply(template(key), np.array(best["x"]))
    return {"keys": [b[0] for b in bounds], "x": best["x"], "params": {k: pfit[k] for k in
            ("alpha_U", "alpha_I", "L_I_top", "b_tip", "h_pole", "h_back", "alpha_root", "alpha_tip", "l_claw",
             "h_claw", "cut_shape", "h_cut", "alpha_cut", "current") if k in pfit},
            "torque_coarse": best["torque"], "pf_coarse": best["pf"]}


def fitted_template(key: str) -> dict:
    """The template with the fitted inner dimensions of ``reference_machines.json`` (if present)."""
    p = template(key)
    if FIT_FILE.exists():
        data = json.loads(FIT_FILE.read_text())
        if key in data:
            p.update(data[key]["params"])
            p["current"] = current_for_density(p, 10.0)
    return p


def report(keys, fitted: bool) -> str:
    lines = [f"# TFM reference machines – {PAPER}", "",
             ("Model: one phase, one pole pair, 3D (NGSolve, normal mesh), 12 rotor positions per half period, the "
             "three phases by superposition (magnetically independent). Operating point of the paper: 10 A/mm² rms in "
             "the copper (fill 0.6), i_q only, 30 rpm, N42SH at 80 °C; copper at 20 °C, no iron loss."), "",
             ("Inner dimensions **fitted** to torque and power factor of Table II (a reconstruction consistent with the "
              "published data, not the original geometry)." if fitted else
              "Inner dimensions **estimated** from Fig. 1 and the published masses and copper losses."), ""]
    for key in keys:
        p = fitted_template(key) if fitted else template(key)
        t0 = time.time()
        res = run_rotation(p, positions=12)
        label = dict(TEMPLATES)[key]
        lines += [f"## {label}", "", f"({time.time() - t0:.0f} s)", "", "| quantity | model | Table II | deviation |",
                  "|---|---:|---:|---:|"]
        for name, a, b in compare_paper(res):
            lines.append(f"| {name} | {a:.3f} | {b:.3f} | {(a / b - 1) * 100:+.1f} % |")
        m = res.metrics()
        lines += ["", (f"ψ_PM (peak, one phase) {m['psi_pm_peak']:.4f} Wb, ψ_d {m['psi_d']:.4f} Wb, ψ_q {m['psi_q']:.4f} Wb "
                  f"at N = {p['turns']}, Î = {p['current']:.2f} A; R = {m['r_phase']:.3f} Ω."), ""]
        keys_shown = ("alpha_U", "alpha_I", "L_I_top", "b_tip", "h_pole", "h_win", "h_back", "b_leg") if p["core"] != "cp" \
            else ("alpha_root", "alpha_tip", "l_claw", "h_claw", "cut_shape", "h_cut", "h_win", "h_back", "t_wall")
        lines += ["Inner dimensions: " + ", ".join(f"{k} = {p.get(k)}" if not isinstance(p.get(k), float)
                                                   else f"{k} = {p[k]:.3f}" for k in keys_shown), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--machines", default=",".join(k for k, _ in TEMPLATES))
    ap.add_argument("--maxfev", type=int, default=45)
    a = ap.parse_args()
    keys = a.machines.split(",")
    if a.fit:
        data = json.loads(FIT_FILE.read_text()) if FIT_FILE.exists() else {}
        for key in keys:
            print(f"== fit {key}", flush=True)
            data[key] = fit(key, maxfev=a.maxfev, log=lambda s: print(s, flush=True))
            FIT_FILE.write_text(json.dumps(data, indent=1))
    print(report(keys, fitted=FIT_FILE.exists()))


if __name__ == "__main__":
    main()
