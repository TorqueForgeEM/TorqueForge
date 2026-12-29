"""Evaluation of the mesh convergence study (``run_study.py``): figures and a summary table.

    uv run --group 3d python docs/3d/mesh_convergence/analyse.py

Writes ``figures/<machine>_*.png`` and ``summary.json`` (the numbers of the tables in ``docs/3d/MESH_CONVERGENCE.md``).
Reference of every machine and analysis: the finest level (``extra_fine``).

Measures of a torque waveform T(θ) (θ: rotor position over half an electrical period, equally spaced):

* mean T̄ and peak-to-peak ripple ΔT;
* waveform error e = RMS(T − T_ref) relative to |T̄_ref| (load) or to ΔT_ref (open circuit, mean ≈ 0) – how far the
  whole curve is from the reference, position by position;
* harmonics: amplitudes of the electrical orders (the FFT over 180° el. gives the even orders 2, 4, 6, …);
* the amplitudes of the 6th and 12th order (the dominant ripple orders) and their error against the reference.

Both 3D studies reconstruct the positions they do not solve from the winding symmetry, so every waveform is exactly
periodic in 60° el. (only orders 6k): the mesh cannot add odd or non-6k orders, it only changes the 6k amplitudes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
LEVELS = ("coarse", "normal", "fine", "very_fine", "extra_fine")
LABEL = {"coarse": "coarse", "normal": "normal", "fine": "fine", "very_fine": "very fine", "extra_fine": "extra fine (ref.)"}
COLOR = {"coarse": "#CBD5E1", "normal": "#94A3B8", "fine": "#64748B", "very_fine": "#334155", "extra_fine": "#F97316"}
MACHINE = {"afm": "AFM – SSSR 24 slots / 20 poles", "tfm": "TFM – IS-UI-SM, p = 40"}
STUDY = {"rotation": "at load (Î, γ = 0)", "no_load": "open circuit (cogging torque)"}


def load(machine: str, study: str) -> dict:
    out = {}
    for lv in LEVELS:
        f = DATA / f"{machine}_{lv}_{study}.json"
        if f.exists():
            out[lv] = json.loads(f.read_text())
    return out


def spectrum(t: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Electrical orders and amplitudes of a waveform at the equally spaced positions ``theta`` [° el.] (a window of
    180° el. gives the orders 2, 4, …, a whole period 1, 2, …)."""
    n = len(t)
    span = (theta[1] - theta[0]) * n
    c = np.fft.rfft(t - np.mean(t)) / n * 2
    k = np.arange(len(c))
    if n % 2 == 0:
        c[-1] /= 2
    return np.rint(k[1:] * 360.0 / span).astype(int), np.abs(c[1:])


def harmonic(t, theta, order: int) -> float:
    orders, amp = spectrum(np.asarray(t), np.asarray(theta))
    return float(amp[orders == order][0]) if np.any(orders == order) else 0.0


def size(r: dict) -> float:
    return float(r.get("prisms") or 0)


def measures(runs: dict, study: str) -> dict:
    ref = np.asarray(runs["extra_fine"]["torque"]) if "extra_fine" in runs else None
    out = {}
    for lv, r in runs.items():
        t = np.asarray(r["torque"])
        m = {"mean": float(np.mean(t)), "ptp": float(np.ptp(t)), "prisms": size(r), "ndof": r.get("ndof"),
             "seconds": float(r["seconds"]), "h6": harmonic(t, r["theta_el"], 6), "h12": harmonic(t, r["theta_el"], 12)}
        if ref is not None and len(ref) == len(t):
            scale = abs(np.mean(ref)) if study == "rotation" else np.ptp(ref)
            m["scale"] = float(scale)
            m["mean_err_pct"] = 100 * (np.mean(t) - np.mean(ref)) / abs(np.mean(ref)) if study == "rotation" else (
                100 * (np.mean(t) - np.mean(ref)) / np.ptp(ref))
            m["ptp_err_pct"] = 100 * (np.ptp(t) - np.ptp(ref)) / np.ptp(ref)
            m["wave_err_pct"] = 100 * float(np.sqrt(np.mean((t - ref) ** 2))) / scale
            ro, ra = spectrum(ref, np.asarray(runs["extra_fine"]["theta_el"]))
            m["dominant"] = int(ro[np.argmax(ra)])
            m["hdom_err_pct"] = 100 * (harmonic(t, r["theta_el"], m["dominant"]) - float(ra.max())) / float(ra.max())
            for h in ("h6", "h12"):
                ref_h = harmonic(ref, runs["extra_fine"]["theta_el"], int(h[1:]))
                m[h + "_err_pct"] = 100 * (m[h] - ref_h) / ref_h
            orders, amp = spectrum(t, np.asarray(r["theta_el"]))
            m["harmonics"] = {int(o): float(a) for o, a in zip(orders, amp, strict=True) if o <= 72}
        out[lv] = m
    return out


def fig_waveforms(machine: str, runs_l: dict, runs_n: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for ax, runs, study in ((axes[0], runs_l, "rotation"), (axes[1], runs_n, "no_load")):
        for lv in LEVELS:
            if lv in runs:
                r = runs[lv]
                ax.plot(r["theta_el"], r["torque"], color=COLOR[lv], lw=2.0 if lv == "extra_fine" else 1.3,
                        marker="o" if lv == "extra_fine" else None, ms=2.5, label=LABEL[lv])
        ax.set(xlabel="Rotor position [° el.]", ylabel="Torque [Nm]", title=f"{MACHINE[machine]} – {STUDY[study]}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(FIG / f"{machine}_waveforms.png", dpi=130)
    plt.close(fig)


def fig_error(machine: str, runs_l: dict, runs_n: dict) -> None:
    """Deviation T − T_ref position by position."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    for ax, runs, study in ((axes[0], runs_l, "rotation"), (axes[1], runs_n, "no_load")):
        if "extra_fine" not in runs:
            continue
        ref = np.asarray(runs["extra_fine"]["torque"])
        for lv in LEVELS[:-1]:
            if lv in runs:
                ax.plot(runs[lv]["theta_el"], np.asarray(runs[lv]["torque"]) - ref, color=COLOR[lv], lw=1.3,
                        label=LABEL[lv])
        ax.axhline(0, color="#F97316", lw=1)
        ax.set(xlabel="Rotor position [° el.]", ylabel="T − T_ref [Nm]",
               title=f"Deviation from the reference – {STUDY[study]}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(MACHINE[machine])
    fig.savefig(FIG / f"{machine}_deviation.png", dpi=130)
    plt.close(fig)


def fig_convergence(machine: str, ml: dict, mn: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained")
    for ax, m, study in ((axes[0], ml, "rotation"), (axes[1], mn, "no_load")):
        lv = [x for x in LEVELS[:-1] if x in m and "wave_err_pct" in m[x]]
        if not lv:
            continue
        x = [m[v]["prisms"] for v in lv]
        keys = (([("mean_err_pct", "mean torque", "o")] if study == "rotation" else [])
                + [("ptp_err_pct", "peak-to-peak ripple ΔT", "s"), ("wave_err_pct", "waveform error RMS(T − T_ref)", "^"),
                   ("hdom_err_pct", f"amplitude of order {m[lv[0]]['dominant']} (dominant)", "v")])
        for key, lab, mk in keys:
            ax.loglog(x, [max(abs(m[v][key]), 1e-2) for v in lv], marker=mk, label=lab)
        for v, xx in zip(lv, x, strict=True):
            ax.annotate(LABEL[v], (xx, 1e-2), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7,
                        rotation=90)
        ax.set(xlabel="Prisms of the 3D mesh", ylabel="|deviation| from the reference [%]",
               title=STUDY[study] + (" – % of |T̄_ref|" if study == "rotation" else " – % of ΔT_ref"))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle(MACHINE[machine])
    fig.savefig(FIG / f"{machine}_convergence.png", dpi=130)
    plt.close(fig)


def fig_harmonics(machine: str, runs_l: dict, runs_n: dict) -> None:
    """Amplitudes of the orders 6, 12, …, 36 (the only ones a 60° el. periodic waveform has)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    orders = np.arange(6, 37, 6)
    for ax, runs, study in ((axes[0], runs_l, "rotation"), (axes[1], runs_n, "no_load")):
        lvs = [lv for lv in LEVELS if lv in runs]
        w = 0.8 / max(len(lvs), 1)
        for j, lv in enumerate(lvs):
            a = [harmonic(runs[lv]["torque"], runs[lv]["theta_el"], int(o)) for o in orders]
            ax.bar(np.arange(len(orders)) + (j - (len(lvs) - 1) / 2) * w, a, width=w, color=COLOR[lv], label=LABEL[lv])
        ax.set_xticks(np.arange(len(orders)), [str(o) for o in orders])
        ax.set(xlabel="Electrical order of the torque", ylabel="Amplitude [Nm]", title=STUDY[study])
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle(MACHINE[machine] + " – torque harmonics")
    fig.savefig(FIG / f"{machine}_harmonics.png", dpi=130)
    plt.close(fig)


def sensitivity() -> dict:
    """``sensitivity.py``: very_fine with one mesh value refined to extra_fine (open circuit)."""
    out = {}
    for machine in ("afm", "tfm"):
        base = load(machine, "no_load")
        rows = {lv: base[lv] for lv in ("very_fine", "extra_fine") if lv in base}
        for f in sorted(DATA.glob(f"{machine}_vf+*_no_load.json")):
            r = json.loads(f.read_text())
            rows[r["level"]] = r
        if "extra_fine" not in rows:
            continue
        ref = np.asarray(rows["extra_fine"]["torque"])
        print(f"\n{machine} sensitivity (open circuit)")
        out[machine] = {}
        for lv, r in rows.items():
            t = np.asarray(r["torque"])
            m = {"prisms": size(r), "seconds": float(r["seconds"]), "ptp": float(np.ptp(t)),
                 "ptp_err_pct": 100 * (np.ptp(t) - np.ptp(ref)) / np.ptp(ref),
                 "wave_err_pct": 100 * float(np.sqrt(np.mean((t - ref) ** 2))) / np.ptp(ref)}
            out[machine][lv] = m
            print(f"{lv:24s} {m['prisms']:8.0f} {m['seconds']:6.0f} s  ptp {m['ptp']:7.4f}  dptp {m['ptp_err_pct']:6.1f} %"
                  f"  wave {m['wave_err_pct']:6.2f} %")
    return out


def main() -> None:
    FIG.mkdir(exist_ok=True)
    summary = {}
    for machine in ("afm", "tfm"):
        runs_l, runs_n = load(machine, "rotation"), load(machine, "no_load")
        if not runs_l and not runs_n:
            continue
        ml, mn = measures(runs_l, "rotation"), measures(runs_n, "no_load")
        summary[machine] = {"rotation": ml, "no_load": mn}
        fig_waveforms(machine, runs_l, runs_n)
        fig_error(machine, runs_l, runs_n)
        fig_convergence(machine, ml, mn)
        fig_harmonics(machine, runs_l, runs_n)
        for study, m in (("rotation", ml), ("no_load", mn)):
            print(f"\n{machine} {study}")
            print(f"{'level':11s} {'prisms':>8s} {'s':>7s} {'mean':>9s} {'ptp':>8s} {'dmean%':>7s} {'dptp%':>7s} "
                  f"{'wave%':>6s} {'h6':>7s} {'dh6%':>6s} {'h12':>7s} {'dh12%':>6s}")
            for lv in LEVELS:
                if lv in m:
                    v = m[lv]
                    print(f"{lv:11s} {v['prisms']:8.0f} {v['seconds']:7.0f} {v['mean']:9.4f} {v['ptp']:8.4f} "
                          f"{v.get('mean_err_pct', float('nan')):7.2f} {v.get('ptp_err_pct', float('nan')):7.1f} "
                          f"{v.get('wave_err_pct', float('nan')):6.2f} {v['h6']:7.4f} {v.get('h6_err_pct', float('nan')):6.1f} "
                          f"{v['h12']:7.4f} {v.get('h12_err_pct', float('nan')):6.1f}")
    summary["sensitivity"] = sensitivity()
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
