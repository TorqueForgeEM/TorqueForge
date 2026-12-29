"""Load profiles: the operating points of the machine over time, and the losses along them.

A **load profile** is a time series of machine speed and shaft torque (positive torque: motoring, negative:
braking / generating). It comes from

* a **drive cycle** (vehicle speed over time) and a **longitudinal vehicle model**::

      F = m·(1 + λ)·a + m·g·c_r + ½·ρ·c_w·A·v² (+ m·g·sin α on a gradient)

  λ is the rotating-mass factor: the machine rotor reflected to the wheels, n·J·i² / (m·r²) (n machines of inertia J,
  gear ratio i, wheel radius r), plus a factor of its own for wheels and drivetrain. The wheel torque F·r becomes the
  machine torque F·r / (i·η·n) when driving and F·r·η / (i·n) when braking (gear efficiency η), the machine speed
  v / r · i; sampled at the time step (default 1 s = 1 Hz);
* a **duty type** of IEC 60034-1 – S1 continuous, S2 short-time, S3 intermittent periodic, S6 continuous operation
  periodic duty – at a speed and torque of the machine (exact: the segment boundaries are the samples);
* an **imported** load profile (CSV: ``time_s, speed_rpm, torque_Nm``), evaluated at its own samples.

Drive cycles: the standard cycles of :data:`CYCLES` (``cycles/``, the source in the header of every file) or an
imported one (CSV: ``time_s, speed_kmh``). The standard cycles:

* NEDC (UN/ECE R83 Type 1 test): 4 × ECE-15 + EUDC (urban, extra-urban), assembled from the ECE and EUDC speed tables
  of the US EPA dynamometer drive schedules;
* WLTC Class 1, 2, 3a and 3b (WLTP): UN GTR No. 15, Annex 1 (speed tables of Regulation (EU) 2017/1151);
* Artemis Urban, Rural Road, Motorway 130 and Motorway 150 – the Common Artemis Driving Cycles (CADC, ARTEMIS project,
  M. André 2004; speed tables of the Drive Cycles Blockset, Cranfield University, BSD 3-clause licence);
* US EPA dynamometer drive schedules: UDDS, FTP-75, HWFET, US06, SC03, LA92 and NYCC.

:func:`evaluate` interpolates the efficiency maps (motor and generator) along the profile: the losses by component over
time, the energies and the cycle efficiency. Braking torque beyond the generator limit of the
machine goes to the mechanical brake; torque beyond the motor limit cannot be delivered (reported). Samples where the
machine has no operating point at all – above n_max, or beyond the speed the efficiency map reaches within Î_max and
the voltage limit – are not evaluated (never counted as 0 W): their time share is reported first, and the energies
and the cycle efficiency cover the other samples only.
"""

from __future__ import annotations

import csv
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from ..geometry.catalog import Param

G = 9.81  # [m/s²]
CYCLE_DIR = os.path.join(os.path.dirname(__file__), "cycles")
# the standard cycles (file key -> name), in the order of the list
CYCLES: dict[str, str] = {
    "nedc": "NEDC – New European Driving Cycle",
    "wltc3b": "WLTC Class 3b – WLTP, passenger cars (v_max ≥ 120 km/h)",
    "wltc3a": "WLTC Class 3a – WLTP, PMR > 34 W/kg, v_max < 120 km/h",
    "wltc2": "WLTC Class 2 – WLTP, 22 < PMR ≤ 34 W/kg",
    "wltc1": "WLTC Class 1 – WLTP, PMR ≤ 22 W/kg",
    "artemis_urban": "Artemis Urban (CADC)",
    "artemis_rural": "Artemis Rural Road (CADC)",
    "artemis_mw130": "Artemis Motorway 130 (CADC)",
    "artemis_mw150": "Artemis Motorway 150 (CADC)",
    "udds": "UDDS – Urban Dynamometer Driving Schedule (FTP-72)",
    "ftp75": "FTP-75 – Federal Test Procedure",
    "hwfet": "HWFET – Highway Fuel Economy Test",
    "us06": "US06 – Supplemental FTP, aggressive",
    "sc03": "SC03 – Supplemental FTP, air conditioning",
    "la92": "LA92 – Unified Cycle",
    "nycc": "NYCC – New York City Cycle",
}
SOURCES = (("cycle", "Drive cycle + vehicle model"), ("duty", "Duty type (S1, S2, S3, S6)"),
           ("import", "Imported load profile"))
DUTY_TYPES = (("S1", "S1 – continuous running duty"), ("S2", "S2 – short-time duty"),
              ("S3", "S3 – intermittent periodic duty"), ("S6", "S6 – continuous operation periodic duty"))

_on = lambda p: bool(p.get("lp_on"))
_cycle = lambda p: _on(p) and p.get("lp_source", "cycle") == "cycle"
_duty = lambda p: _on(p) and p.get("lp_source", "cycle") == "duty"
_duty_is = lambda *kinds: (lambda p: _duty(p) and p.get("lp_duty", "S1") in kinds)

LOAD_PROFILE_PARAMS: tuple[Param, ...] = (
    Param("lp_on", "Load profile (drive cycle / duty type)", False, "bool",
          help="Operating points over time: the losses along them (energies, cycle efficiency) are evaluated from "
               "the efficiency map, and the profile can be drawn into the torque–speed curve and the efficiency map. "
               "Needs the efficiency map (Analyses) – no extra field run."),
    Param("lp_source", "Load profile from", "cycle", "choice", SOURCES, visible=_on),
    Param("lp_cycle", "Drive cycle", "nedc", "choice", (*CYCLES.items(), ("custom", "Imported drive cycle")),
          visible=_cycle,
          help="Standard drive cycles: <b>NEDC</b> (UN/ECE R83: 4 × ECE-15 + EUDC, from the ECE and EUDC speed "
               "tables of the US EPA); <b>WLTC</b> Class 1, 2, 3a, 3b (WLTP, UN GTR No. 15); <b>Artemis</b> Urban, "
               "Rural Road, Motorway 130 / 150 (Common Artemis Driving Cycles, CADC, ARTEMIS project); the <b>US "
               "EPA</b> dynamometer drive schedules UDDS, FTP-75, HWFET, US06, SC03, LA92 and NYCC. Or an imported "
               "cycle (Import Cycle…: CSV with time [s] and vehicle speed [km/h])."),
    Param("lp_repeat", "Repetitions of the cycle", 1, "int", minimum=1, maximum=100, visible=_cycle),
    Param("lp_mass", "Vehicle mass m [kg]", 1800.0, minimum=1.0, maximum=1e6, visible=_cycle,
          help="Test mass of the vehicle (kerb mass + payload)."),
    Param("lp_lambda", "Rotating-mass factor λ_add (wheels, drivetrain)", 0.04, minimum=0.0, maximum=2.0, step=0.01,
          visible=_cycle,
          help="Rotating-mass factor without the machine: λ = λ_add + n·J·i²/(m·r²), the machine rotor (its inertia J "
               "from the geometry, n machines) reflected to the wheels is added automatically. Typical 0.03 … 0.06 "
               "for wheels, brakes and shafts."),
    Param("lp_cr", "Rolling resistance coefficient c_r", 0.009, minimum=0.0, maximum=0.1, step=0.001, decimals=4,
          visible=_cycle, help="Passenger-car tyres on asphalt: 0.007 … 0.012."),
    Param("lp_cw", "Drag coefficient c_w", 0.28, minimum=0.05, maximum=2.0, step=0.01, visible=_cycle,
          help="Passenger cars 0.22 … 0.35, SUVs 0.35 … 0.45."),
    Param("lp_area", "Frontal area A [m²]", 2.3, minimum=0.1, maximum=20.0, step=0.05, visible=_cycle),
    Param("lp_rho", "Air density ρ [kg/m³]", 1.2, minimum=0.5, maximum=2.0, step=0.01, visible=_cycle),
    Param("lp_grade", "Road gradient [%]", 0.0, minimum=-30.0, maximum=30.0, step=0.5, visible=_cycle),
    Param("lp_wheel", "Dynamic wheel radius r [m]", 0.33, minimum=0.05, maximum=2.0, step=0.005, visible=_cycle),
    Param("lp_ratio", "Gear ratio i (machine / wheel speed)", 9.0, minimum=0.1, maximum=100.0, step=0.1,
          visible=_cycle),
    Param("lp_eta_gear", "Gear efficiency η_gear", 0.97, minimum=0.5, maximum=1.0, step=0.005, visible=_cycle),
    Param("lp_machines", "Driving machines n (equal share)", 1, "int", minimum=1, maximum=8, visible=_cycle,
          help="Machines that drive the vehicle together (e.g. two axles): each one takes 1/n of the wheel torque."),
    Param("lp_duty", "Duty type", "S1", "choice", DUTY_TYPES, visible=_duty,
          help="IEC 60034-1. <b>S1</b>: constant load. <b>S2</b>: constant load for t_on, then at rest. <b>S3</b>: "
               "periodic, load for the duty ratio of every period, at rest in between. <b>S6</b>: periodic, load for "
               "the duty ratio, running without load in between."),
    Param("lp_speed", "Speed n [rpm]", 3000.0, minimum=0.0, maximum=1e6, visible=_duty),
    Param("lp_torque", "Torque T [Nm]", 100.0, minimum=-1e6, maximum=1e6, visible=_duty,
          help="Shaft torque under load (negative: generating)."),
    Param("lp_duration", "Duration [s]", 3600.0, minimum=1.0, maximum=1e7, visible=_duty_is("S1"),
          help="Length of the profile; S1 runs at constant load throughout."),
    Param("lp_on_time", "Time under load t_on [s]", 1800.0, minimum=1.0, maximum=1e7, visible=_duty_is("S2"),
          help="S2: the load time (e.g. 10, 30, 60, 90 min), followed by the rest below."),
    Param("lp_rest", "Rest after the load [s]", 1800.0, minimum=0.0, maximum=1e7, visible=_duty_is("S2")),
    Param("lp_period", "Period of the duty cycle [s]", 600.0, minimum=2.0, maximum=1e6, visible=_duty_is("S3", "S6"),
          help="IEC 60034-1: 10 min unless agreed otherwise."),
    Param("lp_ratio_on", "Cyclic duration factor [%]", 40.0, minimum=1.0, maximum=100.0, step=5.0,
          visible=_duty_is("S3", "S6"), help="Share of the period under load (preferred 15, 25, 40, 60 %)."),
    Param("lp_periods", "Number of periods", 3, "int", minimum=1, maximum=1000, visible=_duty_is("S3", "S6")),
    Param("lp_dt", "Time step [s]", 1.0, minimum=0.01, maximum=60.0, step=0.1, decimals=3, visible=_cycle,
          help="Sampling of the drive cycle (1 s = 1 Hz): the cycle is interpolated linearly onto it – a step coarser "
               "than the cycle data samples it without averaging (noted). Duty types are evaluated exactly at their "
               "segment boundaries, imported load profiles at their own samples."),
)


# ---------------------------------------------------------------------------------------------- drive cycles
@dataclass
class DriveCycle:
    name: str
    time: np.ndarray  # [s], ascending from 0
    speed_kmh: np.ndarray  # vehicle speed [km/h]
    source: str = ""

    @property
    def duration(self) -> float:
        return float(self.time[-1] - self.time[0]) if len(self.time) else 0.0

    @property
    def distance_km(self) -> float:
        return float(np.trapezoid(self.speed_kmh, self.time) / 3600.0) if len(self.time) > 1 else 0.0

    def resampled(self, dt: float = 1.0, repeat: int = 1) -> DriveCycle:
        """Linear interpolation onto a time step ``dt``, repeated ``repeat`` times. The end point is kept exactly: a
        duration that is no multiple of ``dt`` ends with a shorter step."""
        t, v = self.time - self.time[0], self.speed_kmh
        if repeat > 1:
            span = t[-1]
            t = np.concatenate([t[:-1] + k * span for k in range(repeat)] + [[repeat * span]])
            v = np.concatenate([v[:-1]] * repeat + [v[-1:]])
        n = max(math.ceil(t[-1] / dt - 1e-6), 1)
        tt = np.minimum(np.arange(n + 1) * dt, t[-1])
        tt[-1] = t[-1]
        return DriveCycle(self.name, tt, np.interp(tt, t, v), self.source)

    def to_dict(self) -> dict:
        return {"name": self.name, "time": [float(x) for x in self.time],
                "speed_kmh": [float(x) for x in self.speed_kmh], "source": self.source}

    @classmethod
    def from_dict(cls, d: dict) -> DriveCycle:
        return cls(str(d.get("name", "Imported cycle")), np.asarray(d["time"], dtype=float),
                   np.asarray(d["speed_kmh"], dtype=float), str(d.get("source", "")))


# a number with a comma as the decimal separator (semicolon / tab tables), optionally dots between groups of three
# digits as thousands separators: 3,5 · 1.500,25 · 1.500
_COMMA_NUMBER = re.compile(r"^[-+]?(\d+|\d{1,3}(\.\d{3})+)(,\d*)?([eE][-+]?\d+)?$")
_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(\.\d{3})+(,\d*)?([eE][-+]?\d+)?$")
MAX_POINTS = 1_000_000  # samples of a load profile (memory and time of the evaluation in the window)


def _read_table(path: str, need: int, what: str = "") -> tuple[list[str], list[str], np.ndarray]:
    """Comment lines (``#``), the column names and the numbers of the first ``need`` columns of a CSV / text table
    (comma, semicolon or tab). In a table separated by semicolons or tabs a comma is the decimal separator (``3,5`` =
    3.5, as German Excel writes); where the table uses it, a dot between groups of three digits is a thousands
    separator (``1.500,25`` = 1500.25). No row is skipped silently: a row after the column names that cannot be read
    completely (text, an empty field, ``nan`` / ``inf``, a missing column) raises ValueError naming its line."""
    name = os.path.basename(path)
    comments, lines = [], []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for k, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                comments.append(s.lstrip("# ").strip())
                continue
            semi = ";" in s or "\t" in s
            parts = [x.strip() for x in re.split(r"[;\t]" if semi else ",", s)]
            while parts and parts[-1] == "":  # separators at the end of the line (spreadsheet exports)
                parts.pop()
            lines.append((k, s, semi, parts))
    # does the table write decimal commas? Then a dot can only be a thousands separator.
    comma = any(semi and any("," in x and _COMMA_NUMBER.match(x) for x in parts[:need])
                for _k, _s, semi, parts in lines)

    def number(x: str, semi: bool):
        """The value of a field (None: not a number)."""
        if semi:
            if "." in x and comma:
                if not _THOUSANDS.match(x):
                    return None  # a decimal point in a table of decimal commas: ambiguous
                x = x.replace(".", "")
            x = x.replace(",", ".")
        try:
            return float(x)
        except ValueError:
            return None

    header, rows = [], []
    for k, s, semi, parts in lines:
        fields = parts[:need]
        values = [number(x, semi) if x else None for x in fields]
        if not rows and all(v is None for v in values):  # the column names (and a units row) above the numbers
            header = header or parts
            continue
        reason = ""
        if len(fields) < need:
            reason = f"{need} columns needed" + (f" ({what})" if what else "") + f", the row has {len(fields)}"
        elif any(x == "" for x in fields):
            reason = f"empty field in column {fields.index('') + 1}"
        elif any(v is None for v in values):
            bad = fields[[v is None for v in values].index(True)]
            reason = (f"'{bad}' has a decimal point in a table of decimal commas"
                      if semi and comma and re.fullmatch(r"[-+]?\d*\.\d+", bad) else f"'{bad}' is not a number")
        elif not all(math.isfinite(v) for v in values):
            reason = f"'{fields[[not math.isfinite(v) for v in values].index(True)]}' is not a finite number"
        if reason:
            row = s if len(s) <= 60 else s[:57] + "…"
            raise ValueError(f"{name}, line {k}: {reason} – “{row}”. Correct the row (no row is skipped).")
        rows.append(values)
    return comments, header, np.array(rows, dtype=float).reshape(len(rows), need)


def read_cycle(key_or_path: str) -> DriveCycle:
    """A standard cycle (key of :data:`CYCLES`) or a CSV file: time [s] and vehicle speed [km/h] (the first two
    columns; a column named ``mph`` / ``m/s`` in its header is converted)."""
    path = os.path.join(CYCLE_DIR, f"{key_or_path}.csv") if key_or_path in CYCLES else key_or_path
    comments, header, a = _read_table(path, 2, "time [s], speed [km/h]")
    order = np.argsort(a[:, 0], kind="stable")
    t, v = a[order, 0], a[order, 1]
    keep = np.r_[True, np.diff(t) > 0] if len(t) else np.zeros(0, dtype=bool)  # a repeated time: the first row
    t, v = t[keep], v[keep]
    if len(t) < 2:
        raise ValueError(f"{os.path.basename(path)}: needs two columns (time [s], speed [km/h]) and at least two rows "
                         f"with different times ({len(a)} row(s), {len(t)} different time(s)).")
    unit = (header[1].lower() if len(header) > 1 else "")
    if re.search(r"(?<!k)mph|mi/h|miles", unit):  # (not "kmph")
        v = v * 1.609344
    elif "m/s" in unit:
        v = v * 3.6
    if (v < -1e-9).any():
        raise ValueError(f"{os.path.basename(path)}: negative vehicle speeds (reverse driving) are not supported.")
    name = CYCLES.get(key_or_path) or (comments[0] if comments else os.path.splitext(os.path.basename(path))[0])
    source = next((c.split(":", 1)[1].strip() for c in comments if c.lower().startswith("source")), path)
    return DriveCycle(name, t - t[0], np.maximum(v, 0.0), source)


def write_cycle(path: str, cycle: DriveCycle) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {cycle.name}\n")
        if cycle.source:
            fh.write(f"# source: {cycle.source}\n")
        w = csv.writer(fh)
        w.writerow(["time_s", "speed_kmh"])
        for t, v in zip(cycle.time, cycle.speed_kmh, strict=True):
            w.writerow([f"{t:g}", f"{v:.4g}"])


# ---------------------------------------------------------------------------------------------- electrical limit
def electrical_limit_torque(speed_rpm, s_max: float, t_cur: float | None = None) -> np.ndarray:
    """The electrical limit of the machine as torque over speed, as in the torque–speed graph: the apparent power of
    the phase windings S = 3/2·Û·Î as mechanical power (cos φ = 1, no losses), capped at the torque at Î ``t_cur``
    (None: not known – the power limit alone)."""
    omega = np.abs(np.asarray(speed_rpm, dtype=float)) * math.pi / 30.0
    with np.errstate(divide="ignore"):
        t = np.where(omega > 0, s_max / np.maximum(omega, 1e-300), np.inf)
    return np.minimum(t, t_cur) if t_cur is not None and math.isfinite(t_cur) else t


def electrical_check(profile, s_max: float, t_cur: float | None = None) -> dict:
    """The samples of ``profile`` beyond the electrical limit (:func:`electrical_limit_torque`, motoring and braking
    alike): ``mask``, ``time`` [s] spent there, ``p_peak`` the largest shaft power [W] and ``s_max``."""
    lim = electrical_limit_torque(profile.speed_rpm, s_max, t_cur)
    mask = np.abs(profile.torque) > lim * (1 + 1e-9)
    return {"mask": mask, "time": float(profile.dt[mask].sum()), "p_peak": float(np.max(np.abs(profile.power),
                                                                                      initial=0.0)),
            "s_max": float(s_max), "t_cur": t_cur}


# ---------------------------------------------------------------------------------------------- load profiles
@dataclass
class LoadProfile:
    """Machine operating points over time (one machine)."""

    name: str
    time: np.ndarray  # [s]
    speed_rpm: np.ndarray  # machine speed (≥ 0)
    torque: np.ndarray  # shaft torque [Nm]: > 0 motoring, < 0 braking
    source: str = "import"  # "cycle" | "duty" | "import"
    notes: list[str] = field(default_factory=list)
    vehicle_speed_kmh: np.ndarray | None = None  # drive cycle: the vehicle
    forces: dict[str, np.ndarray] | None = None  # drive cycle: wheel force components [N]
    distance_km: float | None = None
    machines: int = 1  # drive cycle: the machines that share the wheel torque (the profile is that of one of them)
    vehicle: list | None = None  # drive cycle: the vehicle and cycle data it was built with (name, value, unit)

    @property
    def dt(self) -> np.ndarray:
        """Duration of every sample (trapezoidal weights) [s]."""
        t = self.time
        if len(t) < 2:
            return np.ones(len(t))
        d = np.diff(t)
        return np.r_[d[0] / 2, (d[:-1] + d[1:]) / 2, d[-1] / 2]

    @property
    def duration(self) -> float:
        return float(self.time[-1] - self.time[0]) if len(self.time) else 0.0

    @property
    def power(self) -> np.ndarray:
        """Mechanical shaft power [W]."""
        return self.torque * self.speed_rpm * math.pi / 30.0

    def rms_torque(self) -> float:
        w = self.dt
        return float(math.sqrt(np.sum(w * self.torque**2) / max(np.sum(w), 1e-12)))

    def to_dict(self) -> dict:
        return {"name": self.name, "time": [float(x) for x in self.time],
                "speed_rpm": [float(x) for x in self.speed_rpm], "torque": [float(x) for x in self.torque]}

    @classmethod
    def from_dict(cls, d: dict) -> LoadProfile:
        return cls(str(d.get("name", "Imported load profile")), np.asarray(d["time"], dtype=float),
                   np.asarray(d["speed_rpm"], dtype=float), np.asarray(d["torque"], dtype=float), "import")


def read_profile(path: str) -> LoadProfile:
    """A load profile from CSV: time [s], speed [rpm], torque [Nm] (the first three columns). Negative speeds (the
    reverse direction) are mirrored with their torque – the quadrant (motoring T·n > 0, generating T·n < 0) stays.
    Two rows with the same time are a step (the value before and after it) and are both kept; the profile is
    evaluated at its own samples."""
    comments, _header, a = _read_table(path, 3, "time [s], speed [rpm], torque [Nm]")
    order = np.argsort(a[:, 0], kind="stable")
    a = a[order]
    if a.shape[0] < 2 or a[-1, 0] <= a[0, 0]:
        raise ValueError(f"{os.path.basename(path)}: needs three columns (time [s], speed [rpm], torque [Nm]) and "
                         "at least two rows over a time span.")
    if a.shape[0] > MAX_POINTS:
        raise ValueError(f"{os.path.basename(path)}: {a.shape[0]:,} rows – more than {MAX_POINTS:,} samples. Thin the "
                         "profile out (e.g. a coarser logging rate) before importing it.")
    name = comments[0] if comments else os.path.splitext(os.path.basename(path))[0]
    sign = np.where(a[:, 1] < 0, -1.0, 1.0)
    return LoadProfile(name, a[:, 0] - a[0, 0], np.abs(a[:, 1]), sign * a[:, 2], "import")


def _column_name(key: str, unit: str) -> str:
    """CSV column name of a quantity: its key and unit (``speed_rpm``, ``vehicle_speed_km_h``, ``eta_pct``)."""
    u = (unit or "").strip()
    if u in ("", "-"):
        return key
    u = (u.replace("%", "pct").replace("°", "deg").replace("²", "2").replace("³", "3").replace("·", "")
         .replace("/", "_").replace(" ", "").replace("Ω", "Ohm"))
    return f"{key}_{u}"


def write_profile(path: str, profile: LoadProfile, res=None, keys=None) -> None:
    """The load profile as CSV: time and – ``keys`` (:func:`export_quantities`, in that order) – the quantities over
    it; ``res`` (the losses along it) for the quantities of the efficiency map. Without ``keys``: time, speed, torque
    (the columns :func:`read_profile` reads back). Values that do not exist at a sample (NaN) are empty fields."""
    if keys is None:
        keys, res = ["speed", "torque"], None  # (the torque demanded: the profile itself)
    header, columns, about = profile_table(profile, res, keys)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {profile.name}\n")
        fh.writelines(f"# {note}\n" for note in profile.notes)
        if len(header) > 1:
            fh.write("# " + "; ".join(about) + "\n")
        w = csv.writer(fh)
        w.writerow(header)
        for i in range(len(profile.time)):
            # exact (repr): "%g" merged times from 100000 s on
            w.writerow(["" if not math.isfinite(v := float(c[i])) else v for c in columns])


def profile_table(profile, res=None, keys=None, extra=None) -> tuple[list[str], list[np.ndarray], list[str]]:
    """Time and the quantities ``keys`` (:func:`export_quantities`; None: all of them) over ``profile`` as columns:
    ``(column names, columns, "name: label [unit]" per quantity)`` – the CSV of :func:`write_profile` and the table
    load_profile of the results export. ``extra``: as :func:`export_quantities`."""
    qs = export_quantities(profile, res, extra)
    keys = list(qs) if keys is None else list(keys)
    unknown = [k for k in keys if k not in qs]
    if unknown:
        raise KeyError(f"Not a quantity of this load profile: {', '.join(unknown)}")
    names = {"speed": "speed_rpm", "torque": "torque_Nm", "torque_demand": "torque_demand_Nm"}
    header = [names.get(k, _column_name(k, qs[k][1])) for k in keys]
    about = [f"{h}: {qs[k][0]}" + (f" [{qs[k][1]}]" if qs[k][1] not in ("", "-") else "")
             for h, k in zip(header, keys, strict=True)]
    return (["time_s", *header],
            [np.asarray(profile.time, dtype=float), *(export_series(profile, res, k, extra) for k in keys)], about)


def resample_profile(profile: LoadProfile, dt: float) -> LoadProfile:
    """A profile on the time step ``dt`` (linear interpolation, point sampling – a profile sampled finer than ``dt``
    loses its detail). The losses are evaluated on the samples of an imported profile itself (:func:`profile_of`)."""
    t = profile.time
    n = max(int(np.rint((t[-1] - t[0]) / dt)), 1)
    tt = t[0] + np.linspace(0.0, n * dt, n + 1)
    return LoadProfile(profile.name, tt - tt[0], np.interp(tt, t, profile.speed_rpm), np.interp(tt, t, profile.torque),
                       profile.source, list(profile.notes))


def rotating_mass_factor(values: dict, inertia: float) -> float:
    """λ = λ_add + n·J·i² / (m·r²): the machine rotors reflected to the wheels plus wheels and drivetrain."""
    m, r, i = float(values["lp_mass"]), float(values["lp_wheel"]), float(values["lp_ratio"])
    n = max(int(values.get("lp_machines", 1)), 1)
    return float(values.get("lp_lambda", 0.0)) + n * max(float(inertia), 0.0) * i * i / (m * r * r)


def vehicle_profile(cycle: DriveCycle, values: dict, inertia: float = 0.0) -> LoadProfile:
    """The load profile of one machine for ``cycle`` with the vehicle of ``values`` (``lp_*`` keys) and the rotor
    inertia ``inertia`` [kg·m²] of the machine."""
    dt = float(values.get("lp_dt", 1.0))
    repeat = int(values.get("lp_repeat", 1))
    points = math.ceil(cycle.duration * max(repeat, 1) / dt - 1e-6) + 1
    if points > MAX_POINTS:
        raise ValueError(f"The load profile would have {points:,} points ({cycle.duration * max(repeat, 1):.0f} s at a "
                         f"time step of {dt:g} s) – more than {MAX_POINTS:,}: raise the time step or lower the "
                         "repetitions.")
    cyc = cycle.resampled(dt, repeat)
    t, v = cyc.time, cyc.speed_kmh / 3.6
    a = np.gradient(v, t) if len(t) > 1 else np.zeros_like(v)
    m, r, i = float(values["lp_mass"]), float(values["lp_wheel"]), float(values["lp_ratio"])
    eta = float(values.get("lp_eta_gear", 1.0))
    n_m = max(int(values.get("lp_machines", 1)), 1)
    lam = rotating_mass_factor(values, inertia)
    alpha = math.atan(float(values.get("lp_grade", 0.0)) / 100.0)
    moving = v > 1e-6
    forces = {
        "inertia": m * (1 + lam) * a,
        "rolling": np.where(moving, m * G * float(values["lp_cr"]) * math.cos(alpha), 0.0),
        "aerodynamic": 0.5 * float(values["lp_rho"]) * float(values["lp_cw"]) * float(values["lp_area"]) * v**2,
        "gradient": np.where(moving, m * G * math.sin(alpha), 0.0),
    }
    f = sum(forces.values())
    t_wheel = f * r
    torque = np.where(t_wheel >= 0, t_wheel / (i * eta * n_m), t_wheel * eta / (i * n_m))
    speed = v / r * i * 30.0 / math.pi
    notes = [f"{cycle.name}" + (f" × {int(values.get('lp_repeat', 1))}" if int(values.get("lp_repeat", 1)) > 1 else "")
             + f": {cyc.duration:.0f} s, {cyc.distance_km:.2f} km, v_max = {cyc.speed_kmh.max():.0f} km/h",
             f"Vehicle: m = {m:g} kg, λ = {lam:.4f} (incl. machine rotor{'s' if n_m > 1 else ''}), c_r = "
             f"{values['lp_cr']:g}, c_w·A = {float(values['lp_cw']) * float(values['lp_area']):.3g} m², r = {r:g} m, "
             f"i = {i:g}, η_gear = {eta:g}" + (f", {n_m} machines" if n_m > 1 else "")
             + (f", gradient {values['lp_grade']:g} %" if float(values.get("lp_grade", 0.0)) else "")]
    raster = float(np.min(np.diff(cycle.time))) if len(cycle.time) > 1 else dt
    if dt > raster * (1 + 1e-6):
        notes.append(f"Time step {dt:g} s is coarser than the cycle data ({raster:g} s): the cycle is sampled at "
                     f"it, not averaged – v_max {cyc.speed_kmh.max():.0f} instead of {cycle.speed_kmh.max():.0f} km/h, "
                     f"{cyc.distance_km:.2f} instead of {cycle.distance_km * max(repeat, 1):.2f} km. Use a time step "
                     f"of at most {raster:g} s.")
    vehicle = [
        ("Drive cycle", cycle.name, ""), ("Repetitions of the cycle", max(repeat, 1), ""), ("Time step", dt, "s"),
        ("Duration", cyc.duration, "s"), ("Distance", cyc.distance_km, "km"),
        ("Maximum vehicle speed v_max", float(cyc.speed_kmh.max(initial=0.0)), "km/h"),
        ("Vehicle mass m", m, "kg"), ("Rotating-mass factor λ_add (wheels, drivetrain)", float(values.get("lp_lambda", 0.0)), ""),
        ("Rotor inertia of one machine J", max(float(inertia), 0.0), "kg·m²"),
        ("Rotating-mass factor λ (λ_add + machine rotors)", lam, ""),
        ("Rolling resistance coefficient c_r", float(values["lp_cr"]), ""),
        ("Drag coefficient c_w", float(values["lp_cw"]), ""), ("Frontal area A", float(values["lp_area"]), "m²"),
        ("Air density ρ", float(values["lp_rho"]), "kg/m³"), ("Road gradient", float(values.get("lp_grade", 0.0)), "%"),
        ("Dynamic wheel radius r", r, "m"), ("Gear ratio i (machine / wheel speed)", i, ""),
        ("Gear efficiency η_gear", eta, ""), ("Driving machines n (equal share)", n_m, ""),
        ("Gravitational acceleration g", G, "m/s²")]
    return LoadProfile(cycle.name, t, speed, torque, "cycle", notes, cyc.speed_kmh, forces, cyc.distance_km, n_m,
                       vehicle)


def duty_profile(values: dict) -> LoadProfile:
    """The load profile of a duty type (``lp_duty``: S1, S2, S3, S6) at speed ``lp_speed`` and torque ``lp_torque``:
    exact, two samples per segment (its start and its end; a step between two segments is two samples at the same
    time) – the durations are those entered, whatever the time step, and a long duty is a few points."""
    kind = values.get("lp_duty", "S1")
    n, tq = float(values["lp_speed"]), float(values["lp_torque"])
    if kind == "S1":
        segments = [(float(values["lp_duration"]), n, tq)]
    elif kind == "S2":
        segments = [(float(values["lp_on_time"]), n, tq), (float(values["lp_rest"]), 0.0, 0.0)]
    else:
        period, share = float(values["lp_period"]), float(values["lp_ratio_on"]) / 100.0
        rest = (0.0, 0.0) if kind == "S3" else (n, 0.0)  # S3: at rest, S6: running without load
        segments = [(period * share, n, tq), (period * (1 - share), *rest)] * int(values["lp_periods"])
    segments = [s for s in segments if s[0] > 0]
    seg = np.array(segments, dtype=float).reshape(-1, 3)
    ends = np.cumsum(seg[:, 0])
    total = float(ends[-1])
    t = np.column_stack([ends - seg[:, 0], ends]).ravel()
    t[0] = 0.0
    speed, torque = np.repeat(seg[:, 1], 2), np.repeat(seg[:, 2], 2)
    label = dict(DUTY_TYPES)[kind]
    return LoadProfile(label, t, speed, torque, "duty", [f"{label}: n = {n:g} rpm, T = {tq:g} Nm, {total:.0f} s"])


def profile_of(values: dict, data: dict | None, inertia: float = 0.0) -> LoadProfile | None:
    """The load profile of the inputs (``values``: the ``load_profile`` section, ``data``: imported cycle and
    profile), None while it is off. Raises ValueError with the reason if it cannot be built."""
    if not values.get("lp_on"):
        return None
    data = data or {}
    src = values.get("lp_source", "cycle")
    if src == "duty":
        return duty_profile(values)
    if src == "import":
        if not data.get("profile"):
            raise ValueError("No load profile imported yet (Import Profile…).")
        prof = LoadProfile.from_dict(data["profile"])
        if len(prof.time) > MAX_POINTS:
            raise ValueError(f"The imported load profile has {len(prof.time):,} samples – more than {MAX_POINTS:,}. "
                             "Import a thinned-out profile.")
        prof.notes.append(f"Imported: {len(prof.time)} samples over {prof.duration:.0f} s, evaluated at these samples "
                          "(the time step applies to drive cycles only)")
        return prof
    key = values.get("lp_cycle", "nedc")
    if key == "custom":
        if not data.get("cycle"):
            raise ValueError("No drive cycle imported yet (Import Cycle…).")
        cycle = DriveCycle.from_dict(data["cycle"])
    else:
        cycle = read_cycle(key)
    return vehicle_profile(cycle, values, inertia)


# ---------------------------------------------------------------------------------------------- losses along it
LOSS_KEYS = ("p_loss", "p_cu", "p_field", "p_fe", "p_pm", "p_sleeve", "p_wedge", "p_fw")
LOSS_LABELS = {"p_cu": "Stator copper", "p_field": "Field copper", "p_fe": "Iron", "p_pm": "Magnets",
               "p_sleeve": "Sleeve", "p_wedge": "Wedges", "p_fw": "Friction, windage"}


# speed-dependent quantities of an operating point (efficiency map): the iron-loss components with their exponent of
# the speed (hysteresis ∝ n, eddy currents ∝ n², excess ∝ n^1.5), the rotor eddy currents ∝ n²
_SPEED_EXPONENT = {"p_hyst": 1.0, "p_eddy": 2.0, "p_excess": 1.5, "p_pm": 2.0, "p_sleeve": 2.0, "p_wedge": 2.0,
                   "p_cu_ac": 2.0}
_STATOR_SPLIT = ("p_hyst_stator", "p_eddy_stator", "p_excess_stator")  # (efficiency.HIDDEN_QUANTITIES)
_VOLTAGE_KEYS = ("voltage", "voltage_ll", "load_angle", "power_factor")


class _MapInterp:
    """Interpolation in an efficiency map: per speed column in the torque (the valid grid points plus the operating
    point on the envelope), then linearly between the speed columns. NaN where a column has no operating point at that
    torque (outside the operating range of the map – the samples there are not evaluated). Below the first speed column
    the operating point of the first column, its speed-dependent quantities at the actual speed (exact for that
    operating point: iron losses by component, rotor eddy currents ∝ n², the voltage from its flux linkage) – no iron
    losses at standstill. The columns of every quantity are prepared once and reused."""

    def __init__(self, em):
        self.em = em
        self.speeds, self.env = np.asarray(em.speed_rpm, dtype=float), np.asarray(em.envelope, dtype=float)
        self._cols: dict[str, list | None] = {}
        self.t_tol = 1e-9 * max(float(np.max(np.abs(em.torque), initial=0.0)), 1.0)

    def envelope(self, n: np.ndarray) -> np.ndarray:
        s, e = np.r_[0.0, self.speeds], np.r_[self.env[0], self.env]
        return np.interp(n, s, e, right=np.nan)

    def reach(self) -> float:
        """The highest speed column with an operating point (0: none)."""
        z = self.em.data.get("p_loss")
        ok = np.isfinite(z).any(axis=0) if z is not None else self.env > 0
        return float(self.speeds[ok].max()) if ok.any() else 0.0

    def _columns(self, key: str):
        """Per speed column the torques and values of ``key`` (None: not a quantity of the map)."""
        if key not in self._cols:
            em = self.em
            z, edge = em.data.get(key), em.edge.get(key)
            cols = None
            if z is not None:
                cols = []
                for j in range(len(self.speeds)):
                    ok = np.isfinite(z[:, j])
                    tt, zz = em.torque[ok], z[ok, j]
                    if edge is not None and np.isfinite(edge[j]) and (not len(tt) or em.envelope[j] > tt[-1] + 1e-12):
                        tt, zz = np.r_[tt, em.envelope[j]], np.r_[zz, edge[j]]
                    cols.append((tt, zz))
            self._cols[key] = cols
        return self._cols[key]

    def _column(self, key: str, j: int, tq: np.ndarray) -> np.ndarray:
        tt, zz = self._columns(key)[j]
        if not len(tt):
            return np.full(len(tq), np.nan)
        out = np.interp(tq, tt, zz)
        if tt[0] > self.t_tol:  # the column has no operating point below its lowest valid torque
            out = np.where(tq < tt[0] - self.t_tol, np.nan, out)
        return out

    def values(self, keys, n: np.ndarray, tq: np.ndarray) -> dict[str, np.ndarray]:
        """``keys`` at the speeds ``n`` [rpm] and torques ``tq`` (magnitudes, of the map's torque axis)."""
        n, tq = np.asarray(n, dtype=float), np.asarray(tq, dtype=float)
        s = self.speeds
        x = np.clip(n, s[0], s[-1])
        j1 = np.clip(np.searchsorted(s, x), 1, len(s) - 1) if len(s) > 1 else np.zeros(len(n), dtype=int)
        j0 = np.maximum(j1 - 1, 0)
        w = (x - s[j0]) / np.maximum(s[j1] - s[j0], 1e-12)
        order = np.argsort(j0, kind="stable")  # the samples by their speed interval: every column once
        bounds = np.searchsorted(j0[order], np.arange(len(s) + 1))
        low = n < s[0]
        need = set(keys)
        if low.any():  # what the operating point of the first column at a lower speed is computed from
            if need & {"p_fe", "p_loss", "p_stator", "p_rotor", "p_mech", "p_in", "eta"}:
                need |= {"p_hyst", "p_eddy", "p_excess", "p_pm", "p_sleeve", "p_wedge", "p_cu", "p_field", "p_loss",
                         *[k for k in (*_STATOR_SPLIT, "p_fw") if k in self.em.data]}
            if need & set(_VOLTAGE_KEYS):
                need |= {"voltage", "load_angle", "i_d", "i_q"}
        raw = {}
        for key in need:
            if self._columns(key) is None:
                raw[key] = np.zeros(len(n))
                continue
            v0, v1 = np.full(len(n), np.nan), np.full(len(n), np.nan)
            for j in range(len(s)):
                idx = order[bounds[j]:bounds[j + 1]]
                if len(idx):
                    v0[idx] = self._column(key, j, tq[idx])
                    v1[idx] = self._column(key, int(j1[idx[0]]), tq[idx])
            raw[key] = (1 - w) * v0 + w * v1
        if low.any():
            raw = self._low_speed(raw, n, tq, low)
        return {k: raw[k] for k in keys}

    def __call__(self, key: str, n: np.ndarray, tq: np.ndarray) -> np.ndarray:
        return self.values((key,), n, tq)[key]

    def _low_speed(self, raw: dict, n: np.ndarray, tq: np.ndarray, low: np.ndarray) -> dict:
        """Below the first speed column: the operating point of the first column at the actual speed."""
        em, out = self.em, dict(raw)
        r = np.where(low, n / self.speeds[0], 1.0)
        for k, a in _SPEED_EXPONENT.items():
            if k in raw:
                out[k] = np.where(low, raw[k] * r**a, raw[k])
        comp = ("p_hyst", "p_eddy", "p_excess")
        if all(k in raw for k in (*comp, "p_cu", "p_field", "p_pm", "p_sleeve", "p_wedge", "p_loss")):
            fe = out["p_hyst"] + out["p_eddy"] + out["p_excess"]
            total = out["p_cu"] + out["p_field"] + fe + out["p_pm"] + out["p_sleeve"] + out["p_wedge"]
            fw_model = getattr(em, "friction", None)
            if "p_fw" in raw and fw_model is not None:  # the mechanical losses at the actual speed
                out["p_fw"] = np.where(low, fw_model.power(n), raw["p_fw"])
                total = total + out["p_fw"]
            if "p_fe" in raw:
                out["p_fe"] = np.where(low, fe, raw["p_fe"])
            out["p_loss"] = np.where(low, total, raw["p_loss"])
            # the stator share of the iron losses by component
            st = sum(raw[k] * r**_SPEED_EXPONENT[c] for k, c in zip(_STATOR_SPLIT, comp, strict=True))
            if "p_stator" in raw:
                out["p_stator"] = np.where(low, out["p_cu"] + st, raw["p_stator"])
            if "p_rotor" in raw:
                fw = out["p_fw"] if "p_fw" in raw and fw_model is not None else 0.0
                out["p_rotor"] = np.where(low, total - fw - out["p_cu"] - st, raw["p_rotor"])
            pm = tq * n * math.pi / 30.0
            loss = out["p_loss"]
            if em.generator:  # braking: the electrical power fed back is P_mech − losses
                el = pm - loss
                vals = {"p_mech": -pm / 1e3, "p_in": -el / 1e3,
                        "eta": np.divide(100 * el, pm, out=np.zeros(len(n)), where=pm > 0)}
            else:
                vals = {"p_mech": pm / 1e3, "p_in": (pm + loss) / 1e3,
                        "eta": np.divide(100 * pm, pm + loss, out=np.zeros(len(n)), where=pm > 0)}
            for k, v in vals.items():
                if k in raw:
                    out[k] = np.where(low, v, raw[k])
        if any(k in raw for k in _VOLTAGE_KEYS):
            # the voltage of the operating point v = R·i + jω·ψ (motor form; generator: −R, i_q and δ mirrored): ψ
            # from its voltage at the first column, then the voltage at the speed ratio r
            from ..winding import line_voltage_factor

            sign = -1.0 if em.generator else 1.0
            r_v = sign * float(em.r_phase)
            i_d, i_q, d = raw["i_d"], sign * raw["i_q"], np.radians(sign * raw["load_angle"])
            v_d, v_q = -raw["voltage"] * np.sin(d), raw["voltage"] * np.cos(d)
            v_d, v_q = r_v * i_d * (1 - r) + r * v_d, r_v * i_q * (1 - r) + r * v_q
            volt = np.hypot(v_d, v_q)
            vals = {"voltage": volt, "voltage_ll": volt * line_voltage_factor(em.connection) / math.sqrt(2),
                    "load_angle": sign * np.degrees(np.arctan2(-v_d, v_q)),
                    # no stator current (or no voltage): no phase angle, cos φ undefined (as in the map)
                    "power_factor": np.where((np.hypot(i_d, i_q) > 1e-6 * max(float(em.i_max), 1e-12))
                                             & (volt > 0), sign * np.cos(np.arctan2(v_q, v_d)
                                                                         - np.arctan2(i_q, i_d)), np.nan)}
            for k, v in vals.items():
                if k in raw:
                    out[k] = np.where(low, v, raw[k])
        return out


@dataclass
class ProfileResult:
    """The losses along a load profile (arrays per sample) and the energies. Samples without an operating point of the
    machine (``infeasible``) are NaN in the torque, the powers, the current and the losses."""

    profile: LoadProfile
    torque: np.ndarray  # torque of the machine [Nm] (limited to its envelopes)
    losses: dict[str, np.ndarray]  # LOSS_KEYS -> [W]
    p_mech: np.ndarray  # shaft power of the machine [W] (> 0 motoring)
    p_el: np.ndarray  # electrical input power [W] (< 0 generating)
    p_brake: np.ndarray  # mechanical brake (at the machine shaft) [W], ≥ 0
    current: np.ndarray  # phase current Î [A]
    short: np.ndarray  # bool: the motor torque demanded exceeds the envelope (not delivered)
    over_speed: np.ndarray  # bool: above the speed range of the map (n_max) – not evaluated
    energies: dict[str, float]  # [Wh]
    generator_model: str = ""  # "generator map (FEMM)" | "mirrored motor map"
    strategy: str = ""
    notes: list[str] = field(default_factory=list)
    motor_map: object = None  # the maps the profile was evaluated with (further quantities along it: series)
    generator_map: object = None
    # bool: no operating point of the machine (above n_max, or where the map has none within Î and the voltage
    # limit) – not evaluated; None: every sample has one
    infeasible: np.ndarray | None = None
    p_fe_stator: np.ndarray | None = None  # the stator share of the iron losses [W] (thermal model)

    @property
    def evaluated(self) -> np.ndarray:
        """bool: the samples evaluated (with an operating point)."""
        return ~self.infeasible if self.infeasible is not None else np.ones(len(self.torque), dtype=bool)

    @property
    def eta(self) -> np.ndarray:
        """Efficiency of every sample [%]: motoring P_mech/P_el, generating P_el/P_mech (NaN at no load, and while
        braking so lightly that the losses exceed the braking power – no electrical power is fed back)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = np.where(self.p_mech > 1e-9, 100 * self.p_mech / self.p_el,
                           np.where(self.p_mech < -1e-9, 100 * self.p_el / self.p_mech, np.nan))
        return np.where(eta >= 0, eta, np.nan)

    def summary(self) -> dict:
        return dict(self.energies)


def evaluate(profile: LoadProfile, motor_map, generator_map=None, generator_model: str = "") -> ProfileResult:
    """Losses along ``profile`` from the efficiency maps (``motor_map``: positive torque; ``generator_map``: the
    braking torque magnitude – None: braking only mechanically).

    A sample without an operating point of the machine – above the speed range of the map (n_max), or where the map has
    no operating point within the current and the voltage limit (beyond the speed it reaches) – is *infeasible*: it is
    not evaluated (NaN, never 0 W), and the energies and the cycle efficiency cover the other samples; its time share
    and the energy demanded there are reported first in the notes."""
    n = np.abs(np.asarray(profile.speed_rpm, dtype=float))
    tq = np.asarray(profile.torque, dtype=float)
    mot = _MapInterp(motor_map)
    gen = _MapInterp(generator_map) if generator_map is not None else None
    n_top = float(motor_map.speed_rpm[-1])
    over = n > n_top * (1 + 1e-9)
    nn = np.minimum(n, n_top)
    env_m = np.nan_to_num(mot.envelope(nn))
    env_g = np.nan_to_num(gen.envelope(nn)) if gen is not None else np.zeros(len(n))
    motoring = tq >= 0
    t_mach = np.where(motoring, np.minimum(tq, env_m), -np.minimum(-tq, env_g))
    a = np.abs(t_mach)
    keys = (*LOSS_KEYS, "current", "p_stator", "p_cu_ac")  # (p_cu_ac: the AC excess within p_cu, for its split)
    lm = mot.values(keys, nn, a)
    lg = gen.values(keys, nn, a) if gen is not None else lm
    losses = {key: np.where(motoring, lm[key], lg[key]) for key in LOSS_KEYS}
    cur = np.where(motoring, lm["current"], lg["current"] if gen is not None else 0.0)
    infeasible = over | ~np.isfinite(losses["p_loss"])
    ok = ~infeasible
    standstill = (n <= 1e-9) & (a <= 1e-9) & ok
    for key in LOSS_KEYS:  # at rest without torque: no losses; a component missing at a valid point: 0
        losses[key] = np.where(ok, np.where(standstill, 0.0, np.nan_to_num(losses[key])), np.nan)
    ac = np.where(motoring, lm["p_cu_ac"], lg["p_cu_ac"])
    if np.any(np.nan_to_num(ac) > 0):  # AC winding losses in the maps: their part of the stator copper
        losses["p_cu_ac"] = np.where(ok, np.minimum(np.where(standstill, 0.0, np.nan_to_num(ac)), losses["p_cu"]),
                                     np.nan)
    cur = np.where(ok, np.where(standstill, 0.0, np.nan_to_num(cur)), np.nan)
    t_mach = np.where(ok, t_mach, np.nan)
    short = motoring & (tq > env_m * (1 + 1e-6) + 1e-9) & ok
    omega = n * math.pi / 30.0  # (the samples above n_max are not evaluated)
    p_brake = np.where(ok, np.where(motoring, 0.0, (-tq + t_mach) * omega), np.nan)  # the rest of the braking torque
    p_mech = t_mach * omega
    p_el = p_mech + losses["p_loss"]
    w = profile.dt / 3600.0  # [h]
    e = lambda x: float(np.sum(w[ok] * x[ok]))
    e_mot_mech, e_mot_el = e(np.where(p_mech > 0, p_mech, 0.0)), e(np.where(p_mech > 0, p_el, 0.0))
    e_gen_mech = e(np.where(p_mech < 0, -p_mech, 0.0))
    e_gen_el = e(np.where(p_mech < 0, -p_el, 0.0))  # electrical energy fed back (net of the losses)
    running = n > 1e-9
    e_idle = e(np.where((p_mech == 0) & running, losses["p_loss"], 0.0))  # no load (T = 0, n > 0: S6 rest, coasting)
    hold = (a > 1e-9) & ~running & ok  # at standstill with torque (n = 0: holding, starting)
    e_hold = e(np.where(hold, losses["p_loss"], 0.0))
    t_ok = float(np.sum(profile.dt[ok]))
    p_demand = tq * omega  # the shaft power demanded (at the actual speed)
    energies = {"E_mech_motor": e_mot_mech, "E_el_motor": e_mot_el, "E_mech_generator": e_gen_mech,
                "E_el_generator": e_gen_el, "E_loss": e(losses["p_loss"]), "E_idle": e_idle, "E_standstill": e_hold,
                "E_brake": e(p_brake), "E_el_net": e(p_el),
                **{f"E_{k[2:]}": e(losses[k]) for k in LOSS_KEYS if k != "p_loss"},
                "eta_motor": 100 * e_mot_mech / e_mot_el if e_mot_el > 0 else math.nan,
                "eta_generator": 100 * e_gen_el / e_gen_mech if e_gen_mech > 0 else math.nan,
                "eta_cycle": (100 * (e_mot_mech + max(e_gen_el, 0.0)) / (e_mot_el + e_gen_mech + e_idle + e_hold)
                              if e_mot_el + e_gen_mech > 0 else math.nan),
                "t_short": float(np.sum(profile.dt[short])), "t_over_speed": float(np.sum(profile.dt[over])),
                "t_standstill": float(np.sum(profile.dt[hold])),
                "t_infeasible": float(np.sum(profile.dt[infeasible])),
                "share_evaluated": 100 * t_ok / max(float(np.sum(profile.dt)), 1e-12),
                "E_mech_motor_infeasible": float(np.sum((w * np.maximum(p_demand, 0.0))[infeasible])),
                "E_mech_generator_infeasible": float(np.sum((w * np.maximum(-p_demand, 0.0))[infeasible])),
                "duration": profile.duration, "rms_torque": profile.rms_torque(),
                "mean_loss": e(losses["p_loss"]) * 3600.0 / max(t_ok, 1e-12)}
    machines = max(int(getattr(profile, "machines", 1) or 1), 1)
    if profile.distance_km:
        energies["distance_km"] = float(profile.distance_km)
        dist = float(profile.distance_km)
        if infeasible.any() and profile.vehicle_speed_kmh is not None:  # the distance of the evaluated samples
            dist = float(np.sum((profile.dt * np.asarray(profile.vehicle_speed_kmh, dtype=float))[ok])) / 3600.0
            energies["distance_evaluated_km"] = dist
        energies["wh_per_km"] = e(p_el) / dist if dist > 0 else math.nan
        if machines > 1:
            energies["wh_per_km_vehicle"] = machines * energies["wh_per_km"]
    energies["machines"] = float(machines)
    if machines > 1:
        energies["E_el_net_vehicle"] = machines * energies["E_el_net"]
        energies["E_loss_vehicle"] = machines * energies["E_loss"]
    notes = list(profile.notes)
    if infeasible.any():
        why = []
        if over.any():
            why.append(f"above n_max = {n_top:.0f} rpm for {energies['t_over_speed']:.0f} s")
        beyond = infeasible & ~over
        if beyond.any():
            limits = f"Î ≤ {motor_map.i_max:g} A and the voltage limit {motor_map.v_max:.0f} V"
            why.append(f"beyond the operating range of the efficiency map ({limits}: operating points up to "
                       f"{mot.reach():.0f} rpm) for {float(np.sum(profile.dt[beyond])):.0f} s, at "
                       f"{float(n[beyond].min()):.0f} … {float(n[beyond].max()):.0f} rpm")
        notes.insert(0, (
            f"No operating point of the machine for {energies['t_infeasible']:.0f} s "
            f"({100 - energies['share_evaluated']:.1f} % of the profile): {'; '.join(why)}. These samples are not "
            "evaluated – the energies, the loss energy and the cycle efficiency cover the other "
            f"{energies['share_evaluated']:.1f} % only (demanded there: {energies['E_mech_motor_infeasible']:.1f} Wh "
            f"motoring, {energies['E_mech_generator_infeasible']:.1f} Wh braking at the shaft). Raise U_dc, Î_max or "
            "n_max, or lower the gear ratio / the profile speed."))
    if short.any():
        notes.append(f"The demanded torque exceeds the torque limit of the machine for {energies['t_short']:.0f} s – "
                     "these points are evaluated at the limit (the vehicle would not follow the cycle).")
    if hold.any():
        notes.append(f"At standstill with torque (n = 0) for {energies['t_standstill']:.0f} s: "
                     f"{e_hold:.2f} Wh copper losses (no iron losses at n = 0), counted as consumed.")
    if machines > 1 and profile.distance_km:
        notes.append(f"Per machine: the energies, losses and Wh/km are those of one of the {machines} machines that "
                     f"share the wheel torque – the vehicle needs {machines} × {energies['wh_per_km']:.1f} = "
                     f"{energies['wh_per_km_vehicle']:.1f} Wh/km (net electrical energy "
                     f"{energies['E_el_net_vehicle']:.1f} Wh, loss energy {energies['E_loss_vehicle']:.1f} Wh).")
    if (np.nan_to_num(p_brake) > 0).any():
        notes.append(f"Braking beyond the generator limit of the machine: {energies['E_brake']:.1f} Wh to the "
                     "mechanical brake.")
    if gen is None and (tq < 0).any():
        notes.append("No generator map: braking only mechanically.")
    elif (tq < 0).any():
        notes.append(f"Braking points from the {generator_model or 'generator map'}.")
    return ProfileResult(profile, t_mach, losses, p_mech, p_el, p_brake, cur, short, over, energies,
                         generator_model, getattr(motor_map, "strategy", ""), notes, motor_map, generator_map,
                         infeasible, _stator_iron(lm, lg, motoring, losses))


def _stator_iron(lm: dict, lg: dict, motoring: np.ndarray, losses: dict) -> np.ndarray:
    """The stator share of the iron losses along the profile [W] (stator losses minus the stator copper)."""
    st = np.where(motoring, lm["p_stator"], lg["p_stator"]) - losses["p_cu"]
    return np.clip(np.nan_to_num(st), 0.0, np.nan_to_num(losses["p_fe"]))


# quantities of the profile itself (key -> label, unit); with the losses (ProfileResult) every quantity of the
# efficiency map along it as well (series)
PROFILE_SERIES: dict[str, tuple[str, str]] = {
    "vehicle_speed": ("Vehicle speed", "km/h"),
    "speed": ("Machine speed", "rpm"),
    "torque": ("Shaft torque", "Nm"),
    "torque_demand": ("Shaft torque demanded", "Nm"),
    "p_shaft": ("Shaft power", "kW"),
    "p_brake": ("Mechanical brake", "kW"),
}


def series_quantities(profile, res=None) -> dict[str, tuple[str, str]]:
    """The quantities that can be plotted over the time of ``profile`` (key -> label, unit): speed, torque, power –
    with ``res`` (the losses along it) also the delivered torque, the brake and every quantity of its efficiency map
    (losses, efficiency, currents, voltage, power factor …)."""
    out = {k: v for k, v in PROFILE_SERIES.items() if k != "vehicle_speed" or profile.vehicle_speed_kmh is not None}
    if res is None:
        for k in ("torque_demand", "p_brake"):
            out.pop(k)
        return out
    em = res.motor_map
    if em is not None:
        out |= {k: v for k, v in em.quantities().items() if k not in out}
    return out


def profile_series(profile, res, key: str) -> np.ndarray:
    """``key`` (:func:`series_quantities`) at every sample of ``profile``: map quantities motoring from the motor map,
    braking from the generator map (NaN without it), losses as evaluated; NaN at rest for the other map quantities."""
    n = np.abs(profile.speed_rpm)
    omega = n * math.pi / 30.0
    if key == "vehicle_speed":
        return np.asarray(profile.vehicle_speed_kmh, dtype=float)
    if key == "speed":
        return n
    if key == "torque_demand" or (key == "torque" and res is None):
        return np.asarray(profile.torque, dtype=float)
    if key == "torque":
        return res.torque
    if key == "p_shaft":
        return (res.torque if res is not None else profile.torque) * omega / 1e3
    if res is None:
        raise KeyError(key)
    if key == "p_brake":
        return res.p_brake / 1e3
    if key == "eta":
        return res.eta
    if key == "p_mech":
        return res.p_mech / 1e3
    if key == "p_in":
        return res.p_el / 1e3
    if key in res.losses:
        return res.losses[key]
    tq = np.abs(res.torque)
    mot = _MapInterp(res.motor_map)(key, n, tq)
    gen = _MapInterp(res.generator_map)(key, n, tq) if res.generator_map is not None else np.full(len(n), np.nan)
    out = np.where(res.torque >= 0, mot, gen)
    return np.where((n <= 1e-9) & (tq <= 1e-9), np.nan, out)


# the driving resistances of the vehicle model (LoadProfile.forces), in the order of the export
WHEEL_FORCES = (("inertia", "Acceleration force (incl. rotating masses)"), ("rolling", "Rolling resistance"),
                ("aerodynamic", "Aerodynamic drag"), ("gradient", "Gradient resistance"))


def _vehicle_value(profile, name: str):
    """A number of ``profile.vehicle`` by its name (None without it)."""
    for n, v, _unit in profile.vehicle or ():
        if n == name:
            return v
    return None


def vehicle_rows(profile) -> list[tuple[str, object, str]]:
    """The vehicle and drive-cycle data a load profile was built with: (parameter, value, unit) – empty for a duty
    type or an imported profile (no vehicle)."""
    return list(profile.vehicle or ())


def export_quantities(profile, res=None, extra=None) -> dict[str, tuple[str, str]]:
    """Every quantity over the time of ``profile`` that a graph of it plots (key -> label, unit), for the CSV export
    (:func:`write_profile`): those of :func:`series_quantities`, the acceleration of a drive cycle and – with ``res`` –
    the loss energy accumulated and whether a sample is evaluated (1) or has no operating point (0); ``extra``: more
    quantities along the profile computed elsewhere (key -> (label, unit, values at every sample)), last."""
    out = dict(series_quantities(profile, res))
    if profile.vehicle_speed_kmh is not None:
        at = list(out).index("vehicle_speed") + 1
        items = list(out.items())
        wheel = []
        if profile.forces:  # the vehicle model: the driving resistances at the wheels (whole vehicle)
            wheel = [(f"f_{k}", (f"{label} (vehicle, at the wheels)", "N")) for k, label in WHEEL_FORCES
                     if k in profile.forces]
            wheel += [("f_wheel", ("Wheel force, total (vehicle)", "N")),
                      ("p_wheel", ("Power at the wheels (vehicle)", "kW"))]
            if _vehicle_value(profile, "Dynamic wheel radius r") is not None:
                wheel.append(("t_wheel", ("Wheel torque, total (vehicle)", "Nm")))
        out = dict([*items[:at], ("acceleration", ("Vehicle acceleration", "m/s²")), *wheel, *items[at:]])
    if res is not None:
        out["e_loss"] = ("Loss energy accumulated", "Wh")
        out["evaluated"] = ("Evaluated (1) / no operating point (0)", "-")
    for key, (label, unit, values) in (extra or {}).items():
        if len(values) == len(profile.time) and key not in out:
            out[key] = (label, unit)
    return out


def export_series(profile, res, key: str, extra=None) -> np.ndarray:
    """``key`` (:func:`export_quantities`) at every sample of ``profile``."""
    if extra and key in extra:
        return np.asarray(extra[key][2], dtype=float)
    if key in ("f_wheel", "p_wheel", "t_wheel") or (key.startswith("f_") and profile.forces
                                                    and key[2:] in profile.forces):
        f = profile.forces
        if key.startswith("f_") and key != "f_wheel":
            return np.asarray(f[key[2:]], dtype=float)
        total = np.sum([np.asarray(v, dtype=float) for v in f.values()], axis=0)
        if key == "f_wheel":
            return total
        if key == "p_wheel":
            return total * np.asarray(profile.vehicle_speed_kmh, dtype=float) / 3.6 / 1e3
        return total * float(_vehicle_value(profile, "Dynamic wheel radius r"))
    if key == "acceleration":
        t, v = profile.time, np.asarray(profile.vehicle_speed_kmh, dtype=float)
        return np.gradient(v / 3.6, t) if len(t) > 1 else np.zeros(len(t))  # (as the drive-cycle plot)
    if key == "e_loss":  # (as the losses over time: the samples not evaluated add no energy)
        return np.cumsum(np.nan_to_num(res.losses["p_loss"]) * profile.dt) / 3600.0
    if key == "evaluated":
        mask = getattr(res, "infeasible", None)
        return (~np.asarray(mask, dtype=bool) if mask is not None else np.ones(len(profile.time), bool)).astype(float)
    return np.asarray(profile_series(profile, res, key), dtype=float)
