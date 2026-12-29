"""Build the material database: fit the loss models and render the data sheets.

    python -m tools.matdb.build                  # refit + sheets of the JSON files in torqueforge/materials
    python -m tools.matdb.build --only m235-35a  # one material
"""

from __future__ import annotations

import argparse
import json
import os

from torqueforge.materials import MAGNET_DIR, SHEET_DIR, SOFT_DIR, WEDGE_DIR
from torqueforge.materials.lossfit import fit_all

from . import ferrite_y, wedges
from .datasheet import render, render_magnet, render_wedge


def _round(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, list):
        return [_round(v) for v in x]
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return x


def fit(rec: dict) -> dict:
    rec["loss_models"] = fit_all(rec["loss_data"], float(rec.get("conductivity_ms_m") or 0.0),
                                 float(rec.get("thickness_mm", 0.0)), float(rec["density"]),
                                 float(rec.get("fit_b_max", 1.5))) if rec.get("loss_data") else {}
    return rec


def save(rec: dict, folder: str = SOFT_DIR) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{rec['id']}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_round(rec), fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="material ids")
    ap.add_argument("--no-sheets", action="store_true", help="skip the PDF data sheets")
    a = ap.parse_args(argv)
    recs = []
    for fn in sorted(os.listdir(SOFT_DIR)):
        if fn.endswith(".json"):
            with open(os.path.join(SOFT_DIR, fn), encoding="utf-8") as fh:
                recs.append(json.load(fh))
    if a.only:
        recs = [r for r in recs if r["id"] in a.only]
    os.makedirs(SHEET_DIR, exist_ok=True)
    for rec in sorted(recs, key=lambda r: r["id"]):
        fit(rec)
        save(rec)
        b = rec["loss_models"].get("bertotti")
        info = f"bertotti rms {100 * b['rms_rel']:.1f} % max {100 * b['max_rel']:.0f} %" if b else "no loss data"
        if not a.no_sheets:
            render(rec, os.path.join(SHEET_DIR, f"{rec['id']}.pdf"))
        print(f"{rec['id']:38s} {info}")
    build_magnets(a.only, a.no_sheets)
    build_wedges(a.only, a.no_sheets)


def build_magnets(only, no_sheets: bool) -> None:
    """Magnet grades and their data sheets."""
    recs = []
    for fn in sorted(os.listdir(MAGNET_DIR)):
        if fn.endswith(".json") and not fn.startswith("ferrite-"):
            with open(os.path.join(MAGNET_DIR, fn), encoding="utf-8") as fh:
                recs.append(json.load(fh))
    recs += ferrite_y.import_all()  # standard grade table (no raw file): always written from the table
    for rec in recs:
        rec.setdefault("material", "NdFeB")
        if only and rec["id"] not in only:
            continue
        save(rec, MAGNET_DIR)
        if not no_sheets:
            render_magnet(rec, os.path.join(SHEET_DIR, f"{rec['id']}.pdf"))
    print(f"{len(recs)} magnet grades")



def build_wedges(only, no_sheets: bool) -> None:
    """Slot-wedge materials: written from the table of ``wedges.py`` (typical values), and their data sheets."""
    recs = wedges.import_all()
    for rec in recs:
        if only and rec["id"] not in only:
            continue
        save(rec, WEDGE_DIR)
        if not no_sheets:
            render_wedge(rec, os.path.join(SHEET_DIR, f"wedge-{rec['id']}.pdf"), recs)
    print(f"{len(recs)} wedge materials")


if __name__ == "__main__":
    main()
