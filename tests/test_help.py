"""The documentation inside the program (torqueforge/help, built by docs/handbook/build.py)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELP = ROOT / "torqueforge" / "help"


def _build_module():
    sys.path.insert(0, str(ROOT / "docs" / "handbook"))
    try:
        import build
    finally:
        sys.path.pop(0)
    return build


def test_help_is_built():
    toc = json.loads((HELP / "toc.json").read_text(encoding="utf-8"))
    assert [b["id"] for b in toc][:3] == ["handbuch", "handbook", "api"]
    for b in toc:
        for part in b["parts"]:
            for ch in part["chapters"]:
                assert (HELP / b["id"] / f"{ch['file']}.html").is_file(), ch["file"]


def test_every_input_links_to_its_entry():
    """Every input of the program (and the extra rows of the forms) has an entry in the parameter reference of both
    editions of the handbook, and the link of its "?" leads to an anchor of that page: the built help is current with
    the inputs."""
    # (in a process of its own: the reference takes every input that is loaded, after a 3D test also those of its machines)
    code = "import json, build; print(json.dumps(sorted(build.param_reference()[1])))"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT / "docs" / "handbook"), str(ROOT)])}
    r = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
    anchors = json.loads(r.stdout.splitlines()[-1])
    links = json.loads((HELP / "params.json").read_text(encoding="utf-8"))
    assert set(anchors) == set(links), "rebuild the help: uv run python docs/handbook/build.py"
    for lang, book in (("de", "handbuch"), ("en", "handbook")):
        page = (HELP / book / "900_parameter.html").read_text(encoding="utf-8")
        names = set(re.findall(r'<a name="([^"]+)"', page))
        for key, targets in links.items():
            file, _, anchor = targets[lang].partition("#")
            assert file == f"{book}/900_parameter.html"
            assert anchor in names, (lang, key)
    assert {"Zp", "coil_span"} <= set(links)


def test_both_editions_have_the_same_chapters_and_targets():
    """The English handbook translates every German chapter and keeps its ids (references and the switch of the
    language at the same place depend on them)."""
    de = sorted(p.name for p in (ROOT / "docs" / "handbook" / "chapters").glob("*.html"))
    en = sorted(p.name for p in (ROOT / "docs" / "handbook" / "chapters_en").glob("*.html"))
    assert de == en
    for name in de:
        ids = [re.findall(r'\bid="([^"]+)"', (ROOT / "docs" / "handbook" / d / name).read_text(encoding="utf-8"))
               for d in ("chapters", "chapters_en")]
        assert ids[0] == ids[1], name


def test_language_switch():
    from torqueforge.gui import help_viewer as hv

    assert hv.localized("handbuch/140_eff.html#sec-eff-presets", "en") == "handbook/140_eff.html#sec-eff-presets"
    assert hv.localized("handbook/140_eff.html", "de") == "handbuch/140_eff.html"
    assert hv.localized("api/010_scripting.html", "de") == "api/010_scripting.html"
    assert next(b["id"] for b in hv.books("en")) == "handbook"
    assert "handbook" not in [b["id"] for b in hv.books("de")]
    assert hv.param_target("R_out", "en").startswith("handbook/900_parameter.html#p-R_out")


def test_links_and_images_resolve():
    """Every local link of every page points to an existing page (and anchor), every image exists."""
    for page in HELP.glob("*/*.html"):
        text = page.read_text(encoding="utf-8")
        for src in re.findall(r'<img src="([^"]+)"', text):
            assert (page.parent / src).resolve().is_file(), (page.name, src)
        for href in re.findall(r'<a href="([^"#:]+\.html)(?:#([^"]+))?"', text):
            target = (page.parent / href[0]).resolve()
            assert target.is_file(), (page.name, href)
            if href[1]:
                assert f'name="{href[1]}"' in target.read_text(encoding="utf-8"), (page.name, href)


def test_search(monkeypatch):
    from torqueforge.gui import help_viewer

    monkeypatch.setattr(help_viewer, "language", lambda: "de")
    hits = help_viewer.search("Wirbelstrom Magnet")
    assert hits and all("wirbelstrom" in (h["title"] + h["text"]).lower() for h in hits)
    assert all(h["book"] != "handbook" for h in hits)
    assert help_viewer.search("") == []


@pytest.mark.parametrize("tex, text", [(r"\hat I_s", "<i>I\u0302</i><sub><i>s</i></sub>"),
                                       (r"\omega_{el}", "<i>ω</i><sub><i>el</i></sub>")])
def test_inline_math_as_text(tex, text):
    assert _build_module().math_text(tex) == text
