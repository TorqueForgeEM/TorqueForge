"""Packaging (packaging/product.py, build.ps1 with Nuitka, the installer script, launcher3d.py): publisher from the license, the
torqueforge3d wheel, the venv layout of MKL / OpenCASCADE in the frozen 3D program."""

import importlib.util
import os
import re
import subprocess
import sys
import tomllib
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK = os.path.join(ROOT, "packaging")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_packaging_{name}", os.path.join(PACK, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


product = _load("product")


def _read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8-sig") as fh:
        return fh.read()


# ---------------------------------------------------------------------------------------------------- publisher
def test_publisher_is_the_copyright_holders():
    name = product.publisher()
    assert name and "," not in name and name != "TorqueForge"
    text = _read("torqueforge", "gui", "resources", "DISCLAIMER.txt")
    assert name in _read("LICENSE") and f"Copyright (c) 2026 {name}." in text
    assert name.split(" and ")[0] + ' ("Licensor")' in text


def test_source_license_is_polyform_strict():
    text = _read("LICENSE")
    assert text.startswith("Required Notice: Copyright (c) ") and "# PolyForm Strict License 1.0.0" in text
    assert product.pyproject()["project"]["license"] == "LicenseRef-PolyForm-Strict-1.0.0"


def test_terms_permit_what_the_lgpl_requires():
    """LGPL-2.1, section 6: modification for own use and reverse engineering for debugging it (PolyForm Strict alone permits neither)."""
    for path in (("torqueforge", "gui", "resources", "DISCLAIMER.txt"), ("packaging", "THIRD_PARTY_NOTICES.txt"),
                 ("webversion", "web", "THIRD_PARTY_NOTICES.txt")):
        text = " ".join(_read(*path).split())
        assert "for your own use and to reverse engineer it for debugging such modifications" in text, path
    german = " ".join(_read("torqueforge", "gui", "resources", "DISCLAIMER_DE.txt").split())
    assert "für den eigenen Gebrauch zu ändern" in german and "Reverse Engineering" in german


@pytest.mark.parametrize("line", ["Required Notice: Copyright (c) 2026 ACME Ltd (https://acme.example)",
                                  "Copyright © 2026 ACME Ltd, Road 1, Town. All rights reserved.",
                                  "Copyright (c) 2025-2026 ACME Ltd. All rights reserved."])
def test_publisher_parses_the_copyright_line(line):
    assert product.publisher(f"License\n\n{line}\n\nmore text") == "ACME Ltd"


def test_publisher_refuses_a_missing_or_contradicting_licensor():
    with pytest.raises(ValueError, match="publisher is unknown"):
        product.publisher("License without a copyright line")
    with pytest.raises(ValueError, match="two different copyright lines"):
        product.publisher("Copyright (c) 2026 ACME Ltd (https://a.example)\nCopyright (c) 2026 Other GmbH, Street 2")


def test_contact_matches_the_about_dialog():
    mail, url = product.contact()
    m = re.search(r'^LICENSE_CONTACT = "([^"]+)"', _read("torqueforge", "gui", "window_common.py"), re.MULTILINE)
    assert m and m.group(1) == f"{mail} / {url}"


def test_no_hard_coded_publisher_in_installer_and_exe():
    iss = _read("packaging", "installer.iss")
    assert re.search(r"^AppPublisher=\{#AppPublisher\}$", iss, re.MULTILINE)
    assert "AppPublisher=TorqueForge" not in iss
    build = _read("packaging", "build.ps1")
    assert '"--company-name=$Publisher"' in build and "--company-name=TorqueForge" not in build


def test_installer_treats_femm_as_optional():
    """The built-in solver needs no FEMM: the FEMM installer runs only if ticked, never silently, and a missing FEMM
    does not stop the setup."""
    iss = _read("packaging", "installer.iss")
    assert "FemmCheck.Checked and (FemmDir() = '') and not WizardSilent()" in iss
    assert "function PrepareToInstall" not in iss and "cannot work without FEMM" not in iss
    keys = {lang: set(re.findall(rf"^{lang}\.(\w+)=", iss, re.MULTILINE)) for lang in ("english", "german")}
    assert keys["english"] == keys["german"]
    used = set(re.findall(r"(?:CustomMessage|UpdateFemmPage)\('(\w+)'\)", iss))
    assert {"FemmMissing", "FemmStillMissing", "FemmNoAvx2", "FemmInstall"} <= used <= keys["english"]


def test_installer_products_have_distinct_app_ids():
    ids = re.findall(r'#define AppIdGuid "\{\{([0-9A-F-]{36})\}"', _read("packaging", "installer.iss"))
    # TorqueForge 3D and its demo: the AppIds never change (upgrades and uninstall); those of the former setups with
    # the 2D part alone are not used again
    assert sorted(ids) == ["0C95BB31-5C28-49DA-B82D-47CBD8AD56E7", "62E8DA88-B1D3-4B8B-A102-C1D3FD3680B2"]


def test_the_only_installer_is_the_3d_one():
    iss, build = _read("packaging", "installer.iss"), _read("packaging", "build.ps1")
    assert "ThreeD" not in iss + build
    assert re.findall(r'#define FilePrefix "(.+)"', iss) == ["TorqueForge3D-"]
    assert '$ExeName = "TorqueForge3D"' in build and '"--group", "3d"' in build
    assert not os.path.exists(os.path.join(PACK, "launcher.py"))


# ------------------------------------------------------------------------------------------- wheels
def test_torqueforge3d_wheel_requires_this_torqueforge_and_the_3d_group():
    data = product.pyproject()
    proj = tomllib.loads(product.wheel3d_pyproject())
    assert proj["project"]["name"] == "torqueforge3d"
    assert proj["project"]["version"] == data["project"]["version"] == product.version()
    assert proj["project"]["dependencies"] == [f"torqueforge=={product.version()}", *data["dependency-groups"]["3d"]]
    assert proj["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["torqueforge3d"]
    assert proj["project"]["requires-python"] == data["project"]["requires-python"]


def test_wheel3d_project_folder(tmp_path):
    out = tmp_path / "src"
    product.write_wheel3d_project(str(out))
    with open(os.path.join(ROOT, "LICENSE"), "rb") as fh:
        assert (out / "LICENSE").read_bytes() == fh.read()
    assert (out / "torqueforge3d" / "__init__.py").is_file()
    assert (out / "torqueforge3d" / "tfm" / "reference_machines.json").is_file()
    assert not list(out.rglob("__pycache__"))
    tomllib.loads((out / "pyproject.toml").read_text(encoding="utf-8"))


def test_femm_is_optional_and_pyfemm_comes_from_its_installation(tmp_path, monkeypatch):
    data = product.pyproject()
    assert not any("femm" in d for d in data["project"]["dependencies"]) and "sources" not in data["tool"].get("uv", {})
    (tmp_path / "bin").mkdir()
    (tmp_path / "pyfemm").mkdir()
    for name in ("femm_headlessw.exe", "femm_headless"):
        (tmp_path / "bin" / name).touch()
    (tmp_path / "pyfemm" / "femm.py").touch()
    monkeypatch.setenv("FEMM_DIR", str(tmp_path))
    assert os.path.samefile(product.pyfemm_source(), tmp_path / "pyfemm")


def test_pyfemm_is_loaded_from_the_femm_installation(tmp_path, monkeypatch):
    from torqueforge.femm import locate

    (tmp_path / "femm.py").write_text("NAME = 'from FEMM'", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "femm", None)  # (this Python has none)
    monkeypatch.setattr(locate, "pyfemm_dir", lambda: str(tmp_path))
    assert locate.load_pyfemm().NAME == "from FEMM"
    monkeypatch.setitem(sys.modules, "femm", None)
    monkeypatch.setattr(locate, "pyfemm_dir", lambda: None)
    with pytest.raises(RuntimeError, match="FEMM 5 was not found"):
        locate.load_pyfemm()


# ------------------------------------------------------------------------------------------ data of the frozen builds
def test_frozen_data_files_exist():
    for src, _dest in product.DATAS:
        assert os.path.exists(os.path.join(ROOT, src)), src


def test_frozen_3d_contains_the_fitted_tfm_templates():
    """The TFM window reads torqueforge3d/tfm/reference_machines.json (FIT_FILE); without it the reference
    machines would silently load unfitted."""
    src = _read("torqueforge3d", "tfm", "reference_machines.py")
    assert re.search(r'^FIT_FILE = Path\(__file__\)\.parent / "reference_machines\.json"$', src, re.MULTILINE)
    assert ("torqueforge3d/tfm/reference_machines.json", "torqueforge3d/tfm") in product.DATAS


def _dist(site, name, records):
    info = site / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "RECORD").write_text("".join(f"{r},sha256=x,1\n" for r in records), encoding="utf-8")
    for r in records:
        f = (site / r).resolve()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")


def test_metadata_layout_keeps_the_venv_layout(tmp_path):
    site = tmp_path / "venv" / "Lib" / "site-packages"
    _dist(site, "mkl", ["../../Library/bin/mkl_rt.3.dll", "../../Library/bin/mkl_core.3.dll",
                        "../../Library/bin/mkl_scalapack_lp64.2.dll", "../../Library/bin/mkl_blacs_ilp64.2.dll",
                        "../../Library/lib/pkgconfig/mkl.pc", "mkl-1.0.dist-info/LICENSE.txt"])
    _dist(site, "netgen_occt", ["../../bin/TKernel.dll", "../../bin/TKBRep.dll"])
    _dist(site, "intel_openmp", ["../../Library/bin/libiomp5md.dll", "../../Library/bin/libiomp5md.pdb",
                                 "../../Library/bin/omptarget.dll", "../../Library/bin/libiomp5md_db.dll"])
    _dist(site, "numpy", ["numpy/core.dll"])
    datas, binaries = product.metadata_layout(str(site))
    # the .dist-info of the packages found through importlib.metadata, at the place their RECORD paths start from
    assert sorted(d[1] for d in datas) == ["Lib/site-packages/mkl-1.0.dist-info",
                                           "Lib/site-packages/netgen_occt-1.0.dist-info"]
    got = sorted((os.path.basename(s), d) for s, d in binaries)
    assert got == [("TKBRep.dll", "bin"), ("TKernel.dll", "bin"), ("libiomp5md.dll", "Library/bin"),
                   ("mkl_core.3.dll", "Library/bin"), ("mkl_rt.3.dll", "Library/bin")]
    # in the bundle: Lib/site-packages/../../Library/bin is Library/bin
    assert os.path.normpath(os.path.join("Lib/site-packages", "../../Library/bin")) == os.path.normpath("Library/bin")


def test_stage3d_copies_ngsolve_as_files_and_keeps_the_venv_layout(tmp_path):
    site = tmp_path / "venv" / "Lib" / "site-packages"
    for name in product.RAW_3D:
        (site / name).mkdir(parents=True)
    (site / "netgen" / "__init__.py").write_text("import os\n", encoding="utf-8")
    (site / "netgen" / "webgui.py").write_text("import asyncio\n", encoding="utf-8")  # (not used: left out)
    (site / "netgen" / "__pycache__").mkdir()
    (site / "netgen" / "__pycache__" / "x.pyc").write_bytes(b"x")
    (site / "netgen" / "libngsolve.dll").write_bytes(b"x")
    (site / "netgen" / "include").mkdir()
    (site / "netgen" / "include" / "comp.hpp").write_bytes(b"x")  # (headers: left out)
    (site / "ngsolve" / "__init__.py").write_text("", encoding="utf-8")
    (site / "netgen" / "libngpy.pyd").write_bytes(b"x")
    (site / "netgen" / "libnggui.dll").write_bytes(b"x")
    (site / "netgen_mesher.libs" / "msvcp140.dll").write_bytes(b"x")
    _dist(site, "mkl", ["../../Library/bin/mkl_rt.3.dll"])
    dist = tmp_path / "launcher3d.dist"
    copied = set(product.stage3d(str(site), str(dist)))
    assert {"netgen/__init__.py", "ngsolve/__init__.py", "netgen/libngsolve.dll", "netgen/libngpy.pyd", "netgen_mesher.libs/msvcp140.dll", "Library/bin/mkl_rt.3.dll",
            "Lib/site-packages/mkl-1.0.dist-info/RECORD"} <= copied
    assert not any("__pycache__" in c or "libnggui" in c or c.endswith(("webgui.py", ".hpp")) for c in copied)


def test_a_build_with_gpl_parts_is_refused(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "clean.dll").write_bytes(b"MZ " + product._GPL_HELP)
    assert product.check_gpl(str(tmp_path)) == [] and product.main(["check-gpl", str(tmp_path)]) == 0
    (tmp_path / "sub" / "libngsolve.dll").write_bytes(b"MZ " + product._GPL_HELP + b" UMFPACK V5.7")
    assert len(product.check_gpl(str(tmp_path))) == 1 and product.main(["check-gpl", str(tmp_path)]) == 1
    build = _read("packaging", "build.ps1")
    assert build.index("check-gpl $dist") < build.index('Copy-Item $dist "$Stage')


def test_the_own_build_of_ngsolve_has_no_gpl_parts(tmp_path):
    wheel, = (f for f in os.listdir(os.path.join(PACK, "ngsolve")) if f.endswith(".whl"))
    assert re.match(r"ngsolve-[\d.]+-cp312-cp312-win_amd64\.whl$", wheel)
    with zipfile.ZipFile(os.path.join(PACK, "ngsolve", wheel)) as z:
        z.extractall(tmp_path)
    assert (tmp_path / "netgen" / "libngsolve.dll").is_file() and product.check_gpl(str(tmp_path)) == []
    assert "USE_UMFPACK          = _cmake_to_bool(\"OFF\")" in (tmp_path / "ngsolve" / "config" / "config.py").read_text("utf-8")


def test_license_files_of_the_setup(tmp_path):
    """Files of the same name in a package do not overwrite each other; of Nuitka only the run-time exception, of Qt no
    commercial license; the texts the notices name are there."""
    site = tmp_path / "Lib" / "site-packages"
    for name, files in {"numpy-1.0": ("licenses/LICENSE.txt", "licenses/a/LICENSE", "licenses/b/LICENSE"),
                        "nuitka-4.0": ("licenses/LICENSE.txt", "licenses/LICENSE-RUNTIME.txt"),
                        "pyside6-6.0": ("licenses/LicenseRef-Qt-Commercial.txt",), "ngsolve-6.0": ("licenses/LICENSE",)}.items():
        for f in (*files, "RECORD"):
            path = site / f"{name}.dist-info" / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
    out = set(product.write_licenses(str(site), str(tmp_path / "out")))
    packages = {f.split("/", 1)[1] for f in out if f.startswith("python-packages/")}
    assert packages == {"numpy/LICENSE.txt", "numpy/a/LICENSE", "numpy/b/LICENSE", "nuitka/LICENSE-RUNTIME.txt",
                        "ngsolve/LICENSE"}
    notices = _read("packaging", "THIRD_PARTY_NOTICES.txt") + _read("packaging", "THIRD_PARTY_NOTICES-3D.txt")
    named = {"TorqueForge-LICENSE.txt"} ^ set(re.findall(r"\b[\w.+-]+-(?:LICENSE|COPYING)\.txt|\bL?GPL-[\d.]+\.txt|OCCT_LGPL_EXCEPTION\.txt", notices))
    assert named and all(f"texts/{f}" in out for f in named), named


def test_setup_shows_license_and_disclaimer_in_both_languages():
    iss, build = _read("packaging", "installer.iss"), _read("packaging", "build.ps1")
    assert "LICENSE_AND_DISCLAIMER.txt" in iss and "LICENSE_AND_DISCLAIMER_DE.txt" in iss and "DISCLAIMER_DE.txt" in build


def test_nuitka_options(tmp_path):
    args = product.nuitka_args()
    for src, dest in product.DATAS:
        to = dest if os.path.isdir(os.path.join(ROOT, src)) else f"{dest}/{os.path.basename(src)}"
        assert any(a.endswith(f"={to}") and os.path.normpath(os.path.join(ROOT, src)) in os.path.normpath(a)
                   for a in args), src
    assert "--include-package=torqueforge" in args and "--include-package=torqueforge3d" in args
    assert all(f"--nofollow-import-to={m}" in args for m in ("ngsolve", "netgen", "pyngcore"))  # (LGPL: as files)
    assert any(a.endswith("torqueforge3d/tfm/reference_machines.json") for a in args)
    assert "--no-deployment-flag=self-execution" in args  # (launcher3d.py: -m torqueforge3d)
    assert "--no-deployment-flag=excluded-module-usage" in args  # (NGSolve imported from its files)
    site = tmp_path / "site"
    (site / "ngsolve").mkdir(parents=True)
    (site / "ngsolve" / "__init__.py").write_text("import atexit, tkinter\nimport importlib.metadata\nimport numpy\n",
                                                  encoding="utf-8")
    assert product.raw_imports(str(site)) == ["atexit", "importlib.metadata"]


def test_launcher3d_puts_the_site_layout_on_the_path_when_compiled():
    src = _read("packaging", "launcher3d.py")
    assert '"Lib", "site-packages"' in src and '"__compiled__" in globals()' in src


# ------------------------------------------------------------------------------------------------------ launcher3d
def _launcher3d(args, env=None):
    return subprocess.run([sys.executable, os.path.join(PACK, "launcher3d.py"), *args], check=False,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, cwd=ROOT,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})


def test_launcher3d_runs_package_modules_only():
    r = _launcher3d(["-m", "os"])
    assert r.returncode != 0 and "usage: TorqueForge3DScript.exe -m torqueforge3d" in r.stderr


def test_launcher3d_command_line_module():
    pytest.importorskip("ngsolve")
    r = _launcher3d(["-m", "torqueforge3d", "--help"])
    assert r.returncode == 0, r.stderr
    assert "python -m torqueforge3d" in r.stdout and "--solve" in r.stdout


def test_launcher3d_command_line_is_refused_in_the_demo(tmp_path):
    (tmp_path / "torqueforge_edition.py").write_text(
        "EDITION = 'demo'\nEXPIRES = '2099-12-31'\nCLOCK_SECRET = '00'\n", encoding="utf-8")
    r = _launcher3d(["-m", "torqueforge3d", "--help"], env={"PYTHONPATH": str(tmp_path)})
    assert r.returncode != 0 and "not available in the TorqueForge demo" in r.stderr
