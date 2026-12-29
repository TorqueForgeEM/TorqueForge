"""The program for the browser: committed state of the program -> web/torqueforge.zip, and the shared files of its web front.
python pack.py [commit]   (reads the repository only)

The texts go through ``web_texts.py`` (the browser has the built-in field solver only); help figures in ``figures/`` replace
those of the program."""
import io, json, os, shutil, subprocess, sys, time, zipfile
import patch_pyodide
import web_texts
REPO, ref = os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")), sys.argv[1] if len(sys.argv) > 1 else "HEAD"
git = lambda *a: subprocess.run(["git", "-C", REPO, *a], check=True, capture_output=True).stdout
commit = git("rev-parse", "--short", ref).decode().strip()
FIGURES, HELP = "figures/", "torqueforge/help/"
src, n = zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", ref, "torqueforge", "torqueforge3d", "torqueforge_transient",
                                          "LICENSE"))), 0  # (the license text: About TorqueForge)
LATER, later = (".png", ".pdf", ".jpg", ".jpeg", ".gif"), []  # figures of the help and data sheets: loaded when they are opened


def read(p):
    """A file of the program as the browser gets it."""
    if p.startswith(HELP) and os.path.isfile(FIGURES + p[len(HELP):]):
        return open(FIGURES + p[len(HELP):], "rb").read()
    if p == HELP + "search.json":
        return web_texts.search(src.read(p), lambda name: read(HELP + name).decode())
    return web_texts.clean(p, src.read(p))


patch_pyodide.patch()

NEW = "out/new/"  # packed here and moved to web/ at the end: a page opened meanwhile gets the old files, never half of a new one
shutil.rmtree(NEW, ignore_errors=True); os.makedirs(NEW + "later")
with zipfile.ZipFile(NEW + "torqueforge.zip", "w", zipfile.ZIP_DEFLATED) as out:
    for i in src.infolist():
        p = i.filename
        if i.is_dir() or "/tests/" in p or p.endswith("README.md"):
            continue
        data = read(p)
        if web_texts.left(p, data):
            sys.exit(f"{p} still names FEMM – add a rule to web_texts.py: {web_texts.left(p, data)[0][:300]}")
        if p.lower().endswith(LATER) and i.file_size > 6000 and ("/help/" in p or "/datasheets/" in p):
            os.makedirs(os.path.dirname(NEW + "later/" + p), exist_ok=True); open(NEW + "later/" + p, "wb").write(data); later.append([p, len(data)]); continue
        z = zipfile.ZipInfo(p, (2026, 1, 1, 0, 0, 0)); z.compress_type = zipfile.ZIP_DEFLATED  # (same content: same file)
        out.writestr(z, data); n += 1
    # (About TorqueForge shows them; the list of the desktop program names parts that are not in the browser)
    out.writestr(zipfile.ZipInfo("packaging/THIRD_PARTY_NOTICES.txt", (2026, 1, 1, 0, 0, 0)), open("web/THIRD_PARTY_NOTICES.txt", "rb").read())
    out.writestr(zipfile.ZipInfo("later.json", (2026, 1, 1, 0, 0, 0)), json.dumps(later))
LIB = next(p for p in sys.path if os.path.isdir(os.path.join(p, "ezdxf")))  # ezdxf (pure Python part; loaded with the first DXF file)
with zipfile.ZipFile(NEW + "ezdxf.zip", "w", zipfile.ZIP_DEFLATED) as out:
    for d, _s, fs in os.walk(os.path.join(LIB, "ezdxf")):
        for f in sorted(fs):
            if not f.endswith((".pyd", ".pyc", ".c", ".cpp", ".pyx")):
                out.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), LIB))
    out.write(os.path.join(LIB, "typing_extensions.py"), "typing_extensions.py")
    for d in ("ezdxf-1.4.5.dist-info", next(d for d in os.listdir(LIB) if d.startswith("typing_extensions-"))):  # (with their licenses)
        for f in ("METADATA", "licenses/LICENSE"): out.write(os.path.join(LIB, d, f), f"{d}/{f}")
with zipfile.ZipFile(NEW + "qtweb.zip", "w", zipfile.ZIP_DEFLATED) as out:  # the window layer for the page
    for d, _s, fs in os.walk("qtweb"):
        for f in sorted(fs):
            if f.endswith(".py") and f not in ("make_enums.py", "try_desktop.py"):
                p = os.path.join(d, f); z = zipfile.ZipInfo(os.path.relpath(p, "qtweb").replace("\\", "/"), (2026, 1, 1, 0, 0, 0)); z.compress_type = zipfile.ZIP_DEFLATED
                out.writestr(z, open(p, "rb").read())


def move(name):
    """The new file or folder takes the place of the old one; waits while the server is sending the old one."""
    for left in range(50, -1, -1):
        try:
            if os.path.isdir("web/" + name):
                os.replace("web/" + name, NEW + name + ".old")
            return os.replace(NEW + name, "web/" + name)
        except PermissionError:
            if not left:
                raise
            time.sleep(0.2)


os.makedirs(NEW + "licenses")
for f in ("LGPL-2.1.txt", "LLVM-LICENSE.txt", "Emscripten-LICENSE.txt", "musl-COPYRIGHT.txt", "libffi-LICENSE.txt", "expat-COPYING.txt", "xz-COPYING.txt"):
    open(NEW + "licenses/" + f, "wb").write(git("show", f"{ref}:packaging/licenses/{f}"))  # (what brings no license text of its own)
open(NEW + "LICENSE.txt", "wb").write(git("show", f"{ref}:LICENSE"))
for f in ("later", "licenses", "LICENSE.txt", "ezdxf.zip", "qtweb.zip", "torqueforge.zip"):
    move(f)
shutil.rmtree(NEW, ignore_errors=True)
open("out/commit.txt", "w").write(commit + "\n")
for f in ("charts.js", "icon.svg"):
    open(f"web/{f}", "wb").write(git("show", f"{ref}:torqueforge/web/static/{f}"))
print(commit, n, "files")
