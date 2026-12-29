# PyInstaller runtime hook of TorqueForge 3D (packaging/torqueforge.spec).
#
# MKL (torqueforge3d.fem.pardiso) and netgen (OpenCASCADE) find their DLLs through importlib.metadata: the RECORD of
# their .dist-info names them relative to site-packages (../../Library/bin/mkl_rt.3.dll, ../../bin/TKernel.dll). The
# spec keeps that layout inside the bundle (Lib/site-packages/<dist>.dist-info, Library/bin, bin); this hook puts
# Lib/site-packages on sys.path so that importlib.metadata finds those .dist-info folders there.
import os
import sys

_site = os.path.join(sys._MEIPASS, "Lib", "site-packages")
if os.path.isdir(_site) and _site not in sys.path:
    sys.path.append(_site)
del _site
