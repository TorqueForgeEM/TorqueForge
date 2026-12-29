"""TorqueForge – electric machine design based on FEMM 5. Free for noncommercial use, see LICENSE.

Scripting: ``from torqueforge.api import Model`` (or ``torqueforge.Model``) – see ``torqueforge.api``.
"""

import os as _os

# OpenBLAS (numpy, scipy) reserves a buffer per thread when it loads – one thread per logical core, ≈ 1.3 GB of
# committed memory on a 28-core computer, though TorqueForge's own linear algebra is small. At most 8
# threads, set before numpy is imported anywhere (TorqueForge 3D imports this package first). Only a default: a value
# set in the environment wins. Child processes (FEMM workers, NGSolve) inherit it.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max(1, min(_os.cpu_count() or 1, 8))))

__version__ = "0.1.4"


def __getattr__(name: str):
    if name in ("Model", "Results", "load", "types"):  # the scripting API, imported on first use
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module 'torqueforge' has no attribute {name!r}")
