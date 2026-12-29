"""The case of tests/own_slices.mjs on the desktop."""
import os, sys
sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")))
from torqueforge3d.afm.params import default_params
from torqueforge3d.afm.slices import solve_slices
if __name__ == "__main__":
    a = solve_slices(default_params("sssr") | {"slice_mesh": "coarse"}, [1.0], n_slices=2, instances=2, gap_points=30)[0]
    print(f"T {a.torque}; psi {list(a.psi)}")
