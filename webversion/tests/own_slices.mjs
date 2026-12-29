// Axial flux, 2.5D slices: a solution in the browser's Python (one worker in this thread); the desktop: tests/own_slices.py.
import{start}from'./env.mjs';const{py}=await start();
console.log(py.runPython(`
import solver_shim, numpy as np, os
os.makedirs("/tmp/torqueforge", exist_ok=True)
solver_shim.install_slices()
from torqueforge3d.afm.params import default_params
from torqueforge3d.afm.slices import solve_slices
p = default_params("sssr") | {"slice_mesh": "coarse"}
a = solve_slices(p, [1.0], n_slices=2, instances=2, gap_points=30)[0]
f"T {a.torque}; psi {list(a.psi)}; free workers {len(solver_shim._free)}"
`));process.exit(0);
