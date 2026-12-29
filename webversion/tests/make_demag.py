"""The case of `node tests/run_wasm.mjs demag run_static,run_demag` on the desktop -> out/ref_demag.tqf"""
import os, sys; sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")))
if __name__ == "__main__":
    from torqueforge.engine import Session
    s = Session("ipmsm_v"); s.update({"run_rotation": False, "run_static": True, "run_fluxmap": False, "run_mech": False, "run_demag": True, "run_thermal": False}, "analyses")
    s.run(processes=8, femm_window=False); s.save("out/ref_demag.tqf")
