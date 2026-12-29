"""A project with every kind of field picture, solved on the desktop -> out/ref.tqf"""
import os
import sys, time
sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")))
if __name__ == "__main__":
    from torqueforge.engine import Session
    s = Session("ipmsm_v"); t = time.perf_counter()
    s.update({"run_rotation": True, "run_static": True, "run_fluxmap": True, "run_mech": True, "run_demag": True, "run_thermal": True}, "analyses")
    print(s.check(), s.plan_status()[0]["counts"])
    s.run(processes=8, femm_window=False)
    print(round(time.perf_counter() - t, 1), "s", s.done_marks()); s.save("out/ref.tqf")
