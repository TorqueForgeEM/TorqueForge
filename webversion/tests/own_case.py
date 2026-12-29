"""One machine with the own solver, at a few rotor positions: python tests/own_case.py <machine> -> out/own_desk_<machine>.json"""
import json, sys, time


def case(name):
    from torqueforge.api import Model
    from torqueforge.femm.runner import open_session, write_model, _torque_psi, read_b_vectors
    import os; os.makedirs("/tmp/torqueforge", exist_ok=True) if sys.platform == "emscripten" else None
    m = Model(name); out = {}
    model = m.femm_model() if hasattr(m, "femm_model") else m.session.femm_model()
    for solver in ("own",):
        f = open_session(True, solver); write_model(f, model); rows = []; t0 = None; age = model.ages[0]
        js = [q.material for q in model.coil_sides]
        for k in range(6):
            t = time.perf_counter()
            f.mi_modifyboundprop(age["name"], 10 if age["rotor_inside"] else 11, 1.37 * k)
            for i, c in enumerate(sorted(set(js))): f.mi_modifymaterial(c, 4, [6., -3., -3.][i // 2 % 3] * (1 if c.endswith("+") else -1) * (1 + .1 * k))
            f.mi_saveas("/tmp/torqueforge/own_case.fem" if sys.platform == "emscripten" else "out/own_case.fem"); f.mi_analyze(1); f.mi_loadsolution()
            tq, psi = _torque_psi(f, model); b = read_b_vectors(f)
            rows.append([float(tq), *map(float, psi), float(abs(b).max()), float((b ** 2).sum()), len(b), time.perf_counter() - t])
        out[solver] = rows; f.close()
    return json.dumps(out)


if __name__ == "__main__":
    sys.path.insert(0, "..")
    for n in sys.argv[1:]: open(f"out/own_desk_{n}.json", "w").write(case(n))
