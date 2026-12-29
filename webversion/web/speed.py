"""Places where Python in the browser is much slower than on the desktop, done with the same formulas in a cheaper way.
No approximations: tests/speed_test.py compares every one with the program's own function."""
import math
from bisect import bisect_right


def remember_contacts():
    """The faces between wedges, magnets and their neighbours are worked out several times for the same geometry (about
    1 s each here): kept per geometry. The key is the exact outline of every part, so another geometry never matches."""
    from torqueforge.thermal import setup as ts
    work, kept = ts.section_contacts, {}

    def section_contacts(m, r_bore, r_rotor_gap):
        key = (r_bore, r_rotor_gap,
               *((side, k, g.wkb) for side in ("stator", "rotor") for k, g in getattr(m, side).items()))
        if key not in kept:
            if len(kept) >= 8:
                kept.pop(next(iter(kept)))
            kept[key] = work(m, r_bore, r_rotor_gap)
        return {k: list(v) for k, v in kept[key].items()}

    ts.section_contacts = section_contacts


def _invert(flux, target, guess, scale):
    """``short_circuit._invert`` with plain numbers."""
    x, y = float(guess[0]), float(guess[1])
    td, tq = float(target[0]), float(target[1])
    h = 1e-4 * max(scale, 1e-9)
    a, b = flux(x, y)
    fd, fq = a - td, b - tq
    for _ in range(30):
        p, m = flux(x + h, y), flux(x - h, y)
        j00, j10 = (p[0] - m[0]) / (2 * h), (p[1] - m[1]) / (2 * h)
        p, m = flux(x, y + h), flux(x, y - h)
        j01, j11 = (p[0] - m[0]) / (2 * h), (p[1] - m[1]) / (2 * h)
        det = j00 * j11 - j01 * j10
        if det == 0:
            break
        dx, dy = (fd * j11 - j01 * fq) / det, (j00 * fq - fd * j10) / det
        norm, step = math.hypot(fd, fq), 1.0
        while True:
            xn, yn = x - step * dx, y - step * dy
            a, b = flux(xn, yn)
            gd, gq = a - td, b - tq
            if math.hypot(gd, gq) < norm or step < 1e-3:
                break
            step *= 0.5
        x, y, fd, fq = xn, yn, gd, gq
        if math.hypot(step * dx, step * dy) < 1e-9 * max(scale, 1.0):
            break
    return float(x), float(y)


def simulate(flux, i0, omega, r_phase, scale, periods=3.0, steps_per_period=240, stop=None):
    """``short_circuit.simulate`` (RK4 on the fluxes) with plain numbers."""
    import numpy as np
    dt = 2 * math.pi / omega / steps_per_period
    n = round(periods * steps_per_period)
    pd, pq = (float(v) for v in flux(*i0))
    cur = (float(i0[0]), float(i0[1]))
    t, i_d, i_q = [0.0], [cur[0]], [cur[1]]

    def rate(d, q, guess):
        c = _invert(flux, (d, q), guess, scale)
        return -r_phase * c[0] + omega * q, -r_phase * c[1] - omega * d, c

    for k in range(n):
        a1, b1, c1 = rate(pd, pq, cur)
        a2, b2, _ = rate(pd + 0.5 * dt * a1, pq + 0.5 * dt * b1, c1)
        a3, b3, _ = rate(pd + 0.5 * dt * a2, pq + 0.5 * dt * b2, c1)
        a4, b4, _ = rate(pd + dt * a3, pq + dt * b3, c1)
        pd += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        pq += dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        cur = _invert(flux, (pd, pq), c1, scale)
        if stop is not None and stop(*cur, (pd, pq)):
            break
        t.append((k + 1) * dt)
        i_d.append(cur[0])
        i_q.append(cur[1])
    return np.array(t), np.array(i_d), np.array(i_q)


def _curve(points):
    """``short_circuit._curve``: SciPy's monotone cubic, its polynomials evaluated here."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    xs = sorted(points)
    ys = [float(points[x]) for x in xs]
    if len(xs) == 1:
        return lambda x: ys[0]
    f = PchipInterpolator(np.array(xs, dtype=float), np.array(ys))
    df = f.derivative()
    x0, x1, y0, y1, s0, s1 = xs[0], xs[-1], ys[0], ys[-1], float(df(xs[0])), float(df(xs[-1]))
    c, last = [tuple(float(v) for v in col) for col in f.c.T], len(xs) - 2

    def ev(x):
        if x < x0:
            return y0 + s0 * (x - x0)
        if x > x1:
            return y1 + s1 * (x - x1)
        k = min(bisect_right(xs, x) - 1, last)
        z = x - xs[k]
        a, b, d, e = c[k]
        return ((a * z + b) * z + d) * z + e

    return ev


def plain_short_circuit():
    """Only for the fluxes made of curves or constants; those of flux maps keep the program's own integration."""
    from torqueforge.femm import short_circuit as sc
    own = sc.simulate

    def marked(make):
        def made(*a, **k):
            flux = make(*a, **k)
            flux.plain = True
            return flux
        return made

    def choose(flux, *a, **k):
        return (simulate if getattr(flux, "plain", False) else own)(flux, *a, **k)

    sc._curve, sc.simulate = _curve, choose
    sc.characteristic_flux, sc.linear_flux = marked(sc.characteristic_flux), marked(sc.linear_flux)


def remember_label_points():
    """The point inside a region where FEMM gets its label (a search in GEOS): kept per outline, the regions are built
    several times for the same inputs."""
    import shapely.ops
    from shapely.algorithms import polylabel as home
    work, kept = home.polylabel, {}

    def polylabel(polygon, tolerance=1.0):
        key = (polygon.wkb, tolerance)
        if key not in kept:
            if len(kept) >= 4000:
                kept.clear()
            kept[key] = work(polygon, tolerance)
        return kept[key]

    home.polylabel = shapely.ops.polylabel = polylabel


def install():
    remember_contacts()
    plain_short_circuit()
