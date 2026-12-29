"""Periodic partners of the sector boundaries: matched by their radii up to a tolerance (the rotated geometry carries
rounding noise of about 1e-6 mm – an EESM project failed with "No periodic partner" when rounding to six digits put
the two radii of one pair on either side of a rounding step)."""

import itertools
import math

import pytest

from torqueforge.femm.sketch import Sketch


def _ray(sk: Sketch, deg: float, radii) -> None:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    for r0, r1 in itertools.pairwise(radii):
        sk.line((r0 * c, r0 * s), (r1 * c, r1 * s))


def test_partners_across_a_rounding_step():
    sk = Sketch()
    _ray(sk, 0.0, [24.971, 48.3619506, 64.7693035, 73.0])
    _ray(sk, 60.0, [24.971, 48.361950603, 64.769303461, 73.0])  # 64.7693035 → 64.769304, 64.769303461 → 64.769303
    names = sk.pair_periodic(0.0, 60.0, "PB")
    assert names == ["PB1", "PB2", "PB3"]
    on60 = [s for s in sk.segments if s.boundary and abs(math.degrees(math.atan2(s.b[1], s.b[0])) - 60) < 1e-6]
    assert sorted(s.boundary for s in on60) == names


def test_a_missing_partner_is_still_reported():
    sk = Sketch()
    _ray(sk, 0.0, [25.0, 48.0, 73.0])
    _ray(sk, 60.0, [25.0, 49.0, 73.0])  # 1 mm off: no partner
    with pytest.raises(ValueError, match="No periodic partner"):
        sk.pair_periodic(0.0, 60.0, "PB")
