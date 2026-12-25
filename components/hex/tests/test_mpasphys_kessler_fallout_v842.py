"""Correct mode KS1: Kessler's rain falls through layers of their own depth.

THE BREAKAGE THIS PREVENTS.  The scheme divides the rain flux difference of a layer by the distance between mass
levels.  On stretched levels the two differ, and the rain at the ground was not the water the column gave up."""
import numpy as np
import pytest

from woof.hex.mpasphys import kessler_v842 as k


def _gap(corrections):
    """(rain at the ground, water of column and ground gained from nothing) in mm, after ten 20 s calls."""
    cp = pytest.importorskip("cupy")
    faces = np.concatenate([[0.0], np.cumsum(20.0 * 1.09 ** np.arange(45))])
    z = 0.5 * (faces[1:] + faces[:-1])
    t = 300.0 - 6.5e-3 * z
    p = 1.0e5 * (t / 300.0) ** 5.2559
    pii = (p / 1.0e5) ** 0.2857
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qv = 0.9 * 0.622 * es / (p - es)
    rho = p / (287.0 * t * (1.0 + 1.608 * qv))
    qr = np.where((z > 200) & (z < 5000), 4.0e-3 * np.sin(np.pi * np.clip((z - 200) / 4800, 0, 1)), 0.0)
    column = lambda a: cp.asarray(np.repeat(np.asarray(a)[:, None], 2, 1).astype(np.float32))
    f = dict(t=column(t / pii), qv=column(qv), qc=column(0 * qr), qr=column(qr), rho=column(rho), pii=column(pii),
             dz8w=column(np.diff(faces)))
    heights = k.fallout_heights(column(z), column(faces), corrections)
    mass = f["rho"].astype(cp.float64) * f["dz8w"]
    water = lambda: float((sum(f[q].astype(cp.float64) for q in ("qv", "qc", "qr")) * mass).sum(0)[0])
    before, rain, split = water(), cp.zeros(2, "f"), cp.zeros(2, "f")
    for _ in range(10):
        k.launch_kessler(**f, z=heights, rainnc=rain, rainncv=split, dt_in=20.0, xlv=2.5e6, cp=1004.5, ep2=0.622,
                         svp1=0.6112, svp2=17.67, svp3=29.65, svpt0=273.15, rhowater=1000.0, math_header=k.shared_math_header())
    return float(rain[0]), water() - before + float(rain[0])


def test_KS1_is_requested_for_kessler_and_exact_mode_keeps_the_mass_levels():
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842
    assert CORRECTIONS_V842["KS1"]["slots"] == {"microphysics": ("mp_kessler",)}
    z, faces = np.arange(3.0), np.arange(4.0)
    assert k.fallout_heights(z, faces) is z
    assert np.array_equal(k.fallout_heights(z, faces, ("KS1",)), faces[:3])


@pytest.mark.gpu
def test_the_rain_at_the_ground_is_the_water_the_column_gave_up():
    exact, fixed = _gap(()), _gap(("KS1",))
    print("rain and gap, mm, exact and corrected:", exact, fixed)
    assert abs(exact[1]) > 0.01 * exact[0]
    assert fixed[0] > 1.0 and abs(fixed[1]) < 1.0e-4 * fixed[0]
