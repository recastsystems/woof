"""NSSL two-moment in correct mode: three typing errors of the pinned fork text are put right (NS1 to NS3).

THE BREAKAGE THIS PREVENTS.  module_mp_nssl_2mom.F uses the graupel's diameter where the rain's belongs in the rate at
which cloud ice freezes rain, runs a one-moment rate for two-moment rain between 270.15 K and freezing, and drops the
rime density of frozen rain.  Rain in a storm froze up to 3 times too fast on cloud ice, and 0.13 g/kg in a 15 s step
where the scheme means none."""
import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import fork_corrections as fc
from woof.hex.mpasphys.rrfs import mp_nssl2m as m


def test_exact_text_is_untouched_and_each_row_changes_one_statement():
    from woof.hex.mpasphys.rrfs.nssl_math import source
    exact = m.cuda_source(shared_math_source="", numerics="strict")
    assert exact == m.cuda_source(shared_math_source="", numerics="strict", corrections=())
    for finding in m.CORRECTIONS:
        fixed = m.cuda_source(shared_math_source="", numerics="strict", corrections=(finding,))
        old, new = exact.splitlines(), fixed.splitlines()
        # The column and collection copies of the module both carry it.
        assert len(old) == len(new) and len({(a, b) for a, b in zip(old, new) if a != b}) == 1, finding
        assert fc.FORK_CORRECTIONS[finding]["schemes"] == ("mp_nssl2m",)
    maths = source()
    assert m.cuda_source(shared_math_source=maths, numerics="fast", corrections=m.CORRECTIONS) \
        != m.cuda_source(shared_math_source=maths, numerics="fast")


def test_correct_mode_applies_the_rows_where_the_scheme_runs():
    from woof.hex.mpasphys.driver_v842 import Backend
    applied, gaps = fc.active({"microphysics": "mp_nssl2m"}, {"microphysics": Backend.HEX_CUDA}, Backend.HEX_CUDA,
                              Backend.OFF, frozenset())
    assert applied == {"NS1", "NS2", "NS3"} and not gaps


def _freezing(corrections, temperature, ice):
    """Rain lost (g/kg) in one 15 s call by cells that differ only in their cloud ice."""
    cp = pytest.importorskip("cupy")
    from woof.hex.mpasphys.rrfs.nssl_math import source
    nz, nc = 8, 2
    p = np.full((nz, nc), 6.0e4, np.float32)
    exner = (p / 1.0e5) ** np.float32(287.04 / 1004.5)
    rho = p / (287.04 * temperature)
    es = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    state = np.zeros((17, nz, nc), np.float32)
    field = dict(zip(("th", "qv", "qc", "qr", "qi", "qs", "qg", "qh", "nc", "nr", "ni", "ns", "ng", "nh", "nn", "vg",
                      "vh"), state))
    field["th"][:] = temperature / exner
    field["qv"][:] = 0.622 * es / (p - es)
    field["qr"][:], field["nr"][:] = 2.0e-3, 2.0e-3 / (1000 * np.pi / 6 * 1.0e-3 ** 3)
    field["qg"][:], field["ng"][:] = 5.0e-3, 5.0e-3 / (500 * np.pi / 6 * 3.0e-3 ** 3)
    field["vg"][:] = 5.0e-3 / 500
    field["qi"][:, 1], field["ni"][:, 1] = ice, ice / (500 * np.pi / 6 * 1.5e-4 ** 3)
    field["nn"][:] = 6.0e8
    env = np.stack([rho, p, exner, np.full_like(p, 300.0), np.zeros_like(p)]).astype(np.float32)
    arrays = dict(state=cp.asarray(state), environment=cp.asarray(env), surface=cp.zeros((7, nc), "f"),
                  diagnostics=cp.zeros((4, nz, nc), "f"), refl1km=cp.zeros(nc, "f"),
                  rainprod=cp.zeros((nz, nc), "f"), evapprod=cp.zeros((nz, nc), "f"))
    scheme = m.Nssl2Moment(shared_math_source=source(), corrections=corrections)
    errors = scheme.run(arrays, nt=5, nmicro=1, diagnose=0, dbz_due=0, reqc=0, reqi=0, reqs=0, dt=15.0)
    assert not int(errors.max())
    rain = cp.asnumpy(arrays["state"][3]).astype(float)
    return 1.0e3 * float((rain[2:6, 0] - rain[2:6, 1]).mean())


@pytest.mark.gpu
def test_rain_is_not_frozen_by_cloud_ice_above_270_K_and_not_by_the_graupels_size_below():
    warm = _freezing((), 271.65, 5.0e-4), _freezing(m.CORRECTIONS, 271.65, 5.0e-4)
    cold = _freezing((), 264.0, 5.0e-7), _freezing(m.CORRECTIONS, 264.0, 5.0e-7)
    print("g/kg of rain frozen by the ice, fork text and corrected:", warm, cold)
    assert warm[0] > 0.05 and abs(warm[1]) < 0.02 * warm[0]
    assert cold[0] > 1.1 * cold[1] > 0.0
