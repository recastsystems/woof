"""Morrison REFL_10CM: WRF's melting-particle term is exact mode only.

Defect (3.0.8 candidate usability round, row 8): on the ``woof domain``
default suite (Morrison, mp=10), Great Lakes 424 x 316 x 49 at 3 km, GFS
27 Nov 2026 12Z, composite reflectivity read 45 to 55 dBZ over most of lower
Michigan at F003 under 0.01 to 0.2 in/h.  97 % of the reflectivity at the
column maximum of every >= 45 dBZ column was ``refl10cm_hm``'s Blahak
melting-snow term (module_mp_morr_two_moment.F:4622-4667) one to three
levels below 0 C, where Morrison's snow is a few tens per kg at its 2 mm
slope bound; MRMS had 571 cells >= 35 dBZ at 15Z, the forecast 34,562.
WRF v4.6.1's own Morrison call on the same columns returned the same values,
so the transcription is right and the term is the defect.  Correct mode (the
default) drops it, as TEMPO in this engine and NOAA's MPAS do; exact mode
keeps WRF's routine.  The column below is that case's shape.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode
from woof.config import RunConfig
from woof.verify.npref import np_refl10cm_morrison_column

_TINY = dict(nx=8, ny=6, nz=4, dx=1000.0, dy=1000.0, ztop=10000.0,
             dt=1.0, run_seconds=10.0, moist=True, mp_physics=10)


def _lake_effect_column(nz=30):
    """Snow aloft whose 0 C level sits ~600 m up, snow surviving into the
    +0.5 to +3 C levels below it over rain, numbers as the case had them
    (snow tens per kg, rain hundreds per kg)."""
    z = np.linspace(50.0, 6000.0, nz)
    t = 277.0 - 0.0065 * z                       # 0 C near 600 m
    p = 100000.0 * np.exp(-z / 8000.0)
    qv = np.full(nz, 3.5e-3)
    warm = t > 273.15
    qs = np.where(warm, np.clip(1.0e-4 * (277.15 - t) / 4.0, 0.0, None), 1.0e-4)
    ns = np.where(qs > 0.0, 75.0, 0.0)
    qr = np.where(warm, 2.8e-5, 0.0)
    nr = np.where(qr > 0.0, 435.0, 0.0)
    qg = np.zeros(nz)
    ng = np.zeros(nz)
    return qv, qr, nr, qs, ns, qg, ng, t, p


def _dry_reference(qv, qr, nr, qs, ns, qg, ng, t, p, morr_rimed_ice=1):
    """Rain + dry snow + dry graupel, written from refl10cm_hm directly."""
    pi = 3.1415926535897932384626434
    rhog = 900.0 if morr_rimed_ice == 1 else 400.0
    am = {"r": pi * 997.0 / 6.0, "s": 100.0 * pi / 6.0, "g": rhog * pi / 6.0}
    fac = (0.176 / 0.93) * (6.0 / pi) ** 2
    out = []
    for k in range(t.size):
        rho = 0.622 * p[k] / (287.0 * t[k] * (max(1e-10, qv[k]) + 0.622))
        ze = [1e-22, 1e-22, 1e-22]
        for i, (kind, q, n) in enumerate((("r", qr, nr), ("s", qs, ns), ("g", qg, ng))):
            if q[k] > 1e-9:
                # number and mass per m3; the slope is their ratio
                lam = (am[kind] * 6.0 * n[k] / q[k]) ** (1.0 / 3.0)
                n0 = n[k] * rho * lam
                dielectric = 1.0 if kind == "r" else fac * (am[kind] / 900.0) ** 2
                ze[i] = dielectric * n0 * 720.0 * lam ** -7
        out.append(max(-35.0, 10.0 * np.log10(sum(ze) * 1e18)))
    return np.array(out)


# --------------------------------------------------------------------------
# float64 mirror
# --------------------------------------------------------------------------

def test_mirror_default_is_still_wrfs_routine():
    col = _lake_effect_column()
    assert np.array_equal(np_refl10cm_morrison_column(*col),
                          np_refl10cm_morrison_column(*col, melting=True))


def test_on_the_case_column_the_melting_term_is_the_bright_band():
    col = _lake_effect_column()
    t, qs = col[7], col[3]
    wet = np_refl10cm_morrison_column(*col)
    dry = np_refl10cm_morrison_column(*col, melting=False)
    below = (t > 273.15) & (qs > 1e-9)
    assert below.any()
    # the band the usability round saw: the column maximum is the term's,
    # some 10 dB over the dry sum (44.4 against 34.2 dBZ on this column)
    assert wet.max() - dry.max() >= 8.0
    assert wet.max() >= 40.0 and dry.max() < 35.0
    np.testing.assert_array_equal(wet[t <= 273.15], dry[t <= 273.15])


@pytest.mark.parametrize("morr_rimed_ice", (0, 1))
def test_mirror_without_melting_is_the_dry_rayleigh_sum(morr_rimed_ice):
    col = list(_lake_effect_column())
    col[5] = np.where(col[7] < 268.0, 2.0e-5, 0.0)     # some graupel aloft
    col[6] = np.where(col[5] > 0.0, 30.0, 0.0)
    got = np_refl10cm_morrison_column(*col, morr_rimed_ice=morr_rimed_ice,
                                      melting=False)
    np.testing.assert_allclose(got, _dry_reference(*col, morr_rimed_ice),
                               atol=1e-6)


@pytest.mark.parametrize("morr_rimed_ice", (0, 1))
def test_the_dry_path_matches_the_mirror_on_host_arrays(morr_rimed_ice):
    """The production dry path is array arithmetic on the arrays' own
    device; on NumPy arrays it is the same code the GPU runs."""
    from woof.core.refl import launch_refl10cm_morrison_dry, radar_init
    rng = np.random.default_rng(5)
    col = list(_lake_effect_column())
    col[5] = np.where(col[7] < 268.0, 2.0e-5, 0.0)
    col[6] = np.where(col[5] > 0.0, 30.0, 0.0)
    nz, ny, nx = col[0].size, 2, 3
    host = []
    for i, a in enumerate(col):
        a3 = np.repeat(np.repeat(a[:, None, None], ny, 1), nx, 2)
        if i in (1, 2, 3, 4, 5, 6):
            a3 = a3 * rng.uniform(0.3, 3.0, a3.shape)
        host.append(np.ascontiguousarray(a3, dtype=np.float32))
    rc = radar_init(morr_rimed_ice)
    refl = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    launch_refl10cm_morrison_dry(*host, refl, xam_r=rc.xam_r, xam_s=rc.xam_s,
                                 xam_g=rc.xam_g, gamma4=rc.xcrg[2],
                                 gamma7=rc.xcrg[3])
    for j in range(ny):
        for i in range(nx):
            ref = np_refl10cm_morrison_column(
                *(a[:, j, i].astype(np.float64) for a in host),
                morr_rimed_ice=morr_rimed_ice, melting=False)
            np.testing.assert_allclose(refl[:, j, i], ref, atol=2e-3)
    host[4][3, 1, 2] = 0.0                     # snow mass with no snow number
    launch_refl10cm_morrison_dry(*host, refl, xam_r=rc.xam_r, xam_s=rc.xam_s,
                                 xam_g=rc.xam_g)
    assert np.isnan(refl[3, 1, 2]) and np.isfinite(refl[3, 0, 0])


# --------------------------------------------------------------------------
# who decides
# --------------------------------------------------------------------------

def test_a_default_run_drops_the_melting_term():
    from woof.core.refl import morrison_refl_melting_for
    if correct_mode.STRICT:
        pytest.skip("a strict process forces exact mode")
    assert morrison_refl_melting_for(SimpleNamespace(), RunConfig(**_TINY)) is False


def test_exact_mode_keeps_wrfs_routine():
    from woof.core.refl import morrison_refl_melting_for
    exact = RunConfig(**_TINY, **correct_mode.resolve("exact").settings)
    assert morrison_refl_melting_for(SimpleNamespace(), exact) is True


def test_an_explicit_switch_wins_and_the_mpas_seam_stays_off():
    from woof.core.refl import MPAS_SEAM_STATE_MODULE, morrison_refl_melting_for
    exact = RunConfig(**_TINY, **correct_mode.resolve("exact").settings)
    default = RunConfig(**_TINY)
    assert morrison_refl_melting_for(
        SimpleNamespace(refl10cm_from_melting=False), exact) is False
    assert morrison_refl_melting_for(
        SimpleNamespace(refl10cm_from_melting=True), default) is True
    seam = type("_ColumnBatchState", (), {"__module__": MPAS_SEAM_STATE_MODULE})()
    assert morrison_refl_melting_for(seam, exact) is False


def test_a_configuration_without_a_mode_reads_the_process_default():
    from woof.core.refl import morrison_refl_melting_for
    assert morrison_refl_melting_for(SimpleNamespace(), SimpleNamespace(mp_physics=10)) is (
        not correct_mode.CORRECT_KEYS_DEFAULT)


def test_the_scheme_call_asks_the_rule():
    """The production output path (morrison.apply on a history step) and
    the shared dispatch both pass the rule's answer; neither calls WRF's
    kernel unconditionally."""
    from woof.core import morrison, refl
    apply_src = inspect.getsource(morrison.apply)
    assert "launch_refl10cm_wrf(" not in apply_src
    assert "melting=morrison_refl_melting_for(state, cfg)" in apply_src
    dispatch = inspect.getsource(refl.compute_refl_10cm)
    assert dispatch.count("melting=morrison_refl_melting_for(state, cfg)") == 2


# --------------------------------------------------------------------------
# device paths (GPU)
# --------------------------------------------------------------------------

def _device_case(cp, nz=30, ny=3, nx=7):
    # cupy is imported by each card test itself, so only those tests are marked
    # gpu (tests/conftest.py marks the whole module when a helper imports cupy,
    # which left stage 1 collecting none of this file's CPU cases).
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # pragma: no cover - CPU-only host
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(7)
    col = list(_lake_effect_column(nz))
    col[5] = np.where(col[7] < 268.0, 2.0e-5, 0.0)
    col[6] = np.where(col[5] > 0.0, 30.0, 0.0)
    host = []
    for i, a in enumerate(col):
        a3 = np.repeat(np.repeat(a[:, None, None], ny, 1), nx, 2)
        if i in (1, 2, 3, 4, 5, 6):
            a3 = a3 * rng.uniform(0.3, 3.0, a3.shape)
        host.append(np.ascontiguousarray(a3, dtype=np.float32))
    return cp, host, [cp.asarray(a) for a in host]


@pytest.mark.gpu
@pytest.mark.parametrize("morr_rimed_ice", (0, 1))
def test_device_dry_path_matches_the_float64_mirror(morr_rimed_ice):
    from woof.core.refl import launch_refl10cm_morrison
    cp = pytest.importorskip("cupy")
    cp, host, dev = _device_case(cp)
    nz, ny, nx = host[0].shape
    refl = cp.full((nz, ny, nx), cp.nan, dtype=cp.float32)
    launch_refl10cm_morrison(*dev, refl, morr_rimed_ice=morr_rimed_ice,
                             melting=False)
    got = cp.asnumpy(refl)
    for j in range(ny):
        for i in range(nx):
            ref = np_refl10cm_morrison_column(
                *(a[:, j, i].astype(np.float64) for a in host),
                morr_rimed_ice=morr_rimed_ice, melting=False)
            np.testing.assert_allclose(got[:, j, i], ref, atol=2e-3)


@pytest.mark.gpu
def test_device_dry_path_leaves_an_invalid_number_nan():
    from woof.core.refl import launch_refl10cm_morrison
    cp = pytest.importorskip("cupy")
    cp, host, dev = _device_case(cp)
    dev[4][3, 0, 0] = 0.0                    # snow mass with no snow number
    refl = cp.zeros_like(dev[0])
    launch_refl10cm_morrison(*dev, refl, melting=False)
    got = cp.asnumpy(refl)
    assert np.isnan(got[3, 0, 0])
    assert np.isfinite(np.delete(got.reshape(-1), np.ravel_multi_index((3, 0, 0), got.shape))).all()


def _stub_state(cp, dev):
    names = ("qv", "qr", "nr", "qs", "ns", "qg", "ng")
    slots = {}

    def scratch(shape, name, dtype=np.float32):
        if name not in slots:
            slots[name] = cp.empty(shape, dtype=dtype)
        return slots[name]
    return SimpleNamespace(**dict(zip(names, dev[:7])), p=dev[8],
                           thb=cp.full(dev[0].shape, 300.0, cp.float32),
                           scratch=scratch)


@pytest.mark.gpu
def test_the_default_dispatch_writes_no_bright_band_and_exact_writes_wrfs():
    from woof.core.refl import compute_refl_10cm, launch_refl10cm_morrison
    cp = pytest.importorskip("cupy")
    cp, host, dev = _device_case(cp)
    t, p = dev[7], dev[8]
    wrf = cp.zeros_like(dev[0])
    dry = cp.zeros_like(dev[0])
    launch_refl10cm_morrison(*dev, wrf, melting=True)
    launch_refl10cm_morrison(*dev, dry, melting=False)
    exact = RunConfig(**_TINY, **correct_mode.resolve("exact").settings)
    got_exact = cp.asnumpy(compute_refl_10cm(
        _stub_state(cp, dev), exact, temperature=t, pressure=p)).copy()
    np.testing.assert_array_equal(got_exact, cp.asnumpy(wrf))
    if not correct_mode.STRICT:
        got = cp.asnumpy(compute_refl_10cm(
            _stub_state(cp, dev), RunConfig(**_TINY), temperature=t, pressure=p))
        np.testing.assert_array_equal(got, cp.asnumpy(dry))
        assert cp.asnumpy(wrf).max() - got.max() >= 5.0


@pytest.mark.gpu
def test_aerosol_morrison_takes_the_same_rule():
    from woof.core.morrison_aero import launch_refl_morrison_aero
    from woof.core.refl import launch_refl10cm_morrison
    cp = pytest.importorskip("cupy")
    cp, host, dev = _device_case(cp)
    aero_dry = cp.zeros_like(dev[0])
    mp10_dry = cp.zeros_like(dev[0])
    aero_wet = cp.zeros_like(dev[0])
    launch_refl_morrison_aero(*dev, aero_dry, melting=False)
    launch_refl_morrison_aero(*dev, aero_wet, melting=True)
    launch_refl10cm_morrison(*dev, mp10_dry, melting=False)
    np.testing.assert_allclose(cp.asnumpy(aero_dry), cp.asnumpy(mp10_dry), atol=1e-3)
    assert cp.asnumpy(aero_wet).max() - cp.asnumpy(aero_dry).max() >= 5.0
