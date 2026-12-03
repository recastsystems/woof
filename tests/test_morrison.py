"""Morrison two-moment microphysics (WRF ``mp_physics=10``).

Most tests here are implementation and self-consistency checks.  In particular,
``np_morrison_column`` is a float64 transcription mirror of woof's arithmetic,
not an oracle.  The byte-unmodified WRF v4.6.1 authority is exercised separately
by ``test_morrison_wrf461_parity.py``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import RunConfig
from woof.core import constants as c


MASS_NAMES = ("qv", "qc", "qr", "qi", "qs", "qg")
NUMBER_NAMES = ("nc", "nr", "ni", "ns", "ng")

# Measured only at the mixed-phase hail Courant discontinuity (k=7) after
# enabling WRF's QSCUTEN number seed.  See the CPU evidence gate below and
# the branch-local explanation in the CUDA-vs-mirror test.
_SEEDED_MIXED_HAIL_NS_MAX_DIFF = 1541.133829009
_SEEDED_MIXED_HAIL_NS_SCALE_128ULP = 1.02e8
_SEEDED_MIXED_HAIL_EFFS_MAX_REL = 0.4004771322
_SEEDED_MIXED_HAIL_EFFS_RTOL = 0.402


def _polysvp_water(t):
    """WRF Morrison Flatau liquid polynomial, source lines 4090-4097."""
    x = np.asarray(t, np.float64) - 273.15
    a = (6.11239921, 0.443987641, 0.142986287e-1,
         0.264847430e-3, 0.302950461e-5, 0.206739458e-7,
         0.640689451e-10, -0.952447341e-13, -0.976195544e-15)
    out = np.full_like(x, a[-1])
    for coeff in a[-2::-1]:
        out = coeff + x * out
    return out * 100.0


def _regime_column(regime: str, nz: int = 28):
    """FP32 WK82-like column spanning one requested phase regime."""
    z = np.linspace(150.0, 13850.0, nz, dtype=np.float64)
    p = 98000.0 * np.exp(-z / 8000.0)
    if regime == "warm":
        temp = 298.0 - 0.0045 * z
        temp = np.maximum(temp, 276.0)
    elif regime == "mixed":
        temp = 289.0 - 0.0065 * z
    elif regime in ("glaciated", "flagged"):
        temp = 263.0 - 0.0030 * z
    else:
        raise ValueError(regime)
    pii = (p / c.P0) ** c.RCP
    theta = temp / pii
    rho = p / (c.RD * temp)
    dz = np.full(nz, z[1] - z[0], dtype=np.float64)
    qvs = c.EP2 * np.minimum(0.99 * p, _polysvp_water(temp)) \
        / (p - np.minimum(0.99 * p, _polysvp_water(temp)))
    # Keep the FP32/FP64 comparison away from the discontinuous corner where
    # a one-ULP cold-process temperature difference decides whether the last
    # ~5e-6 kg/kg of cloud water evaporates or freezes.  The colder levels
    # remain strongly ice-supersaturated and exercise homogeneous freezing.
    cold_rh = np.where(temp <= 233.15, 1.10, 1.04)
    qv = qvs * np.where(temp < 273.15, cold_rh, 1.015)

    cloud = np.exp(-((z - 3500.0) / 2600.0) ** 2)
    precip = np.exp(-((z - 2600.0) / 3000.0) ** 2)
    qc = 1.6e-3 * cloud
    qr = 7.0e-4 * precip
    qi = np.zeros(nz)
    qs = np.zeros(nz)
    qg = np.zeros(nz)
    if regime != "warm":
        cold = temp < 273.15
        qi[cold] = 3.0e-4 * cloud[cold]
        qs[cold] = 8.0e-4 * precip[cold]
        qg[cold] = 3.0e-4 * precip[cold]
    if regime in ("glaciated", "flagged"):
        qc *= 0.15
        qr *= 0.10
        qi += 5.0e-4 * cloud
        qs += 1.2e-3 * precip
        qg += 4.0e-4 * precip

    # WRF concentrations are per kg dry air (wrapper lines 585-588).
    nc = 250.0e6 / rho
    nr = np.where(qr > 0.0, 1.5e6 / rho, 0.0)
    ni = np.where(qi > 0.0, 8.0e4 / rho, 0.0)
    if regime == "flagged":
        # Large cloud ice: ni/qi=1e7 kg-1/(kg kg-1) puts 1/lambda_i
        # beyond WRF's 250 um ice-to-snow recategorization threshold.
        ni = np.where(qi > 0.0, qi * 1.0e7, 0.0)
    ns = np.where(qs > 0.0, 2.0e5 / rho, 0.0)
    ng = np.where(qg > 0.0, 8.0e4 / rho, 0.0)
    def f32(value):
        return np.asarray(value, np.float32)
    return {name: f32(value) for name, value in {
        "theta": theta, "qv": qv, "qc": qc, "qr": qr, "qi": qi,
        "qs": qs, "qg": qg, "nc": nc, "nr": nr, "ni": ni,
        "ns": ns, "ng": ng, "rho": rho, "pii": pii,
        "pressure": p, "dz": dz,
    }.items()}


def _water_mass(column, rho):
    return float(np.sum(sum(np.asarray(column[n], np.float64)
                            for n in MASS_NAMES)
                        * np.asarray(rho, np.float64)
                        * np.asarray(column["dz"], np.float64)))


def test_morrison_config_selector_accepts_10_and_rejects_unknown(tmp_path):
    """The config-file surface exposes WRF's ``mp_physics=10`` selector."""
    from woof.config import load_config

    path = tmp_path / "morrison.toml"
    template = ("[grid]\nnx=3\nny=1\nnz=4\ndx=1000.0\ndy=1000.0\n"
                "ztop=4000.0\n[dynamics]\ndt=6.0\nmoist=true\n"
                "mp_physics={mp}\n"
                "[run]\nrun_seconds=0.0\n")
    path.write_text(template.format(mp=10))
    assert load_config(path).mp_physics == 10
    # 11 (CAM MG) is admitted now; 12 (Milbrandt-Yau three-moment) is not.
    path.write_text(template.format(mp=12))
    with pytest.raises(ValueError, match="mp_physics"):
        load_config(path)


def test_morrison_sedimentation_uses_one_wrf_column_substep_count():
    """Every category uses WRF's fastest-species column-wide ``NSTEP``."""
    from woof.verify.npref import _np_morrison_advect_sedimentation

    # Bottom-to-top storage.  WRF fills a zero fall speed below existing
    # precipitation from the level above (source lines 3505-3537).  Rain's
    # Courant number therefore selects two substeps for snow as well, even
    # though snow alone would select one.
    qdens = {
        "r": np.array([0.0, 1.0]),
        "s": np.array([0.0, 1.0]),
    }
    ndens = {name: value.copy() for name, value in qdens.items()}
    velocities = {
        "r": (np.array([0.0, 1.6]), np.array([0.0, 1.6])),
        "s": (np.array([0.0, 0.6]), np.array([0.0, 0.6])),
    }
    qout, nout, exported, nstep = _np_morrison_advect_sedimentation(
        qdens, ndens, velocities, np.ones(2), dt=1.0)

    assert nstep == 2
    np.testing.assert_allclose(qout["s"], (0.42, 0.49), atol=1e-15)
    np.testing.assert_allclose(nout["s"], qout["s"], atol=1e-15)
    assert exported["s"] == pytest.approx(0.09, abs=1e-15)
    for name in qout:
        assert np.sum(qout[name]) + exported[name] == pytest.approx(
            np.sum(qdens[name]), abs=2e-15)


def test_seeded_mixed_hail_ns_bound_is_measured_and_branch_local():
    """Pin the measured QSCUTEN/Courant A/B, not a dimensional blanket.

    At the one discontinuous mixed-hail cell, the unseeded CUDA/float64
    difference was 1429.43171 m-3.  WRF's QSCUTEN seed changes the CUDA
    result by 112.1748 m-3 but the continuous float64 result by only
    0.4726817 m-3, accounting for the observed seeded 1541.133829 m-3
    difference.  The 128-ULP scale below leaves about one percent headroom
    and remains over 39 times smaller than the removed 4e9 blanket.
    """
    unseeded = 1429.43171
    discontinuous_seed_shift = 112.1748 - 0.4726817
    assert np.isclose(
        unseeded + discontinuous_seed_shift,
        _SEEDED_MIXED_HAIL_NS_MAX_DIFF, rtol=0.0, atol=2.0e-4)

    bound = (128.0 * np.finfo(np.float32).eps
             * _SEEDED_MIXED_HAIL_NS_SCALE_128ULP)
    assert _SEEDED_MIXED_HAIL_NS_MAX_DIFF < bound
    assert bound < 1.011 * _SEEDED_MIXED_HAIL_NS_MAX_DIFF
    assert _SEEDED_MIXED_HAIL_NS_SCALE_128ULP < 4.0e9 / 39.0

    # The same k=7 cell's bounded snow radius moves from 1833.484131 um
    # unseeded to 1798.568604 um seeded while the float64 PSD remains at its
    # 3000 um cap.  Its qs mass still agrees to 1.1e-9 relative, isolating
    # this to the already-masked PSD/Courant diagnostic branch rather than a
    # hydrometeor-state mismatch.  Keep less than 0.4% relative headroom.
    unseeded_effs_rel = abs(1833.484131 - 3000.0) / 3000.0
    seeded_effs_rel = abs(1798.568604 - 3000.0) / 3000.0
    assert np.isclose(unseeded_effs_rel, 0.3888386230, atol=3.0e-10)
    assert np.isclose(
        seeded_effs_rel, _SEEDED_MIXED_HAIL_EFFS_MAX_REL, atol=3.0e-10)
    assert (_SEEDED_MIXED_HAIL_EFFS_MAX_REL
            < _SEEDED_MIXED_HAIL_EFFS_RTOL
            < 1.004 * _SEEDED_MIXED_HAIL_EFFS_MAX_REL)


def test_morrison_final_phase_cleanup_is_mass_and_number_conserving():
    """WRF's post-sedimentation instantaneous phase changes conserve water."""
    from woof.verify.npref import _np_morrison_final_phase_cleanup

    q = {
        "qv": np.zeros(2), "qc": np.array([0.0, 2.0e-4]),
        "qr": np.array([0.0, 3.0e-4]), "qi": np.array([4.0e-4, 0.0]),
        "qs": np.zeros(2), "qg": np.zeros(2),
    }
    n = {
        "nc": np.array([0.0, 2.0e8]), "nr": np.array([0.0, 3.0e5]),
        "ni": np.array([4.0e4, 0.0]), "ns": np.zeros(2),
        "ng": np.zeros(2),
    }
    before = sum(value.copy() for value in q.values())
    temperature = np.array([278.0, 230.0])
    q, n, temperature = _np_morrison_final_phase_cleanup(
        q, n, temperature, np.ones(2), np.array([False, False]))

    np.testing.assert_array_equal(q["qi"], (0.0, 2.0e-4))
    np.testing.assert_array_equal(q["qg"], (0.0, 3.0e-4))
    np.testing.assert_array_equal(q["qc"], (0.0, 0.0))
    np.testing.assert_array_equal(q["qr"], (4.0e-4, 0.0))
    np.testing.assert_array_equal(n["nr"], (4.0e4, 0.0))
    np.testing.assert_array_equal(n["ni"], (0.0, 2.0e8))
    np.testing.assert_array_equal(n["ng"], (0.0, 3.0e5))
    np.testing.assert_allclose(sum(q.values()), before, atol=1e-18)
    assert temperature[0] < 278.0
    assert temperature[1] > 230.0


def test_morrison_final_low_rh_cleanup_returns_tiny_categories_to_vapor():
    """WRF 3729-3761 repeats tiny-category cleanup after fallout."""
    from woof.verify.npref import _np_morrison_final_phase_cleanup

    tiny = 5.0e-9
    q = {"qv": np.array([1.0e-5]), "qc": np.array([tiny]),
         "qr": np.array([tiny]), "qi": np.array([tiny]),
         "qs": np.array([tiny]), "qg": np.array([tiny])}
    n = {name: np.ones(1) for name in NUMBER_NAMES}
    before = sum(value.copy() for value in q.values())
    q, n, temperature = _np_morrison_final_phase_cleanup(
        q, n, np.array([260.0]), np.array([1.0]), np.array([False]),
        pressure=np.array([70000.0]))

    np.testing.assert_allclose(sum(q.values()), before, atol=1e-20)
    assert all(q[name][0] == 0.0 for name in MASS_NAMES if name != "qv")
    assert q["qv"][0] == pytest.approx(before[0], abs=1e-20)
    assert temperature[0] < 260.0


def test_morrison_cloud_sedimentation_uses_tendency_free_nc():
    """INUM=1 DUMFNC is bounded NC3D, not NC3D+NC3DTEN (F:3367-3374)."""
    from woof.verify.npref import (
        _np_morrison_apply_level, _np_morrison_polysvp)

    q = {"qv": 0.010, "qc": 1.0e-3, "qr": 2.0e-4,
         "qi": 0.0, "qs": 0.0, "qg": 0.0}
    n = {"nc": 2.0e8, "nr": 2.0e5, "ni": 0.0, "ns": 0.0, "ng": 0.0}
    temperature, pressure, dt = 285.0, 90000.0, 45.0
    rhoa = pressure / (c.RD * temperature)
    ew = min(0.99 * pressure,
             float(_np_morrison_polysvp(temperature, False)))
    ei = min(ew, 0.99 * pressure,
             float(_np_morrison_polysvp(temperature, True)))
    qvs = c.EP2 * ew / (pressure - ew)
    qvi = c.EP2 * ei / (pressure - ei)
    xlv = 3.1484e6 - 2370.0 * temperature
    xls = 3.15e6 - 2370.0 * temperature + 0.3337e6
    cpm = c.CP * (1.0 + 0.887 * q["qv"])
    _, updated, _, _, sediment_nc = _np_morrison_apply_level(
        q, n, temperature, pressure, rhoa, dt, qvs, qvi,
        xlv, xls, cpm, True)

    assert sediment_nc == pytest.approx(250.0e6 / rhoa)
    assert updated["nc"] != pytest.approx(sediment_nc)


def test_morrison_final_cleanup_uses_latched_conversion_and_stale_cpm():
    """Pin F:3683 and 3729-3849 statement-order carry-ins."""
    from woof.verify.npref import _np_morrison_final_phase_cleanup

    amount = 4.0e-4
    q = {"qv": np.full(2, 0.010), "qc": np.zeros(2),
         "qr": np.zeros(2), "qi": np.full(2, amount),
         "qs": np.zeros(2), "qg": np.zeros(2)}
    n = {"nc": np.zeros(2), "nr": np.zeros(2),
         "ni": np.full(2, 4.0e4), "ns": np.zeros(2),
         "ng": np.zeros(2)}
    stale_cpm = np.array([2000.0, 2000.0])
    q, n, temperature = _np_morrison_final_phase_cleanup(
        q, n, np.array([275.0, 275.0]), np.ones(2),
        np.array([True, False]), pressure=np.full(2, 90000.0),
        xlv_stale=np.full(2, 2.4e6),
        cpm_stale=stale_cpm)

    # The ice-to-snow mask was latched while cold; a later temperature above
    # freezing does not cancel its application.
    assert q["qi"][0] == 0.0
    assert q["qs"][0] == pytest.approx(amount)
    assert n["ns"][0] == pytest.approx(4.0e4)
    assert temperature[0] == 275.0
    # The unlatched second level melts, using the supplied stale CPM rather
    # than a recomputation from the updated state.
    assert q["qi"][1] == 0.0
    assert q["qr"][1] == pytest.approx(amount)
    assert temperature[1] == pytest.approx(
        275.0 - amount * 0.3353e6 / stale_cpm[1])


def test_morrison_final_effc_rebounds_from_transient_nc_before_restore():
    """F:3918-4053 computes EFFC before the fixed-Nc restore."""
    from woof.verify.npref import _np_morrison_slopes

    q = {"c": np.array([2.0e-4]), "r": np.zeros(1),
         "i": np.zeros(1), "s": np.zeros(1), "g": np.zeros(1)}
    transient = {"c": np.array([2.0e7]), "r": np.zeros(1),
                 "i": np.zeros(1), "s": np.zeros(1), "g": np.zeros(1)}
    rho = np.array([1.0])
    temperature = np.array([280.0])
    pressure = np.array([90000.0])
    lam_transient, pgam_transient, _ = _np_morrison_slopes(
        q, transient, rho, temperature, pressure=pressure,
        reset_cloud_number=False)
    lam_fixed, pgam_fixed, _ = _np_morrison_slopes(
        q, transient, rho, temperature, pressure=pressure,
        reset_cloud_number=True)
    eff_transient = ((pgam_transient + 3.0)
                     / (2.0 * lam_transient["c"]) * 1.0e6)
    eff_fixed = (pgam_fixed + 3.0) / (2.0 * lam_fixed["c"]) * 1.0e6

    assert eff_transient[0] != pytest.approx(eff_fixed[0])


@pytest.mark.parametrize("regime", ("warm", "mixed", "glaciated", "flagged"))
@pytest.mark.parametrize("morr_rimed_ice", (0, 1))
def test_morrison_float64_mirror_regimes_conserve_and_bound(
        regime, morr_rimed_ice):
    """Mirror-first gate over warm, mixed, and glaciated WK82 columns."""
    from woof.verify.npref import np_morrison_column

    src = _regime_column(regime)
    rho = (src["pressure"].astype(np.float64)
           / (c.RD * src["theta"].astype(np.float64)
              * src["pii"].astype(np.float64)))
    initial = _water_mass(src, rho)
    out = np_morrison_column(**{k: v.astype(np.float64)
                                for k, v in src.items()}, dt=45.0,
                             morr_rimed_ice=morr_rimed_ice)
    final = _water_mass(out, rho)
    exported = out["precip_step"]
    residual = abs(final + exported - initial)
    assert residual <= 256.0 * np.finfo(np.float64).eps * max(initial, 1.0)

    for name in MASS_NAMES + NUMBER_NAMES:
        assert np.isfinite(out[name]).all(), name
        assert out[name].min() >= 0.0, name
    # Fixed 250 cm-3 droplets and WRF's 0.3e6 m-3 ice-number cap
    # (source lines 1493-1496 and 4044-4053).
    np.testing.assert_allclose(out["nc"], 250.0e6 / rho, rtol=2e-13)
    assert np.all(out["ni"] <= 0.3e6 / rho * (1.0 + 2e-13))
    # Exponential PSD moments remain inside WRF's slope bounds
    # (source lines 3862-4000).  The fixed cloud-droplet number is governed
    # separately by INUM=1 above.
    specs = {
        "r": ("qr", "nr", np.pi * 997.0,
              1.0 / 2800.0e-6, 1.0 / 20.0e-6),
        "i": ("qi", "ni", np.pi * 500.0,
              1.0 / 350.0e-6, 1.0 / 1.0e-6),
        "s": ("qs", "ns", np.pi * 100.0,
              1.0 / 2000.0e-6, 1.0 / 10.0e-6),
        "g": ("qg", "ng", np.pi * (400.0 if morr_rimed_ice == 0 else 900.0),
              1.0 / 2000.0e-6, 1.0 / 20.0e-6),
    }
    for mass, moment, six_c, lam_lo, lam_hi in specs.values():
        active = out[mass] >= 1.0e-14
        lower = out[mass][active] * lam_lo ** 3 / six_c
        upper = out[mass][active] * lam_hi ** 3 / six_c
        assert np.all(out[moment][active] >= lower * (1.0 - 2e-13))
        assert np.all(out[moment][active] <= upper * (1.0 + 2e-13))
    assert out["precip_step"] > 0.0
    if regime == "warm":
        assert out["qr"].max() > src["qr"].max()
    else:
        assert out["qs"].max() > 0.0 and out["qg"].max() > 0.0


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("regime", ("warm", "mixed", "glaciated", "flagged"))
def test_morrison_kernel_water_conservation_is_sedimentation_flux_aware(regime):
    """FP32 column water plus exported bottom flux closes at its floor."""
    import cupy as cp

    from woof.core.morrison import launch_morrison

    col = _regime_column(regime)
    host = {name: np.ascontiguousarray(value[:, None, None])
            for name, value in col.items()}
    dev = {name: cp.asarray(value) for name, value in host.items()}
    p0 = host["pressure"][:, 0, 0].astype(np.float64)
    t0 = (host["theta"][:, 0, 0].astype(np.float64)
          * host["pii"][:, 0, 0].astype(np.float64))
    rho = p0 / (c.RD * t0)
    before = _water_mass({n: host[n][:, 0, 0] for n in MASS_NAMES}
                         | {"dz": host["dz"][:, 0, 0]}, rho)
    precip = {name: cp.zeros((1, 1), cp.float32) for name in
              ("rainnc", "rainncv", "snownc", "snowncv",
               "graupelnc", "graupelncv", "sr")}
    launch_morrison(**dev, **precip, dt=90.0)
    after_host = {n: cp.asnumpy(dev[n])[:, 0, 0] for n in MASS_NAMES}
    after = _water_mass(after_host | {"dz": host["dz"][:, 0, 0]}, rho)
    exported = float(precip["rainncv"][0, 0])
    rel = abs(after + exported - before) / before
    assert rel <= np.finfo(np.float32).eps
    assert min(a.min() for a in after_host.values()) >= 0.0


@pytest.mark.gpu
@requires_gpu
def test_morrison_public_dispatch_allocates_two_moment_state():
    """mp=10 uses persistent state fields; mp=1 retains its original path."""
    import cupy as cp

    from woof.core import microphysics
    from woof.core.diagnostics import update_diagnostics
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced

    cfg = RunConfig(nx=3, ny=1, nz=24, dx=1000.0, dy=1000.0,
                    ztop=12000.0, dt=30.0, run_seconds=0.0,
                    moist=True, mp_physics=10)
    vc = make_vertical_coord(cfg.nz)
    base = make_base_state(vc, lambda z: 300.0 + 0.003 * np.asarray(z),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, vc, base,
                               lambda z: 0.012 * np.exp(-np.asarray(z) / 3000.0))
    state.qc[...] = 1.0e-3
    update_diagnostics(state)
    microphysics.apply(state, cfg, cfg.dt)
    for name in ("qi", "qs", "qg", "nc", "nr", "ni", "ns", "ng"):
        value = getattr(state, name)
        assert value is not None and value.shape == state.p.shape
        assert bool(cp.isfinite(value).all()) and float(value.min()) >= 0.0
    assert float(state.scratch((cfg.ny, cfg.nx), "mp_rainnc").min()) >= 0.0


def test_wk82_morrison_gate_admits_complete_no_pbl_operator():
    from woof.config import validate_run_config
    from woof.verify.cases import wk82

    cfg = replace(wk82.default_config(), mp_physics=10,
                  run_seconds=3600.0)
    admitted = validate_run_config(cfg)
    assert admitted.km_opt == 4 and admitted.bl_pbl_physics == 0
