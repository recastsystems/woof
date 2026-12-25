"""RC3: the first radiation call of an RRFS suite reads TEMPO's sizes of the start's cloud; exact mode keeps the fork's zeros.

THE BREAKAGE THIS PREVENTS (0.7.15): radiation comes before microphysics, so an hrrrv5 forecast's first radiation call took
every snowflake as 10 microns, 22 to 32 times too opaque, for 15 minutes."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import radiation_rrfs as rad, tempo_start_sizes as sizes
from test_default_is_binary32 import default_run  # noqa: F401

NZ, NC, HALO = 6, 5, 2


def test_the_rrfs_suites_apply_it_and_exact_mode_does_not():
    from test_rrfs_fork_corrections import deck, route_namelist
    applied = {mode: route_namelist(deck(), physics_mode=mode).corrections for mode in ("correct", "exact")}
    assert sizes.FINDING in applied["correct"] and sizes.FINDING not in applied["exact"]
    skipped = route_namelist(deck() + "\n&nhyd_model config_physics_correct_skip='RC3' /", physics_mode="correct")
    assert sizes.FINDING not in skipped.corrections


def options(**how):
    return {"config_microp_scheme": "mp_tempo", "config_microp_re": True, "config_tempo_aerosolaware": True,
            "config_tempo_hailaware": True, "config_tempo_ml_for_bl_nc": False, "config_tempo_refl10cm_from_melting": False,
            "config_convection_scheme": "off", "config_len_disp": 3000.0, **how}


class Provider(dict):
    session = NS(layout=NS(indices={("state", "index_ni"): 1, ("state", "index_nc"): 2}))


@pytest.mark.parametrize("corrections, step, how, bound", [
    (("RC3",), 1, {}, True), ((), 1, {}, False), (("RC3",), 2, {}, False), (("RC3",), 1, {"config_microp_re": False}, False),
    (("RC3",), 1, {"config_microp_scheme": "mp_nssl2m"}, False)], ids=["first", "exact", "later", "no-radii", "nssl"])
def test_only_the_first_call_of_a_corrected_tempo_run_is_bound(monkeypatch, corrections, step, how, bound):
    from woof.hex.mpasphys.rrfs import tempo_v303
    monkeypatch.setattr(tempo_v303, "session_tables", lambda provider, resource, flags, corrections: None)
    field = np.zeros((NZ, NC), np.float32)
    provider = Provider(state={"scalars": np.zeros((2, NZ, NC), np.float32)},
                        diag_physics=dict(re_cloud=field, re_ice=field, re_snow=field))
    provider.tempo_v303_resources = {"tables": None, "device_math_source": "x"}
    call = NS(corrections=frozenset(corrections), itimestep=step, options=options(**how))
    assert (sizes.bind(provider, call) is not None) is bound


@pytest.mark.gpu
@pytest.mark.parametrize("run", ["strict", "default"])
def test_the_first_radiation_call_gets_the_sizes_a_step_of_tempo_leaves(request, run):
    cp = pytest.importorskip("cupy")
    if run == "default":                                                       # the suite's own setting is strict
        request.getfixturevalue("default_run")
    from woof.core import tempo_runtime as engine
    from woof.tempo_assets import ensure_tempo_tables
    from woof.hex.mpasphys.rrfs import tempo_v303, tempo_v325
    from woof.hex.mpasphys import resources_build
    tempo_v325._compiled.cache_clear()                                         # a run has one numerics mode; this process has two
    maths = resources_build.tempo_maths(resources_build._vendored_maths())      # what the run compiles TEMPO with
    words = engine.build_blob(ensure_tempo_tables(), hailaware=True, version="v3.2.5")
    tables = cp.asarray(np.asarray(words, np.float64))
    if tempo_v303._fast():
        tables = tempo_v303.fast_tables(tables)
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    zero = np.zeros((NZ, NC + HALO), np.float32)
    t = np.repeat(np.array([285, 268, 255, 243, 232, 220], np.float32)[:, None], NC + HALO, 1)
    p = np.repeat(np.array([95e3, 75e3, 60e3, 48e3, 38e3, 28e3], np.float32)[:, None], NC + HALO, 1)
    qv = np.repeat(np.array([9e-3, 3.4e-3, 1.3e-3, 5e-4, 1.8e-4, 6e-5], np.float32)[:, None], NC + HALO, 1)
    qc, qi, qs, ni, nc = (zero.copy() for _ in range(5))
    qs[2:, 1], qs[2:, 2], qi[4:, 3], ni[4:, 3] = 5e-5, 1e-3, 2e-5, 3e5
    qc[0, 2], nc[0, 2], qc[0, 4], qi[5, 4] = 3e-4, 1e8, 3e-4, 1e-5          # column 4: masses without a number
    diag = {name: f32(zero) for name in ("re_cloud", "re_ice", "re_snow", "cldfrac_bl", "qc_bl", "qi_bl", "cldfrac")}
    bound = dict(ni=f32(ni), nc=f32(nc), radii={name: diag[name] for name in sizes.RADII}, tables=tables,
                 device_math_source=maths, version="v3.2.5", corrections=("RC3",))
    pools = dict(prepared=dict(qv=f32(qv), qc=f32(qc), qi=f32(qi), qs=f32(qs), t=f32(t), pres=f32(p), pres_hyd=f32(p),
                               rho=f32(p / (287.0 * t))), diag_physics=diag, nCellsSolve=NC, itimestep=1, fresh_start=True,
                 mesh=dict(meshDensity=f32(np.ones(NC + HALO))), sfc_input=dict(xland=f32(np.ones(NC + HALO))),
                 len_disp=3000.0, f_qc=1, f_qi=1)
    call = NS(pools=pools, scheme="cld_fraction_mynn", corrections=("RC1", "RC3"), options=options())
    rad.cloudiness_slot(call)
    assert not any(cp.any(diag[name]) for name in sizes.RADII)               # the fork's first call: nothing is sized
    pools["start_sizes"] = bound
    rad.cloudiness_slot(call)
    got = {name: 1e6 * cp.asnumpy(diag[name]) for name in sizes.RADII}

    column = dict(t=t, p=p, dz=zero + 500.0, qv=qv, qc=qc, qi=qi, qs=qs, ni=ni, nc=nc, nwfa=zero + 1e8, nifa=zero + 1e5)
    fields = f32(np.stack([column.get(name, zero) for name in tempo_v325.STATE_FIELDS]))
    out = cp.asnumpy(tempo_v325.launch_columns(fields, tables, dt=0.01, flags=(True, True, False, False, True),
                                               device_math_source=maths, presence=31))
    left = dict(zip(sizes.RADII, 1e6 * out[9:12]))                             # what a step leaves (after 8 surface planes and the echo)
    snow, ice = qs[:, :NC] > 0, (qi > 0)[:, :NC] & (ni > 0)[:, :NC]
    np.testing.assert_allclose(got["re_snow"][:, :NC][snow], left["re_snow"][:, :NC][snow], rtol=0.03)
    np.testing.assert_allclose(got["re_ice"][:, :NC][ice], left["re_ice"][:, :NC][ice], rtol=0.03)
    assert got["re_snow"][:, :NC][snow].min() > 60.0 and 3.0 < got["re_cloud"][0, 2] < 30.0
    assert got["re_cloud"][0, 4] == 0 and got["re_ice"][5, 4] == 0            # no number: RRTMG takes its own size
    assert not any(got[name][:, NC:].any() for name in sizes.RADII)           # the halo is not the kernel's

    bound["corrections"] = tempo_v325.CORRECTIONS                              # the text a plain run compiles, with TP5's snow moments
    for name in sizes.RADII:
        diag[name][...] = 0
    rad.cloudiness_slot(call)
    corrected = 1e6 * cp.asnumpy(diag["re_snow"])[:, :NC][snow]
    np.testing.assert_allclose(corrected, got["re_snow"][:, :NC][snow], rtol=0.3)

    diag["re_snow"][...] = cp.float32(123e-6)                                  # a restart's, a moved region's
    rad.cloudiness_slot(call)
    np.testing.assert_array_equal(cp.asnumpy(diag["re_snow"]), np.float32(123e-6))
