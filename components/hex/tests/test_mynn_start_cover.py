"""RC4: the first radiation call reads the cover MYNN gives the air it is handed, after an analysis and in a fresh start.

THE BREAKAGE THIS PREVENTS (0.7.15): the first call after an analysis paired the analysis's cloud with the forecast's old
cover, so new cloud with an old cover of zero was clear sky: 83 W m-2 too much sun at the ground on 2 July 2025."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import mynn_start_cover as start, radiation_rrfs as rad
from test_default_is_binary32 import default_run  # noqa: F401

NZ, NC, HALO = 30, 5, 2


def test_the_rrfs_suites_apply_it_and_exact_mode_does_not():
    from test_rrfs_fork_corrections import deck, route_namelist
    applied = {mode: route_namelist(deck(), physics_mode=mode).corrections for mode in ("correct", "exact")}
    assert start.FINDING in applied["correct"] and start.FINDING not in applied["exact"]
    skipped = route_namelist(deck() + "\n&nhyd_model config_physics_correct_skip='RC4' /", physics_mode="correct")
    assert start.FINDING not in skipped.corrections


def call(**how):
    return NS(**{**dict(scheme="cld_fraction_mynn", corrections=("RC1", "RC4"), itimestep=1, boundary_layer_ran=False,
                        options={}), **how})


@pytest.mark.parametrize("how, fresh, analysis, asked", [
    ({}, True, False, True), ({"itimestep": 91}, False, True, True), ({"itimestep": 91}, False, False, False),
    ({"itimestep": 91, "boundary_layer_ran": True}, False, True, False), ({"boundary_layer_ran": True}, True, False, False),
    ({"corrections": ("RC1",)}, False, True, False), ({"scheme": "cld_fraction"}, True, False, False)],
    ids=["fresh start", "restart on an analysis", "plain restart", "after MYNN", "fresh, after MYNN", "exact", "another cover"])
def test_only_a_call_before_mynn_on_new_air_asks_for_it(how, fresh, analysis, asked):
    assert start.wanted(call(**how), fresh_start=fresh, analysis=analysis) is asked


def test_the_kernel_is_mynns_own_column_in_both_forms():
    for form in ("fast", "strict"):
        source = start.cuda_source(form)
        assert "f_mym_condensation" in source and source.count('extern "C" __global__') == 1
        assert "goto " not in source and source.count("=true;") == 4     # its four searches leave their loops one way (one_way_out)
    assert "double" not in start.cuda_source("fast").split("mynn_start_cover(")[1]


def column():
    """A moist boundary layer under a cloud deck at levels 10 to 12 and an anvil at 24, and dry air above and beside it."""
    z = 200.0 * (np.arange(NZ) + 0.5)
    t = 298.0 - 6.5e-3 * z
    p = 1.0e5 * np.exp(-z / 7800.0)
    saturated = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    wide = lambda a: np.repeat(np.asarray(a, np.float32)[:, None], NC + HALO, 1)
    qv, qc, qi = wide(0.55 * saturated), np.zeros((NZ, NC + HALO), np.float32), np.zeros((NZ, NC + HALO), np.float32)
    qv[10:13, 1] = saturated[10:13]
    qc[10:13, 1] = 4.0e-4
    qi[24, 2], qv[24, 2] = 5.0e-5, 0.9 * saturated[24]
    return dict(t=wide(t), pres=wide(p), pi=wide((p / 1.0e5) ** (287.0 / 1004.5)), dz=np.full_like(qv, 200.0), qv=qv, qc=qc,
                qi=qi, qs=np.zeros_like(qv))


@pytest.mark.gpu
@pytest.mark.parametrize("run", ["strict", "default"])
def test_the_first_call_after_an_analysis_sees_the_cloud_the_analysis_brought(request, run):
    cp = pytest.importorskip("cupy")
    if run == "default":
        request.getfixturevalue("default_run")
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    state = {name: f32(value) for name, value in column().items()}
    zero, wide = np.zeros((NZ, NC + HALO), np.float32), np.zeros(NC + HALO, np.float32)
    diag = {name: f32(zero) for name in ("cldfrac_bl", "qc_bl", "qi_bl", "cldfrac", "re_cloud", "re_ice", "re_snow", "qsq")}
    diag.update(hpbl=f32(wide + 900.0), ust=f32(wide + 0.3))
    diag["cldfrac_bl"][3, 0] = 0.7                                             # the forecast had cloud here, the analysis none
    prepared = dict(state, pres_hyd=state["pres"], rho=f32(1.0 + zero))
    pools = dict(prepared=prepared, diag_physics=diag, nCellsSolve=NC, itimestep=91, fresh_start=False,
                 mesh=dict(meshDensity=f32(1.0 + wide)), sfc_input=dict(xland=f32(1.0 + wide)), len_disp=3000.0, f_qc=1, f_qi=1)
    slot = NS(pools=pools, scheme="cld_fraction_mynn", corrections=("RC1", "RC2", "RC4"),
              options={"config_convection_scheme": "off"}, itimestep=91)
    kept = cp.asnumpy(diag["cldfrac_bl"]).copy()
    rad.cloudiness_slot(slot)
    np.testing.assert_array_equal(cp.asnumpy(diag["cldfrac_bl"]), kept)          # what 0.7.15 read: cover where cloud was
    pools["start_cover"] = dict(state={name: state[name] for name in ("pi", "dz")},
                                diag={name: diag[name] for name in ("qsq", "hpbl", "ust", *start.COVER)}, cloudpdf=2, closure=2.6)
    rad.cloudiness_slot(slot)
    cover, used = (cp.asnumpy(diag[name]) for name in ("cldfrac_bl", "cldfrac"))
    assert cover[10:13, 1].min() > 0.5 and 0.0 < cover[24, 2] <= 1.0
    assert cover[3, 0] == 0.0 and not cover[:, 3].any()
    assert used[10:13, 1].min() > 0.5 and used[3, 0] == 0.0
    assert not cover[:, NC:].any()                                              # the halo is not the kernel's
    assert np.isfinite(cp.asnumpy(diag["qc_bl"])).all()

    once = cover.copy()
    diag["hpbl"][...] = 0.0                                                     # a fresh start: the depth is the profile's
    diag["cldfrac_bl"][...] = 0.0
    rad.cloudiness_slot(slot)
    again = cp.asnumpy(diag["cldfrac_bl"])
    assert again[10:13, 1].min() > 0.5 and np.abs(again - once).max() < 0.3


@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_the_searches_find_the_levels_their_jumps_found(monkeypatch, numerics):
    """Columns whose mixed layer and tropopause lie at other levels, side by side in a group of 32: the same words."""
    cp = pytest.importorskip("cupy")
    from woof.hex.cuda_backend.aot import direct_image
    from cupy.cuda import compiler, function
    nz, cells = 40, 4096
    rng = np.random.default_rng(5)
    z = 450.0 * (np.arange(nz)[:, None] + 0.5)
    mixed, tropopause = rng.uniform(100.0, 4000.0, cells), rng.uniform(5000.0, 17000.0, cells)
    t = np.maximum(302.0 - 9.8e-3 * np.minimum(z, mixed) - 6.0e-3 * np.maximum(z - mixed, 0.0) + 2.0 * (z > mixed),
                   302.0 - 6.0e-3 * tropopause)
    p = 1.0e5 * np.exp(-z / 7800.0) * np.ones(cells)
    qv = rng.uniform(0.2, 1.0, (nz, cells)) * 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    cloud = np.where(rng.random((nz, cells)) < 0.1, 3.0e-4, 0.0)
    air = dict(t=t, pi=(p / 1.0e5) ** (287.0 / 1004.5), pres=p, dz=np.full_like(t, 450.0), qv=qv, qc=cloud * (t > 260.0),
               qi=cloud * (t <= 260.0), qs=np.zeros_like(t))
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    air = {name: f32(value) for name, value in air.items()}
    now = start.cuda_source(numerics)
    monkeypatch.setattr(start, "_one_way", lambda column: column)
    was, covers = start.cuda_source(numerics), []
    assert "goto " in was and was != now
    for source in (was, now):
        module = function.Module()
        module.load(direct_image(source, start.compile_options(numerics), compiler._get_arch()))
        monkeypatch.setattr(start, "_module", lambda device, form: module)
        diag = {name: cp.zeros((nz, cells), cp.float32) for name in ("qsq", *start.COVER)}
        diag.update(hpbl=cp.zeros(cells, cp.float32), ust=f32(rng.uniform(0.3, 0.3, cells)))
        start.launch(air, diag, f32(np.where(np.arange(cells) % 3, 1.0, 2.0)), cells=cells)
        covers.append([diag[name].get() for name in start.COVER])
    assert (covers[1][0] > 0.0).any() and all(np.array_equal(a, b) for a, b in zip(*covers))
