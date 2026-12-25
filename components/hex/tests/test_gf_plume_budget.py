# SPDX-License-Identifier: Apache-2.0
"""WB7: Grell-Freitas moves water and heat between layers and makes none (woof.hex.mpasphys.gf_plume_budget).

The closure is counted on the slot's own output, on the model's layers dp/g: the vapour, cloud water and ice the column
lost is the rain the scheme gave, and cp dT is L times that rain.  MPAS's text fails both, in every column where shallow
convection runs, and exact mode keeps compiling that text."""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof.hex.mpasphys import gf_mpas_v842 as gf
from woof.hex.mpasphys import gf_plume_budget as budget
from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, table_declarations
from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS

G, CP, XLV = 9.80616, 1004.5, 2.5e6


def columns(count=512, nz=55):
    """Warm moist columns over sea and land: deep in the unstable ones, shallow under a dry layer in the others."""
    rng = np.random.default_rng(7)
    faces = 16000.0 * (np.linspace(0, 1, nz + 1) ** 1.6); mid = .5 * (faces[1:] + faces[:-1])
    kind = np.arange(count) % 2                                  # 1: a dry layer above 1.6 km
    t0 = rng.uniform(299., 303., count); lapse = rng.uniform(6.3e-3, 7.4e-3, count)
    temperature = np.maximum(t0 - lapse * mid[:, None], 205.) + np.where(kind & (mid[:, None] > 1600.), 3.0, 0.)
    mixed = np.minimum(mid, 600.)[:, None]
    temperature = np.where(mid[:, None] < 600., t0 - 9.7e-3 * mixed, temperature)
    p = np.empty((nz, count)); face = np.empty((nz + 1, count)); face[0] = 101300.
    qv = np.empty((nz, count))
    for k in range(nz):
        rh = np.where(kind & (mid[k] > 1600.), .25, np.where(mid[k] < 9000., .82, .2)) + rng.uniform(-.03, .03, count)
        tv = temperature[k]
        for _ in range(3):
            face[k + 1] = face[k] * np.exp(-G * (faces[k + 1] - faces[k]) / (287. * tv)); p[k] = .5 * (face[k] + face[k + 1])
            es = 611.2 * np.exp(17.67 * (temperature[k] - 273.15) / (temperature[k] - 29.65))
            qv[k] = rh * .622 * es / (p[k] - es); tv = temperature[k] * (1 + .608 * qv[k])
    return faces, p, face, temperature, qv, tv


def slot(corrections, count=512, nz=55):
    faces, p, face, temperature, qv, _ = columns(count, nz)
    f = lambda x: cp.asarray(np.ascontiguousarray(x), dtype=cp.float32)
    pi = (p / 1e5) ** (287. / CP); rho = p / (287. * temperature * (1 + .608 * qv))
    dz = np.repeat((faces[1:] - faces[:-1])[:, None], count, 1)
    w = np.concatenate([.04 * np.sin(np.pi * np.minimum(faces, 12000.) / 12000.)[:, None].repeat(count, 1)])
    prepared = dict(u_p=f(np.full_like(p, 4.)), v_p=f(np.full_like(p, 1.)), w_p=f(w), t_p=f(temperature), qv_p=f(qv),
                    pres_hyd_p=f(p), pi_p=f(pi), rho_p=f(rho), dz_p=f(dz), pres2_hyd_p=f(face))
    zero = lambda: cp.zeros((nz, count), cp.float32)
    forcing = np.exp(-((faces[:-1] - 700.) / 700.) ** 2)[:, None].repeat(count, 1)
    tend = {name: zero() for name in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "rthratenlw", "rthratensw")}
    tend.update(rthdynten=f(2e-5 * forcing), rqvdynten=f(4e-8 * forcing), rthblten=f(6e-5 * forcing), rqvblten=f(5e-8 * forcing))
    diag = {name: cp.zeros(count, cp.float32) for name in gf._SCATTER_SURFACE_NAMES}
    diag.update({name: zero() for name in ("qc_cu", "qi_cu")})
    diag.update({name: cp.zeros(count, cp.int32) for name in gf.INTEGER_OUTPUTS})
    diag.update(hfx=f(np.full(count, 150.)), qfx=f(np.full(count, 1.2e-4)), gsw=f(np.full(count, 500.)),
                kpbl=cp.full(count, 12, cp.int32))
    zgrid = f(faces[:, None].repeat(count, 1))
    pools = dict(prepared=prepared, mesh=dict(meshDensity=f(np.ones(count)), areaCell=f(np.full(count, 1.2e5 ** 2)), zgrid=zgrid),
                 sfc_input=dict(xland=f(1. + np.arange(count) % 2)), diag_physics=diag, tend_physics=tend,
                 nCellsSolve=count, dt_dyn=720., len_disp=120000.,
                 cu_act_flag=cp.zeros(count, cp.bool_))
    result = gf.run_slot(SimpleNamespace(pools=pools, options=dict(config_convection_scheme=gf.SCHEME, config_gfconv_closure_deep=0,
                                                                   config_gfconv_closure_shallow=8, config_len_disp=120000.),
                                         corrections=corrections, itimestep=9))
    mass = (face[:-1] - face[1:]) / G
    tend = {name: cp.asnumpy(tend[name]).astype(float) for name in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten")}
    rain = cp.asnumpy(diag["raincv"]).astype(float) / 720.
    water = (mass * (tend["rqvcuten"] + tend["rqccuten"] + tend["rqicuten"])).sum(0) + rain
    heat = CP * (mass * tend["rthcuten"] * pi).sum(0) + XLV * (mass * tend["rqvcuten"]).sum(0)
    moved = (mass * np.abs(tend["rqvcuten"])).sum(0)
    return SimpleNamespace(water=water * 3600., heat=heat, rain=rain * 3600., moved=moved * 3600., tend=tend, result=result)


@pytest.fixture(scope="module")
def runs():
    return slot(()), slot(("WB7",))


def test_mpas_text_makes_water_and_heat(runs):
    """The defect, on the exact text: shallow convection rains nothing and leaves the column wetter and warmer."""
    exact, _ = runs
    shallow = (exact.moved > 0) & (exact.rain == 0)
    assert shallow.sum() > 50
    assert np.median(exact.water[shallow]) > .02 and np.median(exact.heat[shallow]) > 10.


def test_the_column_gives_the_rain_it_loses_and_no_more(runs):
    exact, closed = runs
    on = closed.moved > 0
    shallow, deep = on & (closed.rain == 0), closed.rain > .05
    assert shallow.sum() > 50 and deep.sum() > 50
    # what is left is the cloud-top fall-through of single precision and the scheme's floor on dry air
    assert np.abs(closed.water[on]).max() < 1e-3 * closed.moved[on].max()
    assert np.abs(closed.heat[on]).max() < 1e-3 * XLV * closed.moved[on].max() / 3600.
    # and the plumes themselves are the same: the same columns convect
    assert ((exact.moved > 0) == on).mean() > .97


def test_the_text_is_mpas_own_without_the_finding():
    assert gf._lowered_source() == gf._lowered_source(())
    changed = gf._lowered_source(("WB7",))
    assert changed != gf._lowered_source() and changed.count("wb7_scale") > 4 and "wb7" not in gf._lowered_source()


def test_a_changed_source_is_refused_and_not_silently_left_as_it_was():
    with pytest.raises(RuntimeError, match="WB7"):
        budget.corrected(gf._SCHEME_SOURCE.replace(budget._DEEP_AT, "\n"))


def test_the_finding_is_declared_by_every_slot_that_carries_it():
    from woof.hex.physics_suites import load_table
    assert CORRECTIONS_V842["WB7"]["slots"] == {"convection": ("cu_grell_freitas",)}
    assert "WB7" in table_declarations("convection", "cu_grell_freitas", "hex-cuda")
    assert "WB7" not in table_declarations("convection", "cu_ntiedtke", "hex-cuda")
    for route in ("mpasphys_rrfs", "mpasphys_rrfs_44c0849"):
        rows = load_table()[route]["slots"]["convection"]["cuda_entries"]
        for scheme in FORK_CORRECTIONS["WB7"]["schemes"]:
            assert "WB7" in rows[scheme]["corrections"], (route, scheme)


def test_exact_mode_launches_nothing():
    budget.on_model_layers(SimpleNamespace(corrections=()), None, None, None, 64, 55)      # would fail on None
