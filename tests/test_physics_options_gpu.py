"""The experimental physics options' kernels, against what they must do.

Each test states a property of the physics that fails if a term is dropped,
pointed the wrong way or counted twice.  Derivatives: woof.ad.physics_options.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = requires_gpu
F = np.float32
NZ, NY, NX, DX = 20, 41, 61, 3000.0


# ------------------------------------------------------------ cloud shadows
def _sky(qc=None, qi=None, *, mu=0.7071068, toward=(-1.0, 0.0), ground=None, top=10000.0,
         direct=None, diffuse=100.0):
    """A column scheme's answer under the given cloud, and everything the stage reads.

    The open beam is 600 W/m2; the clear-sky flux beside it is the one whose
    molecular diffuse part (optical depth 0.12) leaves that beam.
    """
    import cupy as cp
    through = np.exp(-0.12 / max(mu, 1.0e-3))
    clear = 600.0 * (through + 0.5 * (1.0 - through)) / max(through, 1.0e-6)
    shape = (NZ, NY, NX)
    ground = np.zeros((NY, NX)) if ground is None else ground
    eta = np.linspace(0.0, 1.0, NZ + 1)[:, None, None]
    zw = ground[None] + eta * (top - ground[None])
    zero = np.zeros(shape)
    fields = dict(qc=zero if qc is None else qc, qi=zero if qi is None else qi, qs=zero, qcb=zero, qib=zero,
                  rec=np.full(shape, 10.0), rei=np.full(shape, 40.0), res=np.full(shape, 75.0),
                  rho=np.full(shape, 0.8), dz=zw[1:] - zw[:-1], zw=zw,
                  cosz=np.full((NY, NX), mu), east=np.full((NY, NX), toward[0] / DX),
                  north=np.full((NY, NX), toward[1] / DX), cells=np.full((NY, NX), 1.0 / DX),
                  clear=np.full((NY, NX), clear))
    fields["diffuse"] = np.broadcast_to(np.asarray(diffuse, float), (NY, NX))
    fields = {k: cp.asarray(np.ascontiguousarray(v, dtype=F)) for k, v in fields.items()}
    scratch = _scratch()
    open_beam = 600.0 if direct is None else direct
    fields["direct"] = cp.full((NY, NX), F(open_beam))
    if direct is None:
        # With no clear-sky flux the column keeps the condensate's own depth.
        _run({**fields, "clear": cp.zeros_like(fields["clear"])}, scratch)
        fields["direct"] = fields["direct"] * cp.exp(-scratch["column"] / F(mu))
    return fields, scratch


def _scratch():
    import cupy as cp
    from woof.core.cloud_shadow3d import scratch_shapes
    return {n: cp.zeros(s, cp.float32) for n, s in scratch_shapes(NZ, NY, NX).items()}


def _run(fields, scratch):
    import cupy as cp
    from woof.core.cloud_shadow3d import redistribute
    b, d = redistribute(**fields, scratch=scratch)
    return cp.asnumpy(b), cp.asnumpy(d)


def _slab(level, rows, cols, q=1.5e-3):
    cloud = np.zeros((NZ, NY, NX))
    cloud[level, rows, cols] = q
    return cloud


def test_clear_sky_and_night_come_back_word_for_word():
    import cupy as cp
    for mu in (0.7, 0.02, 0.0, -0.3):
        fields, scratch = _sky(mu=mu, direct=max(0.0, 600.0 * mu))
        b, d = _run(fields, scratch)
        assert np.array_equal(b, cp.asnumpy(fields["direct"]))
        assert np.array_equal(d, cp.asnumpy(fields["diffuse"]))


def test_a_cloud_deck_without_horizontal_structure_changes_nothing():
    import cupy as cp
    deck = np.zeros((NZ, NY, NX)); deck[4:6] = 5.0e-5; deck[14] = 2.0e-5
    for mu in (0.9, 0.5, 0.15):
        fields, scratch = _sky(qc=deck, mu=mu)
        b, d = _run(fields, scratch)
        np.testing.assert_allclose(b, cp.asnumpy(fields["direct"]), rtol=2.0e-5)
        np.testing.assert_allclose(d, cp.asnumpy(fields["diffuse"]), rtol=2.0e-5)


@pytest.mark.parametrize("toward, shift", [((-1.0, 0.0), (0, 1)), ((0.0, 1.0), (-1, 0))])
def test_the_shadow_falls_away_from_the_sun_at_the_height_of_the_cloud(toward, shift):
    """Sun at 45 degrees: a cloud at 8.25 km shades the cell 2.75 cells away."""
    import cupy as cp
    cloud = _slab(16, slice(18, 23), slice(28, 33))
    fields, scratch = _sky(qc=cloud, toward=toward)
    b, _ = _run(fields, scratch)
    dark = np.argwhere(b < 60.0)
    centre = dark.mean(axis=0) - np.array([20.0, 30.0])
    assert abs(centre[0] - 2.75 * shift[0]) < 0.3 and abs(centre[1] - 2.75 * shift[1]) < 0.3
    # The column scheme shaded the cells under the cloud; the one nearest the
    # sun is open now.
    under = cp.asnumpy(fields["direct"])
    sunny = (20 - 2 * shift[0], 30 - 2 * shift[1])
    assert under[sunny] < 1.0 and b[sunny] > 500.0


def test_the_shadow_is_moved_not_made():
    import cupy as cp
    cloud = _slab(12, slice(15, 26), slice(22, 35), q=8.0e-4)
    fields, scratch = _sky(qc=cloud)
    b, d = _run(fields, scratch)
    before_b, before_d = cp.asnumpy(fields["direct"]), cp.asnumpy(fields["diffuse"])
    assert np.abs(b - before_b).max() > 400.0
    missing = 600.0 * NY * NX - before_b.sum(dtype=np.float64)
    # Interpolating the optical depth between columns failed this by 5 %: a
    # half-covered cell was shaded as a covered one.
    assert abs(b.sum(dtype=np.float64) - before_b.sum(dtype=np.float64)) < 0.001 * missing
    assert abs(d.sum(dtype=np.float64) - before_d.sum(dtype=np.float64)) < 1.0e-5 * before_d.sum()


def test_the_shadow_is_the_schemes_own_and_the_beam_never_exceeds_clear_sky():
    """The scheme saw this cloud as half a cover: so is the shadow that moves.

    Adding a full beam to the scheme's remaining one gave 780 W/m2 of direct
    light where an open sky gives 420.
    """
    import cupy as cp
    cloud = _slab(16, slice(18, 23), slice(28, 33))
    fields, scratch = _sky(qc=cloud)
    open_beam = 600.0
    under = cloud.sum(axis=0) > 0
    fields["direct"] = cp.asarray(np.where(under, 0.55 * open_beam, open_beam).astype(F))
    b, _ = _run(fields, scratch)
    assert b.max() <= open_beam * (1.0 + 1.0e-5)
    np.testing.assert_allclose(b[20, 29], open_beam, rtol=1.0e-4)       # the sun reaches under the cloud
    np.testing.assert_allclose(b[20, 33], 0.55 * open_beam, rtol=1.0e-3)  # and its shadow is as deep as it was
    lost = lambda x: (open_beam - x).sum(dtype=np.float64)
    assert abs(lost(b) / lost(cp.asnumpy(fields["direct"])) - 1.0) < 1.0e-3


def test_the_direct_beam_is_bounded_whatever_the_column_scheme_says():
    import cupy as cp
    rng = np.random.default_rng(4)
    cloud = np.where(rng.random((NZ, NY, NX)) > 0.97, rng.random((NZ, NY, NX)) * 1.0e-3, 0.0)
    for mu in (0.9, 0.35, 0.05):
        fields, scratch = _sky(qc=cloud, mu=mu)
        fields["direct"] = cp.asarray((600.0 * rng.random((NY, NX)) ** 3).astype(F))
        b, d = _run(fields, scratch)
        assert b.min() >= 0.0 and b.max() <= 600.0 * (1.0 + 1.0e-5)
        assert np.isfinite(d).all() and d.min() >= 0.0


def test_cloud_sides_light_the_gap_beside_them():
    """Diffuse light rises outside the cloud's footprint and falls under it."""
    import cupy as cp
    cloud = _slab(10, slice(16, 25), slice(25, 36), q=6.0e-4)
    brighter = np.where(cloud.sum(axis=0) > 0, 260.0, 100.0)
    fields, scratch = _sky(qc=cloud, diffuse=brighter)
    _, d = _run(fields, scratch)
    assert d[20, 23] > 100.0 + 5.0          # two cells outside
    assert d[17, 26] < 260.0 - 5.0          # just inside the corner
    assert abs(d[2, 2] - 100.0) < 1.0e-3


def test_fog_below_a_hill_does_not_shade_the_hilltop():
    """The neighbour's layer is under the observer's ground: not on the path.

    Under a low sun, so the ray crosses the valley's columns while it climbs
    the lowest layer; a high sun never left the hill's own column there.
    """
    import cupy as cp
    ground = np.zeros((NY, NX)); ground[:, 30:] = 1500.0
    fog = np.zeros((NZ, NY, NX)); fog[0, :, :30] = 3.0e-3
    fields, scratch = _sky(qc=fog, ground=ground, mu=0.1)
    b, _ = _run(fields, scratch)
    assert b[20, 30:].min() > 590.0
    assert b[20, 5:28].max() < 5.0


def test_a_hills_own_fog_stops_counting_where_the_ray_leaves_the_hill():
    """Past the edge the hill's lowest layer stands over ground a kilometre lower.

    Counted to its top, the fog on the rim would dim the beam as deep inland.
    """
    import cupy as cp
    ground = np.zeros((NY, NX)); ground[:, 30:] = 1500.0
    fog = np.zeros((NZ, NY, NX)); fog[0, :, 30:] = 7.5e-6
    fields, scratch = _sky(qc=fog, ground=ground, mu=0.1)
    b, _ = _run(fields, scratch)
    share = b / 600.0
    column = cp.asnumpy(fields["direct"]) / 600.0
    assert 0.3 < column[20, 30] < 0.45
    np.testing.assert_allclose(share[20, 45], column[20, 45], rtol=1.0e-4)
    assert share[20, 30] > 1.5 * column[20, 30]


def test_rays_that_leave_the_domain_see_their_own_column():
    import cupy as cp
    cloud = np.zeros((NZ, NY, NX)); cloud[16, :, :3] = 1.5e-3
    fields, scratch = _sky(qc=cloud)
    b, _ = _run(fields, scratch)
    np.testing.assert_allclose(b[:, 0], cp.asnumpy(fields["direct"])[:, 0], rtol=1.0e-4)


def test_the_sun_stands_where_the_calendar_puts_it():
    """Azimuth against an independent evaluation, on a grid turned 20 degrees."""
    import cupy as cp
    from datetime import datetime
    from types import SimpleNamespace
    from woof.config import RunConfig, effective_radt_minutes
    from woof.core.cloud_shadow3d import CloudShadow3D

    turn = np.deg2rad(20.0)
    state = SimpleNamespace(elapsed_seconds=0.0, sina=np.sin(turn), cosa=np.cos(turn), msft=1.0)
    cfg = RunConfig(nx=NX, ny=NY, nz=NZ, dx=DX, dy=DX, dt=15.0, ztop=16000.0, run_seconds=60.0, radt=0.0,
                    ra_sw_physics=4, ra_lw_physics=4)
    shadow = CloudShadow3D(start_time=datetime(2025, 5, 19, 22), latitude=35.3, longitude=-97.5, shape=(NY, NX))
    cosz, east, north, cells = shadow.sun(state, cfg, _scratch())
    # 22Z on 19 May at 35.3 N, 97.5 W, at the middle of the radiation
    # interval: declination 19.9, equation of time +3.6 min.
    middle = (3.6 + 0.5 * effective_radt_minutes(cfg)) / 60.0
    hour = np.deg2rad(15.0 * (22.0 + middle - 12.0) - 97.5)
    lat, dec = np.deg2rad(35.3), np.deg2rad(19.9)
    up = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(hour)
    e, n = -np.cos(dec) * np.sin(hour), np.cos(lat) * np.sin(dec) - np.sin(lat) * np.cos(dec) * np.cos(hour)
    assert e < 0 and n < 0.2                      # an afternoon sun, in the west
    x, y = e * np.cos(turn) + n * np.sin(turn), n * np.cos(turn) - e * np.sin(turn)
    got = np.array([float(east[0, 0]), float(north[0, 0])]) * DX
    want = np.array([x, y]) / np.hypot(x, y)
    assert abs(float(cosz[0, 0]) - up) < 0.01
    np.testing.assert_allclose(got, want, atol=0.01)


# ------------------------------------------------------ turbulence, 3-D terms
def _flow(u=0.0, v=0.0, th=None, qke=0.5, ground=None, pblh=1000.0):
    import cupy as cp
    shape = (NZ, NY, NX)
    ground = np.zeros((NY, NX)) if ground is None else ground
    zw = ground[None] + np.linspace(0.0, 1.0, NZ + 1)[:, None, None] * 4000.0
    z = 0.5 * (zw[1:] + zw[:-1])
    th = np.full(shape, 300.0) if th is None else th(z - ground[None])
    full = lambda a: cp.asarray(np.ascontiguousarray(np.broadcast_to(a(z) if callable(a) else a, shape), dtype=F))
    plane = lambda a: cp.asarray(np.ascontiguousarray(np.broadcast_to(a, (NY, NX)), dtype=F))
    return dict(u=full(u), v=full(v), theta=full(th), qv=full(0.0), pblh=plane(pblh), msf=plane(1.0),
                zw=cp.asarray(np.ascontiguousarray(zw, dtype=F)), qke=full(qke))


def _qke(flow, **keys):
    import cupy as cp
    from woof.core.pbl3d import step_qke
    out = cp.zeros_like(flow["qke"])
    step_qke(**flow, out=out, **{**dict(dx=DX, dt=15.0, advect=False), **keys})
    return cp.asnumpy(out)


def test_horizontal_shear_makes_the_energy_the_mixing_removes():
    """u = S y: the gain is 2 K S^2 dt with K = (c dx)^2 S g h."""
    shear = 4.0e-4
    y = np.arange(NY)[None, :, None] * DX
    out = _qke(_flow(u=shear * y))
    k = (0.18 * DX) ** 2 * shear / (1.0 + 0.15 * 3.0 ** 2)
    want = 0.5 + 15.0 * 2.0 * k * shear ** 2
    np.testing.assert_allclose(out[:5, 2:-2, 2:-2], want, rtol=1.0e-5)
    assert want - 0.5 > 1.0e-4


def test_uniform_flow_leaves_the_energy_alone():
    for advect in (False, True):
        out = _qke(_flow(u=12.0, v=-7.0), advect=advect)
        assert np.array_equal(out, np.full_like(out, F(0.5)))


def test_vertical_shear_over_a_slope_is_not_horizontal_shear():
    """u(z) over tilted ground has gradients along the model surfaces only."""
    ground = 60.0 * np.arange(NX)[None, :] * np.ones((NY, 1))
    out = _qke(_flow(u=lambda z: 0.01 * z, ground=ground))
    np.testing.assert_allclose(out[1:-1, 2:-2, 2:-2], 0.5, atol=2.0e-6)


def test_the_wind_carries_the_energy_downwind():
    blob = np.zeros((NZ, NY, NX)) + 0.1
    blob[:, 20, 30] = 4.0
    out = _qke(_flow(u=20.0, qke=blob), advect=True)
    moved = 20.0 * 15.0 / DX * (4.0 - 0.1)
    np.testing.assert_allclose(out[3, 20, 31], 0.1 + min(moved, 0.25 * 0.1), rtol=1.0e-5)
    np.testing.assert_allclose(out[3, 20, 30], 4.0 - moved, rtol=1.0e-5)
    assert out[3, 20, 29] == F(0.1)


def test_only_strongly_stable_air_is_damped():
    neutral = _qke(_flow(u=lambda z: 2.0e-3 * z))
    stable = _qke(_flow(u=lambda z: 2.0e-3 * z, th=lambda h: 290.0 + 0.02 * h))
    assert np.array_equal(neutral[1:-1, 3, 3], np.full(NZ - 2, F(0.5)))
    assert np.all(np.diff(stable[1:6, 3, 3]) > 0.0) and stable[1, 3, 3] < 0.5 - 1.0e-3


# ------------------------------------------------- anisotropic surface layer
def _surface(variant, anisotropic, theta_skin, wind, xland=1.0, steps=40):
    import cupy as cp
    from woof.core.mynn_sfclay import MYNN_SURFACE_INPUTS, MYNN_SURFACE_OUTPUTS, MynnSurfaceResult
    from woof.core.mynn_sfclay import launch_mynn_surface_layer
    tsk, speed = np.meshgrid(np.asarray(theta_skin, float), np.asarray(wind, float), indexing="ij")
    full = lambda v: cp.asarray(np.ascontiguousarray(np.broadcast_to(v, tsk.shape), dtype=F))
    inputs = dict(u1=full(speed), v1=full(0.0), t1=full(285.0), qv1=full(0.004), p1=full(99700.0),
                  rho1=full(1.21), dz1=full(50.0), u2=full(speed * 1.2), v2=full(0.0), dz2=full(60.0),
                  psfc=full(100000.0), tsk=full(tsk), pblh=full(300.0), mavail=full(0.3), hfx=full(0.0),
                  qfx=full(0.0), znt=full(0.1), qsfc=full(0.004), ust=full(0.2), xland=full(xland),
                  snowh=full(0.0))
    assert set(inputs) == set(MYNN_SURFACE_INPUTS)
    result = MynnSurfaceResult(**{n: cp.zeros(tsk.shape, cp.float32) for n in MYNN_SURFACE_OUTPUTS})
    mol, ustm = full(0.0).copy(), full(0.2).copy()
    for step in range(1, steps + 1):
        launch_mynn_surface_layer(inputs, mol, ustm, result, dx=DX, itimestep=step, variant=variant,
                                  anisotropic=anisotropic)
        inputs["ust"] = result.ust.copy()
        mol, ustm = result.mol.copy(), result.ustm.copy()
    return {n: cp.asnumpy(getattr(result, n)) for n in MYNN_SURFACE_OUTPUTS}


VARIANTS = ("wrf_461", "gsl_wrf39")


@pytest.mark.parametrize("variant", VARIANTS)
def test_unstable_land_and_all_water_keep_mynns_words(variant):
    for skins, land in (([290.0, 300.0, 310.0], 1.0), ([278.0, 284.0, 290.0], 2.0)):
        off = _surface(variant, False, skins, [2.0, 6.0, 12.0], land)
        on = _surface(variant, True, skins, [2.0, 6.0, 12.0], land)
        for name in off:
            assert np.array_equal(off[name], on[name]), name


@pytest.mark.parametrize("variant", VARIANTS)
def test_stable_land_exchanges_more_and_solves_its_own_stability(variant):
    winds = [2.0, 4.0, 7.0, 12.0]
    off = _surface(variant, False, [284.5, 282.0, 279.0], winds)
    on = _surface(variant, True, [284.5, 282.0, 279.0], winds)
    assert np.all(on["br"] > 0.0)
    moderate = on["br"] < 0.2
    assert np.all(on["chs"][moderate] > off["chs"][moderate]) and np.all(on["ust"][moderate] >= off["ust"][moderate])
    # Never a runaway: the fitted slopes are at most 2.2 times flatter.
    assert np.all(on["chs"] < 2.5 * off["chs"])
    # z/L satisfies Ri = z/L (ln h - psi_h) / (ln m - psi_m)^2 with the
    # functions the kernel used.
    za, z0 = 25.0, 0.1
    free = on["zol"] < 19.9
    am = np.log((za + z0) / z0) - on["psim"]
    ah = 0.4 * on["ust"] / on["chs"]
    ri = on["zol"] * ah / am ** 2
    np.testing.assert_allclose(ri[free], on["br"][free], rtol=2.0e-3 if variant == "wrf_461" else 4.0e-2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_neutral_limit_is_mynns(variant):
    """Where stability vanishes the two functions meet."""
    skins = 285.0 * (100000.0 / 99700.0) ** (2.0 / 7.0) - np.array([0.02, 0.002])
    off = _surface(variant, False, skins, [15.0])
    on = _surface(variant, True, skins, [15.0])
    gap = np.abs(on["ust"] / off["ust"] - 1.0).ravel()
    assert gap[1] < 2.0e-3 and gap[1] <= gap[0] + 1.0e-5


# ------------------------------------------------------------- P3's wet ice
def _ice(temperature, *, qc=0.0, qr=0.0, qi=1.0e-3, di=4.0e-3, rhoi=150.0, vi=1.5, rh=1.0, zdry=30.0):
    import cupy as cp
    from woof.core.p3_wet_ice import wet_ice_reflectivity
    t = np.atleast_1d(np.asarray(temperature, float))
    p = 70000.0
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    full = lambda v: cp.asarray(np.ascontiguousarray(np.broadcast_to(v, t.shape), dtype=F))
    zwet, fw = cp.zeros(t.shape, cp.float32), cp.zeros(t.shape, cp.float32)
    wet_ice_reflectivity(
        theta=full(t * (1.0e5 / p) ** (2.0 / 7.0)), p=full(p), qv=full(rh * 0.622 * es / (p - es)), qc=full(qc),
        qr=full(qr), nr=full(3000.0 if np.any(np.asarray(qr) > 0) else 0.0), qi=full(qi), di=full(di),
        rhoi=full(rhoi), vi=full(vi), zdry=full(zdry), zwet=zwet, fw=fw)
    return cp.asnumpy(zwet), cp.asnumpy(fw)


def test_dry_cold_ice_and_ice_free_air_keep_p3s_word():
    cold = np.linspace(225.0, 271.0, 40)
    z, fw = _ice(cold)
    assert np.array_equal(z, np.full(40, F(30.0)))
    z, fw = _ice(np.linspace(250.0, 300.0, 40), qi=0.0, zdry=-36.9897)
    assert np.array_equal(z, np.full(40, F(-36.9897))) and np.all(fw == 0.0)


def test_melting_snow_brightens_below_the_freezing_level_and_is_bounded():
    t = 273.15 + np.linspace(0.0, 4.0, 60)
    z, fw = _ice(t)
    lift = z - 30.0
    assert np.all(np.diff(fw) > 0.0) and fw[-1] < 1.0
    assert lift[15] > 1.2                       # one degree into the layer
    assert 4.0 < lift[-1] < 6.5 + 0.01          # a water drop of the same mass
    assert lift[0] < 1.0


def test_small_melting_flakes_wet_faster_than_large_dense_hail():
    _, flake = _ice([274.0], di=2.0e-3, rhoi=80.0, vi=1.0)
    _, stone = _ice([274.0], di=2.5e-2, rhoi=900.0, vi=25.0)
    assert flake[0] > 10.0 * stone[0] > 0.0


def test_wet_growth_needs_more_liquid_than_the_surface_can_freeze():
    """Hail at -8 C: dry in thin cloud, wet in a water-loaded updraft."""
    hail = dict(di=1.5e-2, rhoi=850.0, vi=18.0, qi=4.0e-3, zdry=55.0)
    _, thin = _ice([265.15], qc=1.0e-4, **hail)
    z, loaded = _ice([265.15], qc=5.0e-3, qr=2.0e-3, **hail)
    assert thin[0] < 1.0e-3 and loaded[0] > 0.02
    assert z[0] > 55.1
    _, colder = _ice([250.15], qc=5.0e-3, qr=2.0e-3, **hail)
    assert colder[0] < loaded[0]


def test_rain_takes_no_share_of_the_gain():
    """Where rain makes the reflectivity, wetting the ice moves it little."""
    qr, nr, rho = 3.0e-3, 3000.0, 70000.0 / (287.0 * 274.5)
    rain = 10.0 * np.log10(1.0e18 * rho * 720.0 * qr ** 2 / (nr * (np.pi * 1000.0) ** 2))
    z, fw = _ice([274.5], qr=qr, qi=1.0e-5, zdry=rain)
    assert fw[0] > 0.1 and abs(z[0] - rain) < 0.05


# ----------------------------------------------------------- the derivatives
def test_a_domain_too_large_to_tape_is_refused_with_the_numbers():
    from woof.ad import physics_options
    assert physics_options.shadow_tape_bytes((49, 64, 64), 1024 * 49) == 4096 * 50176 * 20
    with pytest.raises(MemoryError, match=r"4000 x 3000 columns of 49 levels need a tape of .* GiB free"):
        physics_options.shadow_adjoint({}, {}, (49, 3000, 4000))


def test_every_derivative_passes_its_gates():
    from woof.ad import physics_options
    receipt = physics_options.run()
    assert receipt["passed"], receipt["failures"]
