"""Water budget and flood wave of single reaches, routed on the card as a run routes them.

Breakage it guards (2026-12-21): the fast default stepped every reach, whatever
its length, with t-route's Muskingum-Cunge step, which weights the old flow with
the new coefficients. A reach then made water while its flow rose: 1.07 times
the inflow left a 4.3 km reach (the median of the worldwide fabric), 1.4 times
an 11.8 km reach and 2.8 times a 23.6 km reach, with the peak up to 29 h early.
The fast step now carries each reach's storage and steps a long reach in pieces
of about 500 m. Strict numerics keep t-route's answer and are not judged here.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof.hydro.reservoirs import CONTROLS, PARAMETERS, SOURCE_PIN, Reservoirs
from woof.hydro.troute_mc import MuskingumCunge, ReservoirLevel
from woof.numerics import is_strict

keeps_water = pytest.mark.skipif(is_strict(), reason="strict keeps t-route's own step")
DT = 300.0
STEPS = 12 * 72
# Reach length (m), bed slope, drainage (km2), and the peak (m3/s) and the mean
# time (h) of the wave at the reach's end from a conservative finite-volume
# solution: dA/dt + dQ/dx = 0 with Q = Manning(h) sqrt(s0 - dh/dx) on 100 m
# cells, the full channel's flow kept over the banks. On 200 m cells the peaks
# move by at most 2.4 % and the times by at most 0.11 h.
CASES = (
    (4335.0, 0.0005, 100.0, 9.26, 19.76),
    (11834.0, 0.0005, 100.0, 4.91, 31.89),
    (23587.0, 0.0005, 100.0, 2.51, 45.47),
    (11834.0, 0.0020, 100.0, 5.01, 22.42),
    (23587.0, 0.0020, 100.0, 5.01, 27.69),
    (11834.0, 0.0070, 100.0, 9.37, 16.90),
    (23587.0, 0.0070, 100.0, 9.37, 20.03),
    (4335.0, 0.0020, 1000.0, 49.97, 15.91),
    (23587.0, 0.0070, 1000.0, 51.84, 17.87),
    (11834.0, 0.0070, 10000.0, 239.15, 15.04),
)


def _flood(area, t):
    base, peak = 0.0005 * area, 0.12 * area * (area / 100) ** -0.35
    x = max(0.0, (t - 6 * 3600.0) / (6 * 3600.0))
    return base + (peak - base) * (x * np.exp(1 - x)) ** 4


def _router(parameters, state, lateral, dt=DT):
    n = len(parameters)
    return MuskingumCunge(
        dt_seconds=dt, parameters=cp.asarray(parameters, cp.float32), state=cp.asarray(state, cp.float32),
        lateral=cp.asarray(lateral, cp.float32), upstream_offsets=cp.zeros(n + 1, cp.int32),
        upstream_indices=cp.zeros(0, cp.int32), ordered_nodes=cp.arange(n, dtype=cp.int32),
        level_offsets=[0, n], boundary_previous=cp.zeros(n, cp.float32),
        boundary_current=cp.zeros(n, cp.float32),
        identity=dict(network_sha256="reaches", parameters_sha256="reaches",
                      ordering_sha256="reaches", time_origin="reaches"))


def _reach(length, slope, area):
    top = 2.44 * area ** 0.34
    return [length, 0.6 * top, top, 3 * top, 0.055, 0.11, 0.584 * area ** -0.1, slope]


def _run(router, inflow):
    """Outflow (steps + 1, reaches) for an inflow of the same shape."""
    a = router.arrays
    out = np.empty_like(inflow)
    out[0] = a["state"][:, 0].get()
    for k in range(1, len(inflow)):
        a["boundary_previous"][:] = cp.asarray(inflow[k - 1], cp.float32)
        a["boundary_current"][:] = cp.asarray(inflow[k], cp.float32)
        router.launch(router.dt_seconds)
        out[k] = a["state"][:, 0].get()
    return out


def _stored(router):
    a = router.arrays
    if "segments" not in a:          # t-route's step carries no storage
        return np.zeros(a["state"].shape[0])
    water = a["segments"][:, 2].get().astype(np.float64)
    offsets = a["segment_offsets"].get()
    return np.add.reduceat(water, offsets[:-1])


@keeps_water
def test_a_flood_keeps_its_water_and_its_peak():
    inflow = np.array([[_flood(c[2], k * DT) for c in CASES] for k in range(STEPS + 1)])
    state = np.zeros((len(CASES), 3))
    state[:, 0] = inflow[0]
    router = _router([_reach(*c[:3]) for c in CASES], state, np.zeros(len(CASES)))
    before = _stored(router)
    out = _run(router, inflow)
    after = _stored(router)
    volume = lambda q: DT * (q.sum(0) - 0.5 * (q[0] + q[-1]))
    ratio = (volume(out) + after - before) / volume(inflow)
    peak = out.max(0) / np.array([c[3] for c in CASES])
    wave, hours = out - out[0], np.arange(len(out))[:, None] * DT / 3600
    late = (hours * wave).sum(0) / wave.sum(0) - np.array([c[4] for c in CASES])
    print("volume", np.round(ratio, 5), "\npeak", np.round(peak, 2), "\nhours", np.round(late, 1))
    assert np.abs(ratio - 1).max() < 1e-5
    assert np.abs(peak - 1).max() < 0.08
    assert np.abs(late).max() < 0.75


@keeps_water
def test_steady_lateral_inflow_leaves_the_reach_whole():
    lengths = (300.0, 4335.0, 11834.0, 56747.0)
    lateral = np.array([0.02, 0.4, 1.5, 6.0])
    router = _router([_reach(length, 0.002, 200.0) for length in lengths], np.zeros((4, 3)), lateral)
    before = _stored(router)
    assert (before == 0).all()
    out = _run(router, np.zeros((12 * 24 * 12 + 1, 4)))
    np.testing.assert_allclose(out[-1], lateral, rtol=2e-4)
    gained = DT * (len(out) - 1) * lateral - DT * (out.sum(0) - 0.5 * (out[0] + out[-1]))
    np.testing.assert_allclose(_stored(router), gained, rtol=1e-3)


@keeps_water
def test_a_dry_reach_stays_dry_and_a_drained_one_never_goes_negative():
    state = np.array([[0.0, 0, 0], [30.0, 0, 0]])
    router = _router([_reach(9000.0, 0.02, 500.0)] * 2, state, np.zeros(2))
    start = _stored(router)
    out = _run(router, np.zeros((STEPS + 1, 2)))
    assert (out[:, 0] == 0).all() and (out >= 0).all()
    released = DT * (out[:, 1].sum() - 0.5 * (out[0, 1] + out[-1, 1]))
    assert released + _stored(router)[1] == pytest.approx(start[1], rel=1e-5)
    assert (np.diff(out[1:, 1]) <= 1e-4).all()


@keeps_water
def test_a_wave_over_the_banks_leaves_as_one_wave():
    # Breakage (2026-12-22): just over the banks composite Manning gives less
    # flow than the full channel. A nearly flat reach of the New Mexico network
    # held its water there and let 0.81 m3/s out in one spike from an inflow
    # that never passed 0.29.
    reach = [1533.0, 11.39, 18.98, 56.95, 0.06, 0.12, 0.3255, 1e-5]
    wave = lambda t: 0.10 + 1.40 * np.exp(-((t - 60 * 3600.0) / (20 * 3600.0)) ** 2)
    inflow = np.array([[wave(k * DT)] for k in range(12 * 24 * 14 + 1)])
    router = _router([reach], [[inflow[0, 0], 0, 0]], np.zeros(1))
    out = _run(router, inflow)[:, 0]
    travelled = np.abs(np.diff(out)).sum()
    print("largest outflow", out.max(), "travelled", travelled, "one crest", 2 * out.max() - out[0] - out[-1])
    assert out.max() <= inflow.max()
    # one wave in, one wave out: up once, down once
    assert travelled == pytest.approx(2 * out.max() - out[0] - out[-1], rel=0.05)


@keeps_water
def test_a_fast_river_neither_makes_water_nor_spikes():
    # Breakage (2026-12-22): where the wave crosses a piece in much less than a
    # step, storage could fall below what the next step's outflow took and was
    # reset to zero, which made water: on 250 m pieces of the New Mexico network
    # some reaches grew without bound. A sudden front also left as one spike.
    slopes = (0.01, 0.03, 0.08)
    inflow = np.full((STEPS // 3 + 1, len(slopes)), 20.0)
    inflow[36:72], inflow[72:80] = 1500.0, 90.0
    router = _router([_reach(20000.0, s, 5000.0) for s in slopes], [[20.0, 0, 0]] * len(slopes), np.zeros(len(slopes)))
    before = _stored(router)
    out = _run(router, inflow)
    volume = lambda q: DT * (q.sum(0) - 0.5 * (q[0] + q[-1]))
    ratio = (volume(out) + _stored(router) - before) / volume(inflow)
    print("fast river: volume", ratio, "largest outflow", out.max(0))
    assert np.abs(ratio - 1).max() < 1e-5
    assert (out.max(0) <= 1500.0 * (1 + 1e-6)).all() and (out.max(0) > 1200.0).all()


def _lake(*, area_km2, weir_m, stage_m, own_runoff, inflow):
    """A lake (node 0) above one reach (node 1), as the router steps them."""
    arrays = {key: cp.zeros(1, cp.float32) for key in (
        "previous_inflow", "inflow", "lateral", "initial_height",
        "levelpool_release", "levelpool_height")}
    arrays["height"] = cp.full(1, stage_m, cp.float32)
    # area, weir, maximum, weir coefficient, weir length, dam length, orifice,
    # orifice coefficient, orifice area
    arrays["parameters"] = cp.asarray(
        [[area_km2], [weir_m], [weir_m + 5], [0.4], [10], [10], [weir_m - 8], [0.1], [0.01]], cp.float32)
    arrays.update({key: cp.zeros(1, cp.int32) for key in ("indices", "dynamic_type", "active_source", "fault")})
    arrays["types"] = cp.ones(1, cp.int32)
    arrays["offsets"] = cp.zeros(2, cp.int64)
    arrays.update({key: cp.zeros(1, cp.float64) for key in ("clock", "release", "assimilated")})
    arrays["carriers"], arrays["controls"] = cp.zeros((3, 1), cp.float64), cp.zeros((8, 1), cp.float64)
    arrays["series"], arrays["times"] = cp.empty(0, cp.float64), cp.empty(0, cp.float64)
    reservoirs = Reservoirs(arrays, dict(
        parameter_columns=PARAMETERS, control_columns=CONTROLS, source_pin=SOURCE_PIN, validated_csr=True,
        network_sha256="lake", parameters_sha256="lake", series_sha256="lake", time_origin="lake",
        reservoir_order_sha256="lake"))
    router = MuskingumCunge(
        dt_seconds=DT, parameters=cp.asarray([[0] * 8, _reach(1500.0, 0.01, 50.0)], cp.float32),
        state=cp.zeros((2, 3), cp.float32), lateral=cp.asarray([own_runoff, 0], cp.float32),
        upstream_offsets=cp.asarray([0, 0, 1], cp.int32), upstream_indices=cp.zeros(1, cp.int32),
        ordered_nodes=cp.ones(1, cp.int32), level_offsets=[0, 0, 1],
        boundary_previous=cp.asarray([inflow, 0], cp.float32),
        boundary_current=cp.asarray([inflow, 0], cp.float32),
        identity=dict(network_sha256="lake", parameters_sha256="lake", ordering_sha256="lake", time_origin="lake"))
    router.bind_level_hooks({0: [ReservoirLevel(
        router, reservoirs, rows=cp.zeros(1, cp.int32), node_indices=cp.zeros(1, cp.int32),
        selection_sha256="lake", mapping_sha256="lake", validated_mapping=True)]})
    return router, reservoirs


def _lake_budget(days, area_km2, **options):
    """(water stored + water released) over (water that came in), and the last release."""
    router, reservoirs = _lake(area_km2=area_km2, **options)
    a = reservoirs.arrays
    stage = lambda: float(a["stage" if "stage" in a else "height"].get()[0])
    start, released = stage(), cp.zeros(1, cp.float64)
    for _ in range(int(days * 86400 / DT)):
        router.launch(DT)
        released += a["release"] * DT
    came = (options["own_runoff"] + options["inflow"]) * days * 86400
    return ((stage() - start) * area_km2 * 1e6 + float(released.get()[0])) / came, float(a["release"].get()[0])


def test_a_lake_receives_all_the_runoff_of_its_own_basin():
    # Breakage (2026-12-21): the lake's own catchment runoff was handed to the
    # level pool as its "lateral", of which its Runge-Kutta stages take 50.25 %.
    share, release = _lake_budget(20, 0.5, weir_m=20.0, stage_m=20.0, own_runoff=0.4, inflow=0.0)
    print("share", share, "release", release)
    assert release == pytest.approx(0.4, rel=1e-2)
    assert share == pytest.approx(1.0, rel=1e-2)


@pytest.mark.skipif(is_strict(), reason="strict carries t-route's float stage")
def test_a_high_lake_keeps_a_small_inflow():
    # Breakage (2026-12-21): the stage was carried as float metres above sea
    # level. At 2,000 m one step of it on a 100 km2 lake is the water of 41 m3/s
    # over 300 s, so 3 m3/s never raised the lake and never left it either.
    share, release = _lake_budget(30, 100.0, weir_m=2000.0, stage_m=2000.0, own_runoff=0.5, inflow=2.5)
    print("share", share, "release", release)
    assert share == pytest.approx(1.0, rel=1e-3)
    assert release > 0.05
