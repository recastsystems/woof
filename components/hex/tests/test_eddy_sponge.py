"""The eddy sponge: Rayleigh damping of the top levels' departure from the zonal mean, off by default.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, 28 Nov 2026): on the 127-level, 45 km-top grid (``l127-v2``,
``tempo_edmf``, 120 km, GFS 2026-11-25 12Z) the wind of the top two levels ran fast against the GFS analysis
(+1.71 m/s at 1.5 hPa at +12 h) although the zonal-mean flow alone carried no speed excess: the excess was waves
(zonal wavenumber 1 first, rotational and divergent) that the rigid lid reflects.  The MPAS Rayleigh layer damps the
whole wind toward zero, so making it strong enough to remove the waves also braked the jet below (lane W's 1- and
2-day arms).  The eddy sponge damps only the departure from the zonal mean.  These tests hold its arithmetic on the
CPU (a numpy stand-in for CuPy): a flow that depends on latitude alone is left alone, a wave with no zonal
mean is damped at the Rayleigh ramp's rate, two ranks with a reduction give the one-rank tendency, the sums are the
same words on every call, the default is off, and bad values are refused by name.  The same-host exchanger's
reduction is exercised by its own threads test below.
"""
import types

import numpy as np
import pytest

from woof.hex import cuda_upper_damping_v841 as damping
from woof.hex.config_v841 import V841UpperDampingSmagorinskyConfig
from woof.hex.errors import ConfigurationRefusal

CPU = types.SimpleNamespace(**{name: getattr(np, name) for name in dir(np) if not name.startswith("_")})
CPU.asnumpy = np.asarray


def _mesh(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    rows = int(round(180 / damping.EDDY_BAND_DEGREES))  # every band holds edges, as on a global mesh
    lat = np.radians(-90 + damping.EDDY_BAND_DEGREES * (np.arange(n) % rows + rng.uniform(0.01, 0.99, n)))
    lon = 2 * np.pi * (np.arange(n) // rows) / -(-n // rows)  # evenly round each band
    angle = rng.uniform(-np.pi, np.pi, n)
    mesh = types.SimpleNamespace(lat_edge=lat, lon_edge=lon, angle_edge=angle,
                                 dc_edge=rng.uniform(0.8, 1.2, n) * 1.2e5, dv_edge=rng.uniform(0.8, 1.2, n) * 0.7e5)
    return mesh


def _wind(mesh, east, north):
    a = mesh.angle_edge
    un = east * np.cos(a) + north * np.sin(a)
    vt = -east * np.sin(a) + north * np.cos(a)
    return un.astype(np.float32), vt.astype(np.float32)


def _run(mesh, east, north, *, levels=3, days=1.0, bands=None, solved=None):
    un, vt = _wind(mesh, east, north)
    u = np.repeat(un[None, :], 5, 0); v = np.repeat(vt[None, :], 5, 0)
    tend = np.zeros_like(u); rho = np.full_like(u, 0.5)
    bands = bands or damping.EddyZonalBands(mesh, cp=CPU)
    damping.apply_rayleigh_eddy_cuda(tend, rho, u, v, bands=bands, levels=levels, days=days, solved=solved)
    return tend, u


def _jet(lat):
    """A zonal flow with the shape of the December analysis at 29 km: a polar-night jet and summer easterlies."""
    phi = np.degrees(lat)
    return 53.0 * np.exp(-((phi - 65.0) / 11.0) ** 2) - 25.0 * np.exp(-((phi + 15.0) / 20.0) ** 2)


def test_a_zonal_flow_is_left_alone():
    """A wind that depends on latitude alone holds no eddy, whatever its shear, so the sponge must not touch it."""
    mesh = _mesh(40000)
    tend, u = _run(mesh, _jet(mesh.lat_edge) * np.cos(mesh.lat_edge) ** 0.5, 0.0 * mesh.lat_edge, levels=1, days=1.0)
    called_eddy = np.abs(tend[-1]) * 86400.0 / 0.5
    # was 2.7 m/s with the mean held constant across each 2-degree band; the rest is the jet's curvature
    assert called_eddy.max() < 0.5, called_eddy.max()


def test_the_sponge_puts_no_net_push_on_a_band_mean():
    """It removes eddies and leaves the zonal-mean jet, so no latitude band's mean wind may move."""
    mesh = _mesh(40000)
    wave = 12.0 * np.cos(3 * mesh.lon_edge) * np.cos(mesh.lat_edge)
    east = _jet(mesh.lat_edge) * np.cos(mesh.lat_edge) ** 0.5 + wave
    un, vt = _wind(mesh, east, 0.0 * east)
    bands = damping.EddyZonalBands(mesh, cp=CPU)
    mean_east, _ = bands.zonal_means(east[None], 0.0 * east[None])
    held = bands.at_edges(mean_east)
    again, _ = bands.zonal_means(held, 0.0 * held)
    assert np.max(np.abs(again - mean_east)) < 1e-3  # was 0.3 m/s with the band means as node values


def test_a_flow_linear_in_latitude_is_left_alone_exactly():
    mesh = _mesh(40000)
    tend, _ = _run(mesh, 0.7 * np.degrees(mesh.lat_edge), 0.1 * np.degrees(mesh.lat_edge), levels=1, days=1.0)
    inside = np.abs(np.degrees(mesh.lat_edge)) < 70.0  # this flow is not zero at the poles, a real zonal flow is
    assert np.max(np.abs(tend[-1][inside])) * 86400.0 / 0.5 < 1e-3


def test_wave_without_zonal_mean_is_damped_on_the_ramp():
    mesh = _mesh(20000)
    east = 10 * np.cos(mesh.lon_edge); north = 6 * np.sin(2 * mesh.lon_edge)
    tend, u = _run(mesh, east, north, levels=3, days=0.5)
    assert np.all(tend[:2] == 0)  # below the sponge nothing moves
    for j, k in enumerate((2, 3, 4)):
        coefficient = (j + 1) / (3 * 0.5 * 86400.0)
        expected = -0.5 * u[k] * coefficient
        # the band means of the wave vanish to the sampling of each band (equal weights would make them exact)
        assert np.sqrt(np.mean((tend[k] - expected) ** 2)) < 0.05 * np.sqrt(np.mean(expected ** 2))


def test_two_ranks_with_the_reduction_give_the_one_rank_tendency():
    import threading
    n, split = 6000, 2500
    mesh = _mesh(n)
    east = 20 + 10 * np.cos(mesh.lon_edge) * np.cos(mesh.lat_edge); north = 5 * np.sin(mesh.lon_edge)
    whole, _ = _run(mesh, east, north, levels=1)
    # rank 0 holds the edges in mesh order and owns the first `split`; rank 1 holds them rotated and owns the rest
    orders = (np.arange(n), np.r_[np.arange(split, n), np.arange(split)])
    owned = (split, n - split)
    barrier = threading.Barrier(2); deposit = [None, None]; results = [None, None]

    def reducer(rank):
        def reduce(partial):
            deposit[rank] = np.asarray(partial, dtype=np.int64)
            barrier.wait()
            total = deposit[0] + deposit[1]  # rank order
            barrier.wait()
            return total
        return reduce

    def rank(r):
        part = types.SimpleNamespace(**{k: getattr(mesh, k)[orders[r]] for k in vars(mesh)})
        bands = damping.EddyZonalBands(part, cp=CPU, owned_edges=owned[r], reducer=reducer(r))
        tend, _ = _run(part, east[orders[r]], north[orders[r]], levels=1, bands=bands, solved=owned[r])
        results[r] = tend[-1, :owned[r]]

    threads = [threading.Thread(target=rank, args=(r,)) for r in (0, 1)]
    [t.start() for t in threads]; [t.join() for t in threads]
    split_tendency = np.empty(n, np.float32)
    split_tendency[:split] = results[0]; split_tendency[split:] = results[1]
    # integer band sums do not depend on the order edges are added in: the split run is the one-card run, word for word
    assert split_tendency.tobytes() == whole[-1].tobytes()


def test_sums_are_the_same_words_every_call():
    mesh = _mesh()
    east = 15 + 7 * np.cos(3 * mesh.lon_edge); north = 3 * np.sin(mesh.lon_edge)
    bands = damping.EddyZonalBands(mesh, cp=CPU)
    first, _ = _run(mesh, east, north, bands=bands)
    second, _ = _run(mesh, east, north, bands=bands)
    assert first.tobytes() == second.tobytes()


def test_solved_count_leaves_halo_edges_alone():
    mesh = _mesh()
    tend, _ = _run(mesh, 10 * np.cos(mesh.lon_edge), 0 * mesh.lon_edge, solved=3000)
    assert np.all(tend[:, 3000:] == 0) and np.any(tend[:, :3000] != 0)


def test_default_is_off_and_bad_values_are_refused():
    base = dict(config_dt=120.0)
    config = V841UpperDampingSmagorinskyConfig(**base)
    assert config.config_rayleigh_damp_eddy_levels == 0
    config.validate()
    with pytest.raises(ConfigurationRefusal, match="config_rayleigh_damp_eddy_levels"):
        V841UpperDampingSmagorinskyConfig(**base, config_rayleigh_damp_eddy_levels=-1).validate()
    with pytest.raises(ConfigurationRefusal, match="config_rayleigh_damp_eddy_timescale_days"):
        V841UpperDampingSmagorinskyConfig(**base, config_rayleigh_damp_eddy_levels=6,
                                          config_rayleigh_damp_eddy_timescale_days=0.0).validate()
    mesh = _mesh()
    un, vt = _wind(mesh, 0 * mesh.lon_edge + 1, 0 * mesh.lon_edge)
    bands = damping.EddyZonalBands(mesh, cp=CPU)
    with pytest.raises(ValueError, match="level count"):
        damping.apply_rayleigh_eddy_cuda(np.zeros((2, un.size), np.float32), np.ones((2, un.size), np.float32),
                                         un[None].repeat(2, 0), vt[None].repeat(2, 0), bands=bands, levels=3, days=1.0)


def test_a_band_with_no_edges_is_refused():
    mesh = _mesh(200)
    mesh.lat_edge = np.abs(mesh.lat_edge)  # northern hemisphere only: a limited area
    with pytest.raises(ValueError, match="global mesh"):
        damping.EddyZonalBands(mesh, cp=CPU)


def test_same_host_exchanger_reduces_across_rank_threads():
    import threading
    from woof.hex.partition_samehost_v841 import SameHostHaloExchanger

    transport = types.SimpleNamespace(n_ranks=2)
    exchangers = [SameHostHaloExchanger.__new__(SameHostHaloExchanger) for _ in range(2)]
    for rank, exchanger in enumerate(exchangers):
        exchanger.link = transport
        exchanger.tables = types.SimpleNamespace(rank=rank)
    out = [None, None]

    def rank(r):
        out[r] = exchangers[r].allreduce_band_sums(np.array([[r + 1, 10 * (r + 1)]], dtype=np.int64))

    threads = [threading.Thread(target=rank, args=(r,)) for r in (0, 1)]
    [t.start() for t in threads]; [t.join(timeout=30) for t in threads]
    assert out[0].tolist() == out[1].tolist() == [[3, 30]]


@pytest.mark.gpu
def test_card_arithmetic_matches_the_cpu_arithmetic():
    cp = pytest.importorskip("cupy")
    mesh = _mesh(30000)
    east = 25 + 12 * np.cos(mesh.lon_edge) * np.cos(mesh.lat_edge); north = 4 * np.sin(3 * mesh.lon_edge)
    host, u = _run(mesh, east, north, levels=4, days=0.75)
    card_mesh = types.SimpleNamespace(**{k: cp.asarray(v) for k, v in vars(mesh).items()})
    un, vt = _wind(mesh, east, north)
    cu = cp.asarray(np.repeat(un[None, :], 5, 0)); cv = cp.asarray(np.repeat(vt[None, :], 5, 0))
    tend = cp.zeros_like(cu); rho = cp.full_like(cu, 0.5)
    bands = damping.EddyZonalBands(card_mesh, cp=cp)
    cpu_bands = damping.EddyZonalBands(mesh, cp=CPU)
    assert cp.asnumpy(bands.weight_sum).tobytes() == np.asarray(cpu_bands.weight_sum).tobytes()
    damping.apply_rayleigh_eddy_cuda(tend, rho, cu, cv, bands=bands, levels=4, days=0.75)
    np.testing.assert_allclose(cp.asnumpy(tend), host, rtol=1e-5, atol=1e-12)
    again = cp.zeros_like(cu)
    damping.apply_rayleigh_eddy_cuda(again, rho, cu, cv, bands=bands, levels=4, days=0.75)
    assert cp.asnumpy(again).tobytes() == cp.asnumpy(tend).tobytes()


def test_the_mpas_suite_route_refuses_the_option_by_name():
    import argparse
    from woof.hex.forecast_door import native_dynamics_overrides
    with pytest.raises(ValueError, match="config_rayleigh_damp_eddy_levels"):
        native_dynamics_overrides(argparse.Namespace(dynamics=["config_rayleigh_damp_eddy_levels=6"]))
