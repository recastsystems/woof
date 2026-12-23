"""What a radial wind report reads from the model: the right height over sloping ground, and the mean over the beam.

Real case, 21 Dec 2026 08Z, 305,724 reports: report minus background 3.64 m/s rms read at the beam's centre, 3.28 with the
mean over the beam; the beam is 2.5 km deep between its half-power points at 155 km, the median range of a report."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof_rda.engines.fast import multi_radar_obs_gpu as unit


class _Numpy:
    """cupy's names over numpy: the weights are made on the host, and reads are done here without a card."""
    float32, int32, sum = np.float32, np.int32, staticmethod(np.sum)
    asarray = staticmethod(lambda a, dtype=None: np.asarray(a, dtype))
    asnumpy = staticmethod(np.asarray)
    empty = staticmethod(np.empty)
    full = staticmethod(lambda shape, v, dtype=None: np.full(shape, v, dtype))


def _read(interp, f):
    return sum(getattr(interp, f"w{i}") * (interp.wz0 * f[getattr(interp, f"c{i}"), interp.k0]
                                           + interp.wz1 * f[getattr(interp, f"c{i}"), interp.k1]) for i in range(3))


@pytest.fixture
def mesh(monkeypatch):
    monkeypatch.setattr(unit, "cp", _Numpy)
    monkeypatch.setattr(unit.GpuObsInterp3D, "fwd", _read)
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(38.0, 40.0, 0.03), np.arange(-107.0, -105.0, 0.04), indexing="ij"))
    ground = 2500.0 + 700.0 * np.sin(lat * 40.0) * np.cos(lon * 30.0)            # valleys and ridges about 15 km apart
    faces = np.linspace(0.0, 1.0, 81)[None, :]
    z = ground[:, None] + (20000.0 - ground[:, None]) * faces
    mid = 0.5 * (z[:, 1:] + z[:, :-1])
    geom = NS(lat_deg=lat, lon_deg=lon, z_mid_np=mid, z_agl_np=mid - ground[:, None], nCells=len(lat), nVert=80,
              bdyWeight=NS(get=lambda: np.ones(len(lat), "f4")))
    return geom, unit.build_mpas_kdtree(geom)


def test_a_report_reads_the_model_at_its_own_height(mesh):
    geom, tree = mesh
    rng = np.random.default_rng(1)
    lat, lon, h = rng.uniform(38.2, 39.8, 4000), rng.uniform(-106.8, -105.2, 4000), rng.uniform(4000.0, 12000.0, 4000)
    interp, ok = unit.build_obs_interp3d(geom, tree, lat, lon, h)
    np.testing.assert_allclose(interp.fwd(geom.z_mid_np), h[ok], atol=0.5)        # was up to 200 m off


def test_a_radial_wind_is_the_mean_over_the_beam(mesh, tmp_path):
    from woof_rda.obs.nexrad_sites import NEXRAD_SITES
    from woof_rda.obs.radar_3d_obs_builder import write_obs_group_nc4

    geom, tree = mesh
    site = NEXRAD_SITES["KFTG"]                                                   # Denver, 39.79 N 104.55 W
    lat, lon, h = np.array([39.0, 39.5]), np.array([-106.6, -105.3]), np.array([9000.0, 7000.0])
    one = np.ones(2, "f4")
    write_obs_group_nc4(
        tmp_path / "radar_vr.nc4",
        {**{k: (np.asarray(v, "f4"), "") for k, v in dict(latitude=lat, longitude=lon, height=h, sinTilt=0.02 * one,
            stationElevation=site[2] * one, sinAzimuthCosTilt=one, cosAzimuthCosTilt=0 * one).items()},
         "dateTime": (np.full(2, 1000), "seconds since 1970-01-01T00:00:00Z"),
         "stationIdentification": (np.array(["KFTG", "KFTG"], dtype=object), "")},
        {"radialVelocity": (one, one, "m s-1")},
    )
    slot = unit.load_nexrad_window_slots(tmp_path, geom, tree, [1000.0])[1][0]
    km = geom.z_mid_np / 1000.0
    np.testing.assert_allclose(slot.interp.fwd(km), h / 1000.0, atol=2e-3)         # a wind linear in height: no change
    east = (lon - site[1]) * 111.195 * np.cos(np.radians(0.5 * (lat + site[0])))
    dist = np.hypot(np.hypot(east, (lat - site[0]) * 111.195), (h - site[2]) / 1000.0)
    sigma = dist * math.radians(0.925) / (4.0 * math.sqrt(math.log(2.0)))          # km: 0.95 at 195 km
    curved = slot.interp.fwd((km - 8.0) ** 2)
    np.testing.assert_allclose(curved, (h / 1000.0 - 8.0) ** 2 + sigma ** 2, atol=0.03)


def test_a_radial_wind_is_the_airs_not_the_falling_rains(mesh, tmp_path):
    """Rain of 40 dBZ falls at 7 m/s: a beam 17.5 degrees up sees it come 2.2 m/s towards the radar in still air."""
    import netCDF4 as nc
    from woof_rda.obs.radar_3d_obs_builder import write_obs_group_nc4

    geom, tree = mesh
    t = np.repeat((300.0 - 0.0065 * (geom.z_mid_np - 2500.0))[None], 1, 0)              # 273.15 K at 6.6 km
    p = 75000.0 * np.exp(-(geom.z_mid_np - 2500.0) / 8000.0)[None]
    with nc.Dataset(tmp_path / "start.nc", "w") as ds:
        for name, n in (("Time", 1), ("nCells", geom.nCells), ("nVertLevels", 80)):
            ds.createDimension(name, n)
        for name, v in dict(theta=t * (1e5 / p) ** (287.0 / 1004.5), rho=p / (287.0 * t), qv=0 * t).items():
            ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = v
    h = np.array([4500.0, 9000.0, 4500.0])                                               # rain, snow, no reflectivity
    one, sel = np.ones(3, "f4"), 0.3
    write_obs_group_nc4(
        tmp_path / "radar_vr.nc4",
        {**{k: (np.asarray(v, "f4"), "") for k, v in dict(latitude=39.2 * one, longitude=-105.6 * one, height=h, sinTilt=sel * one,
            stationElevation=1700 * one, sinAzimuthCosTilt=one, cosAzimuthCosTilt=0 * one, reflectivity=[40.0, 25.0, np.nan]).items()},
         "dateTime": (np.full(3, 1000), "seconds since 1970-01-01T00:00:00Z"),
         "stationIdentification": (np.array(["KFTG"] * 3, dtype=object), "")},
        {"radialVelocity": (0 * one, one, "m s-1")},
    )
    got = unit.load_nexrad_window_slots(tmp_path, geom, tree, [1000.0], start_nc=tmp_path / "start.nc")[1][0].vr_obs
    air = 75000.0 * np.exp(-(h - 2500.0) / 8000.0) / (287.0 * (300.0 - 0.0065 * (h - 2500.0)))
    fall = np.array([2.6 * 1e4 ** 0.107, 0.817 * 10 ** (2.5 * 0.063), 0.0]) * (1.2 / air) ** 0.4
    np.testing.assert_allclose(got, sel * fall, atol=0.01)
    assert 7.0 < fall[0] < 9.0 and 1.2 < fall[1] < 2.0
