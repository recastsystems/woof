"""A radar echo asks for saturated air inside the cloud, not in the rain below it.

HRRR analysis of 15 July 2026 21Z, 33-45 N 121-104 W: under echo of 25 dBZ or more at 1 km, 1,479 points at 700 hPa lie below
the lifting level of the surface air; their median relative humidity is 0.57 and the target asked for 0.97 to 1.00."""
from types import SimpleNamespace as NS

import netCDF4 as nc
import numpy as np

from woof_rda.engines.fourdvar import obs_and_b_gpu as unit


class _Numpy:
    asarray = staticmethod(lambda a, dtype=None: np.asarray(a, dtype))
    asnumpy = staticmethod(np.asarray)


def _start(path, t_c, rh, p=85000.0):
    t = np.asarray(t_c) + 273.15
    e = np.asarray(rh) * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qv = 0.622 * e / (p - e)
    with nc.Dataset(path, "w") as ds:
        for name, n in (("Time", 1), ("nCells", len(t)), ("nVertLevels", 2)):
            ds.createDimension(name, n)
        for name, v in dict(theta=t * (1e5 / p) ** (287.0 / 1004.5), qv=qv, rho=(p - e) / (287.0 * t)).items():
            ds.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[:] = np.repeat(v[:, None], 2, 1)[None]


def test_no_saturation_is_asked_below_the_cloud_base(tmp_path, monkeypatch):
    monkeypatch.setattr(unit, "cp", _Numpy)
    _start(tmp_path / "start.nc", [33.0, 20.0], [0.22, 0.95])                     # a hot dry afternoon; a rain-cooled one
    base = unit.lifting_level_agl(tmp_path / "start.nc")
    # 122 to 125 m for each kelvin between temperature and dew point (8.4 C at 33 C and 22%; 19.2 C at 20 C and 95%)
    np.testing.assert_allclose(base, [123.5 * 24.6, 123.5 * 0.8], rtol=0.06)
    agl = np.tile(np.arange(100.0, 9000.0, 400.0), (2, 1))
    level = np.tile(np.arange(agl.shape[1]), 2)
    cell = np.repeat([0, 1], agl.shape[1])
    slot = NS(n_echo=len(cell), z_obs=np.full(len(cell), 40.0), is_clear_air=np.zeros(len(cell), bool), interp=NS(c0=cell, k0=level))
    rh = unit.build_nexrad_cloud_rh_slot(slot, NS(nVert=agl.shape[1], z_agl_np=agl), z_thresh_dbz=25.0, cloud_base_agl=base)
    lowest = [agl[c, rh.lev_idx[rh.cell_idx == c]].min() for c in (0, 1)]
    assert 2900.0 < lowest[0] < 3400.0
    assert lowest[1] == 500.0


def test_both_4dvar_runners_pass_the_cloud_base():
    from pathlib import Path

    here = Path(unit.__file__).parent
    for name in ("runner.py", "distributed_4dvar.py"):
        text = (here / name).read_text(encoding="utf-8")
        assert text.count("build_nexrad_cloud_rh_slot(") == text.count("cloud_base_agl=cloud_base") == 1
