# SPDX-License-Identifier: Apache-2.0
"""``woof sensitivity`` can be asked about rain, 2 m temperature, 10 m wind, gusts and radar, over a place.

It could be asked only about the mean of a model field over grid index ranges (``thp:5-12,70-120,70-120``).  No
card is used here; the card run is in the lane record.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest

from woof.ad.regional import measures


def _grid(ny=40, nx=40, lat0=40.0, lon0=-95.0, d=0.027):
    j, i = np.mgrid[0:ny, 0:nx]
    return lat0 + d * j, lon0 + d * 1.3 * i


def test_a_forecaster_s_names_parse_with_rows_and_columns():
    shapes = {"thp": (10, 40, 40), "u": (10, 40, 41)}
    shapes.update({q: (40, 40) for q in measures.QUANTITIES})
    assert measures.parse("rain", shapes) == ("rain", None)
    name, box = measures.parse("t2:10-20,5-6", shapes)
    assert name == "t2" and box == (slice(10, 21), slice(5, 7))
    with pytest.raises(ValueError, match="rows and columns"):
        measures.parse("t2:1-2,3-4,5-6", shapes)
    with pytest.raises(ValueError, match="rain, t2"):
        measures.parse("snowfall", shapes)


def test_a_point_and_radius_or_a_box_pick_the_columns_and_refuse_the_edge():
    lat, lon = _grid()
    a = measures.area_from_place(lat, lon, at=(40.5, -94.3), radius_km=10.0)
    assert abs(a.weight.sum() - 1.0) < 1e-12 and 5 < int((a.weight > 0).sum()) < 60
    assert "within 10 km of 40.5, -94.3" in a.words
    b = measures.area_from_place(lat, lon, box=(40.3, 40.6, -94.6, -94.2))
    assert (b.weight > 0).sum() > 0 and b.ring == {"box": (40.3, 40.6, -94.6, -94.2)}
    with pytest.raises(ValueError, match="no model column"):
        measures.area_from_place(lat, lon, at=(10.0, 10.0))
    with pytest.raises(ValueError, match="edge of the domain"):
        measures.area_from_place(lat, lon, at=(40.0, -95.0), radius_km=5.0)


def test_minutes_become_steps():
    assert measures.steps_for(15, 15.0) == 60 and measures.steps_for(0.1, 15.0) == 1
    with pytest.raises(ValueError):
        measures.steps_for(0, 15.0)


def test_a_measure_over_an_area_weights_its_columns_and_a_wind_face_takes_its_cell():
    lat, lon = _grid()
    area = measures.area_from_place(lat, lon, at=(40.5, -94.3), radius_km=10.0)
    m = measures.Measure("t2", (40, 40), area=area)
    assert np.allclose(m.weight, area.weight)
    u = measures.Measure("u", (10, 40, 41), area=area)
    assert abs(u.weight.sum() - 1.0) < 1e-12 and not u.weight[:, :, 40].any()


def test_the_radar_derivative_is_the_slope_of_the_radar():
    rng = np.random.default_rng(3)
    n = 50
    rho, t = 1.0 + 0.1 * rng.random(n), 260.0 + 20.0 * rng.random(n)
    q = {"qr": 1e-3 * rng.random(n) + 1e-4, "nr": 1e3 + 1e4 * rng.random(n), "qs": 1e-3 * rng.random(n) + 1e-5,
         "qg": 1e-3 * rng.random(n) + 1e-5}
    ng = 1e3 + 1e3 * rng.random(n)
    dbz, d = measures.reflectivity_columns(rho, t, q["qr"], q["nr"], q["qs"], q["qg"], ng)
    for f in ("qr", "nr", "qs", "qg"):
        h = 1e-6 * q[f]
        up = dict(q, **{f: q[f] + h})
        dn = dict(q, **{f: q[f] - h})
        fd = (measures.reflectivity_columns(rho, t, up["qr"], up["nr"], up["qs"], up["qg"], ng)[0]
              - measures.reflectivity_columns(rho, t, dn["qr"], dn["nr"], dn["qs"], dn["qg"], ng)[0]) / (2 * h)
        assert np.allclose(d[f], fd, rtol=1e-5, atol=1e-9), f
    clear = measures.reflectivity_columns(rho, t, 0 * q["qr"], q["nr"], 0 * q["qs"], 0 * q["qg"], ng)[0]
    assert np.all(clear == 0.0)


def test_the_command_takes_minutes_and_a_place():
    from woof.ad import cli
    p = argparse.ArgumentParser(prog="woof")
    cli.register_cli(p.add_subparsers(dest="command"))
    a = p.parse_args(["sensitivity", "--wrfinput", "DIR", "--minutes", "15", "--measure", "rain",
                      "--at", "42.0,-94.9", "--radius-km", "30"])
    assert a.minutes == 15.0 and a.steps is None and a.at == "42.0,-94.9" and a.radius_km == 30.0
    a = p.parse_args(["sensitivity", "storm32", "--steps", "6", "--measure", "t2", "--box", "41,42,-96,-95"])
    assert a.box == "41,42,-96,-95"


def test_a_map_reads_the_change_of_the_measure_for_a_warmer_block_in_its_own_unit(tmp_path):
    import datetime as dt
    from woof.ad.regional import maps
    nz, ny, nx = 4, 20, 20
    g = {"thp": np.zeros((nz, ny, nx)), "qv": np.zeros((nz, ny, nx)), "u": np.zeros((nz, ny, nx + 1)),
         "v": np.zeros((nz, ny + 1, nx))}
    g["thp"][0, 10, 10] = 2.0              # dJ/dthp at one cell of the lowest level
    g["thp"][3, 10, 10] = 50.0             # above 3 km: not in the block
    g["u"][1, 4, 4] = g["u"][1, 4, 5] = 1.0  # the two faces of one cell
    planes = maps.effects(g, np.array([100.0, 900.0, 2500.0, 5000.0]), dx=3000.0)
    warm = planes["sens_warmer"]
    assert warm[10, 10] == 2.0 and warm[14, 14] == 2.0 and warm[15, 15] == 0.0   # a 27 km (9 cell) square
    assert planes["sens_u_wind"][4, 4] == 2.0 and planes["sens_moister"].max() == 0.0    # both faces in the block
    lat, lon = _grid(ny, nx)
    meas = measures.Measure("t2", (ny, nx), area=measures.area_from_place(lat, lon, at=(40.27, -94.65),
                                                                           radius_km=10.0))
    path = maps.write_netcdf(tmp_path / "s.nc", planes, np.full((ny, nx), 300.0), meas, lat, lon,
                             dt.datetime(2024, 5, 21, 19, 0, tzinfo=dt.timezone.utc), source="test")
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        assert nc["sens_warmer"].units == "K" and abs(float(nc["measured"][0, 0, 0]) - 80.33) < 0.01   # degF
    rows = maps.table(meas, 3000.0)
    assert [r["names"][0] for r in rows] == ["sens_warmer", "sens_moister", "sens_u_wind", "sens_v_wind", "measured"]
    assert "27 km" in rows[0]["title"] and maps.overlays(meas.area)["rings"][0]["radii_km"] == [10.0]
