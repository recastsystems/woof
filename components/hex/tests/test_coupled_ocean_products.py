"""A coupled run's ocean maps from the products stage, and the gfs-sfcf sea ice of a coupled mEVP run.

THE BREAKAGE THESE PREVENT (0.7.6 fold B fix list, item 5): ``woof hex products`` on a coupled run rendered no SST, SST
change, currents, sea level or sea ice (the maps came from standalone scripts), and under mEVP the gfs-sfcf ``icec``
kept the static analysis ice while the physics ran on the coupled ice."""

import json

import numpy as np
import pytest

from woof.hex import coupled_ocean_products as cop
from woof.hex import gfs_history as g


def _grid(tmp_path, tripolar=True):
    """A small 2 degree ocean grid file with a land block (kmt 0) over 0-40 E, 0-40 N."""
    lat_e, lon_e = np.linspace(-80, 90, 86), np.linspace(-180, 180, 181)
    lat1, lon1 = 0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:])
    lon2, lat2 = np.meshgrid(lon1, lat1)
    kmt = np.full(lat2.shape, 20, np.int32)
    kmt[(lat2 > 0) & (lat2 < 40) & (lon2 > 0) & (lon2 < 40)] = 0
    path = tmp_path / "grid.npz"
    if tripolar:
        np.savez(path, lat_t2=lat2, lon_t2=lon2, kmt=kmt)
    else:
        np.savez(path, lat_edges_deg=lat_e, lon_edges_deg=lon_e, kmt=kmt)
    return path, lat2, lon2, kmt > 0


def _run(tmp_path, *, mevp=True):
    run = tmp_path / "run"
    out = run / "coupled-ocean"
    out.mkdir(parents=True)
    grid, lat, lon, wet = _grid(tmp_path)
    cop.write_geometry(out, grid)
    ny, nx = lat.shape
    for day, warm in ((0, 0.0), (1, 0.5)):
        theta = np.stack([28.0 - 0.3 * np.abs(lat) + warm, 4.0 + 0 * lat]).astype(np.float32)
        payload = dict(theta=theta, u=np.full((2, ny, nx), 0.3, np.float32), v=np.full((2, ny, nx), 0.4, np.float32),
                       eta=(0.01 * lat).astype(np.float32), hbl=np.full((ny, nx), 30.0, np.float32))
        if mevp:
            payload["ice_conc"] = np.where(lat > 70, 0.9, 0.0).astype(np.float32)
            payload["ice_thickness_m"] = np.where(lat > 70, 2.0, 0.0).astype(np.float32)
        valid = f"2026-12-0{1 + day}T00:00Z"
        np.savez(out / f"state-{valid.replace(':', '')}.npz", **payload,
                 meta_json=np.asarray(json.dumps({"valid_utc": valid, "time_s": 86400.0 * day})))
    return run


def test_coupled_run_lists_and_writes_ocean_products(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("woof.io.nc_writer_bridge")
    from woof.netcdf_bridge import open_dataset
    run = _run(tmp_path)
    record = cop.render(run, tmp_path / "case", draw=False, step_deg=2.0)
    assert record["products"] == sorted(["sst", "sst_change", "current_speed", "sea_level", "ice_concentration",
                                         "ice_thickness"])
    assert record["frames"] == 2
    last = record["maps"][-1]
    with open_dataset(last["cf"]) as ds:
        sst = np.asarray(ds.variables["sst"][:])[0]
        change = np.asarray(ds.variables["sst_change"][:])[0]
        speed = np.asarray(ds.variables["current_speed"][:])[0]
        ice = np.asarray(ds.variables["ice_concentration"][:])[0]
        lat = np.asarray(ds.variables["lat"][:])
        lon = np.asarray(ds.variables["lon"][:])
    j, i = int(np.argmin(abs(lat - 21))), int(np.argmin(abs(lon - 21)))
    assert np.isnan(sst[j, i]) and np.isnan(change[j, i])          # land masked
    j, i = int(np.argmin(abs(lat + 31))), int(np.argmin(abs(lon + 151)))
    assert abs(change[j, i] - 0.5) < 1e-5 and abs(speed[j, i] - 0.5) < 1e-5
    assert np.isnan(sst[int(np.argmin(abs(lat + 87)))]).all()      # no ocean south of 80 S on this grid
    assert np.nanmax(ice) == pytest.approx(90.0)
    assert np.isnan(ice[int(np.argmin(abs(lat - 1)))]).all()     # open water is empty on the ice map


def test_held_ice_run_draws_no_ice_maps(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("woof.io.nc_writer_bridge")
    record = cop.render(_run(tmp_path, mevp=False), tmp_path / "case", draw=False, step_deg=2.0)
    assert record["products"] == sorted(["sst", "sst_change", "current_speed", "sea_level"])


def test_uncoupled_run_folder_is_untouched(tmp_path):
    run = tmp_path / "run"
    (run / "waves").mkdir(parents=True)
    case = tmp_path / "case"
    assert cop.state_files(run) == []
    assert cop.render(run, case) is None
    assert not case.exists()


def test_regular_grid_geometry(tmp_path):
    path, lat, lon, wet = _grid(tmp_path, tripolar=False)
    geo = cop.geometry_from_grid_file(path)
    assert np.allclose(geo["lat"], lat) and np.allclose(geo["lon"], lon) and (geo["wet"] == wet).all()


def test_products_draw_with_the_package_renderer(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("woof.io.nc_writer_bridge")
    import subprocess
    from woof.rustwx import find_renderer
    renderer = find_renderer()
    if renderer is None:
        pytest.skip("no rw_wrfbatch in this environment")
    said = subprocess.run([str(renderer), "--cf", "unused", "--help"], capture_output=True, text=True)
    if "unknown option --cf" in said.stdout + said.stderr:
        pytest.skip(f"the rw_wrfbatch found here ({renderer}) has no CF mode")
    record = cop.render(_run(tmp_path), tmp_path / "case", step_deg=2.0, size=(600, 380))
    drawn = {m["product"] for m in record["maps"]}
    assert drawn == set(record["products"]) and len(record["maps"]) == 12
    for m in record["maps"]:
        for png in m["outputs"]:
            assert png.endswith(".png") and (tmp_path / "case").as_posix() in png
            with open(png, "rb") as stream:
                assert stream.read(8) == b"\x89PNG\r\n\x1a\n"


def test_gfs_sfcf_icec_takes_the_coupled_ice(tmp_path):
    t = g.load_table()
    rows = {r["name"]: r for r in t["rows"]}
    assert rows["icec"]["sources"][0] == "coupled_sea_ice_fraction"
    assert rows["icetk"]["sources"] == ["coupled_sea_ice_thickness"]
    stream = g.GfsHistory(np, n_cells=3, table=t)
    static, coupled, thick = (np.array(v, np.float32) for v in ([0.0, 0.8, 0.0], [0.0, 0.3, 0.6], [0.0, 1.2, 0.4]))
    fields = {"xice": static, "coupled_sea_ice_fraction": coupled, "coupled_sea_ice_thickness": thick,
              "xland": np.array([2.0, 2.0, 2.0], np.float32)}
    stream.seed(fields, t_seconds=0.0)
    stream.update(fields, t_seconds=600.0, dt_seconds=600.0)
    rows_out, _ = stream.take(600.0)
    assert np.array_equal(rows_out["icec"], coupled) and np.array_equal(rows_out["icetk"], thick)
    assert rows_out["land"].tolist() == [0.0, 2.0, 2.0]
    pytest.importorskip("netCDF4")
    import netCDF4
    path = tmp_path / "gfs-sfcf.x.nc"
    g.write_frame(path, step_rows=rows_out, arrays={"xice": static}, zgrid=None, lat=np.zeros(3), lon=np.zeros(3),
                  ter=np.zeros(3), xtime="2026-12-01_01:00:00", lead_hours=1.0, table=t, found=dict(stream.found),
                  settings=t["settings"])
    with netCDF4.Dataset(path) as ds:
        assert np.array_equal(np.asarray(ds["icec"][:]).ravel(), coupled)
        assert np.array_equal(np.asarray(ds["icetk"][:]).ravel(), thick)


def test_gfs_sfcf_icec_of_an_uncoupled_run_is_the_frame_ice(tmp_path):
    t = g.load_table()
    stream = g.GfsHistory(np, n_cells=2, table=t)
    xice = np.array([0.0, 0.7], np.float32)
    fields = {"xice": xice, "xland": np.array([2.0, 2.0], np.float32)}
    stream.seed(fields, t_seconds=0.0)
    rows_out, _ = stream.take(0.0)
    assert stream.found["icec"] == "xice" and np.array_equal(rows_out["icec"], xice)
    assert "icetk" not in rows_out
    assert rows_out["land"].tolist() == [0.0, 2.0]
