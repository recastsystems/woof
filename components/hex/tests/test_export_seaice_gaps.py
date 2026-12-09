"""The WRF-format export's SEAICE holds no NaN: a cell the converter's sea-ice remap had no donor for is 0, as WRF
writes land and open water.

THE BREAKAGE THIS PREVENTS (a fresh install of 0.7.5, cfs 2018-01-15 at 120 km): SEAICE was NaN at 18,475 of 56,112
cells of every frame (nearly all land, and 142 water cells) while the native history's xice held no non-finite value.
CPU.
"""
from __future__ import annotations

import numpy as np

from woof.hex import export_door


def _frame(path, values):
    import netCDF4
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("south_north", values.shape[0])
        ds.createDimension("west_east", values.shape[1])
        v = ds.createVariable("SEAICE", "f4", ("Time", "south_north", "west_east"))
        v[0] = values
        w = ds.createVariable("T2", "f4", ("Time", "south_north", "west_east"))
        w[0] = np.full(values.shape, 280.0, np.float32)


def test_gaps_are_zero_and_every_value_is_kept(tmp_path):
    import netCDF4
    rng = np.random.default_rng(5)
    values = rng.uniform(0.0, 1.0, (90, 180)).astype(np.float32)
    values[:, :60] = np.nan          # the converter's land
    values[5, 100] = np.nan          # a water cell with no donor
    path = tmp_path / "wrfout_d01_2018-01-15_03_00_00"
    _frame(path, values)
    assert export_door.seaice_without_gaps(path) == 90 * 60 + 1
    with netCDF4.Dataset(path) as ds:
        got = np.asarray(ds["SEAICE"][0])
        t2 = np.asarray(ds["T2"][0])
    assert np.isfinite(got).all()
    keep = np.isfinite(values)
    assert np.array_equal(got[keep], values[keep]) and (got[~keep] == 0).all()
    assert (t2 == 280.0).all()
    assert export_door.seaice_without_gaps(path) == 0


def test_a_frame_without_seaice_is_left_alone(tmp_path):
    import netCDF4
    path = tmp_path / "wrfout_d01_2018-01-15_00_00_00"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("x", 3)
        ds.createVariable("T2", "f4", ("x",))[:] = [1, 2, 3]
    before = path.read_bytes()
    assert export_door.seaice_without_gaps(path) == 0
    assert path.read_bytes() == before


def test_a_file_this_reader_cannot_open_is_filed_as_written(tmp_path):
    path = tmp_path / "wrfout_d01_2018-01-15_06_00_00"
    path.write_bytes(b"stand-in frame")
    assert export_door.seaice_without_gaps(path) == 0
    assert path.read_bytes() == b"stand-in frame"


def test_land_gaps_become_zero_while_water_gaps_fill_from_nearest_seaice(tmp_path):
    """REVIEW 2: with LANDMASK present, land NaNs become 0 while water NaNs beside sea ice take nearest valid water SEAICE."""
    import netCDF4

    seaice = np.full((12, 16), 0.0, np.float32)
    landmask = np.zeros((12, 16), np.float32)
    landmask[:, :5] = 1.0
    seaice[:, :5] = np.nan            # land NaNs -> must become 0.0
    # Coastal Antarctic sea-ice strip on water columns 5..8
    seaice[:, 5:9] = 0.89
    seaice[6, 5] = np.nan             # coastal water NaN right next to 0.89 sea ice -> must become 0.89, NOT 0.0
    seaice[2, 14] = np.nan            # open-ocean water NaN surrounded by 0.0 -> must become 0.0

    path = tmp_path / "wrfout_d01_2026-12-04_06_00_00"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("south_north", 12)
        ds.createDimension("west_east", 16)
        ds.createVariable("SEAICE", "f4", ("Time", "south_north", "west_east"))[0] = seaice
        ds.createVariable("LANDMASK", "f4", ("Time", "south_north", "west_east"))[0] = landmask

    filled = export_door.seaice_without_gaps(path)
    assert filled == 12 * 5 + 2
    with netCDF4.Dataset(path) as ds:
        got = np.asarray(ds["SEAICE"][0])
    assert np.isfinite(got).all()
    assert (got[:, :5] == 0.0).all()
    assert got[6, 5] == np.float32(0.89)
    assert got[2, 14] == np.float32(0.0)


def test_convert_and_file_invokes_seaice_without_gaps(tmp_path, monkeypatch):
    """REVIEW 6 call-site test: _convert_and_file must run seaice_without_gaps on converted frames."""
    from types import SimpleNamespace
    import netCDF4
    from woof.hex import render_door

    scratch = tmp_path / "scratch"
    out = tmp_path / "out"
    hist = tmp_path / "history.2026-12-04_06.00.00.nc"
    hist.write_bytes(b"")

    def fake_convert(exe, *, histories, mesh, scratch, **kw):
        frames = scratch / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        frame = frames / "wrfout_d01_2026-12-04_06_00_00"
        with netCDF4.Dataset(frame, "w", format="NETCDF4") as ds:
            ds.createDimension("Time", None)
            ds.createDimension("south_north", 4)
            ds.createDimension("west_east", 4)
            si = np.full((4, 4), 0.75, np.float32)
            si[1, 1] = np.nan
            lm = np.zeros((4, 4), np.float32)
            ds.createVariable("SEAICE", "f4", ("Time", "south_north", "west_east"))[0] = si
            ds.createVariable("LANDMASK", "f4", ("Time", "south_north", "west_east"))[0] = lm
        return {"frames": [{"output": str(frame), "valid_time": "2026-12-04T06:00:00", "output_sha256": "raw"}]}, ["fake"]

    monkeypatch.setattr(render_door, "convert_frames", fake_convert)
    monkeypatch.setattr(export_door, "history_valid_time", lambda p: None)
    monkeypatch.setattr(export_door, "_history_identity", lambda p: None)
    args = SimpleNamespace(field_set="full", nc_format="netcdf4", model_label="hex", overwrite=True, keep_scratch=False)
    entry = {"domain": 1, "view": "global", "window": "global"}
    rows, _, _ = export_door._convert_and_file(
        entry, [hist], args=args, mesh=tmp_path / "m.nc", init=None, start="2026-12-04_00:00:00",
        scratch=scratch, out=out, remap="product", convert_exe=tmp_path / "conv", jobs=1,
    )
    assert len(rows) == 1
    assert rows[0]["seaice_gaps_set_to_0"] == 1
    with netCDF4.Dataset(rows[0]["frame"]) as ds:
        got = np.asarray(ds["SEAICE"][0])
    assert np.isfinite(got).all() and got[1, 1] == np.float32(0.75)
