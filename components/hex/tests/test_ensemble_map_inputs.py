"""What the ensemble maps are made from: the member rows, the converter's field set, the circle of the "within 40 km"
maps, a roster's clock, and a member whose own maps failed. No card and no engine program is used."""

from __future__ import annotations

import gc
import json
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_ensemble_frames_export as fx
from test_ensemble_frames_export import stage  # noqa: F401 - the stage with its programs stood in for
from woof.hex import ensemble_products as ep
from woof.hex import render_door

np = pytest.importorskip("numpy")


def _frame(path, rows):
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as nc:
        nc.createDimension("Time", 1)
        for name, size in (("bottom_top", 3), ("south_north", 4), ("west_east", 5)):
            nc.createDimension(name, size)
        for name, values in rows.items():
            dims = ("Time",) + (("bottom_top",) if np.ndim(values) == 3 else ()) + ("south_north", "west_east")
            nc.createVariable(name, "f4", dims)[0] = values
    return path


def _reader():
    from woof import netcdf_bridge

    try:
        netcdf_bridge.resolve_netcdf_bin()
    except netcdf_bridge.NetcdfBridgeMissing:
        pytest.skip("no rw_netcdf here")


class TestMemberRows:
    def test_the_echo_is_the_models_column_maximum(self, tmp_path):
        """The engine takes a volume first; its levels, each blended between cells, lost 25 % of the 50 dBZ area."""
        _reader()
        flat = np.zeros((4, 5), np.float32)
        path = _frame(tmp_path / "wrfout_d01_2026-11-18_07_00_00", {
            "XLAT": flat, "XLONG": flat, "REFC": flat + 55, "REFD_MAX": flat + 50,
            "REFL_10CM": np.zeros((3, 4, 5), np.float32) + 41})
        fields, _, _ = ep.read_frame(path)
        assert "REFL_10CM" not in fields and (fields["REFD_MAX"] == 55).all()

    def test_a_frame_with_the_volume_alone_keeps_it(self, tmp_path):
        _reader()
        flat = np.zeros((4, 5), np.float32)
        path = _frame(tmp_path / "wrfout_d01_2026-11-18_07_00_00", {
            "XLAT": flat, "XLONG": flat, "REFL_10CM": np.zeros((3, 4, 5), np.float32) + 41})
        assert "REFL_10CM" in ep.read_frame(path)[0]

    def test_every_row_the_engine_makes_its_severe_gust_and_hail_maps_from_is_read(self):
        """Without them gust, CAPE, helicity, shear, the tornado parameter, sea-level pressure, 500 hPa height and hail
        were each listed unavailable, with the rows in every frame."""
        severe = pytest.importorskip("woof.ensemble.severe")
        assert set(severe.VOLUMES + severe.SURFACE) | {"PB", "HAILCAST_DIAM_MAX", "UST", "HFX", "QFX", "LH"} <= set(
            ep.FRAME_FIELDS)
        assert {"U", "V", "HAILCAST_DIAM_MAX"} <= set(ep.PERCENTILE_UNUSED_FIELDS)


class TestTheCircle:
    """The "within 40 km" chances count grid cells, so their grid needs one spacing."""

    @staticmethod
    def _grid(dlat, dlon, at=36.0, n=21):
        rows = np.arange(n) - n // 2
        return tuple(np.float32(a) for a in np.meshgrid(at + rows * dlat, -98.0 + rows * dlon, indexing="ij"))

    def test_a_latitude_longitude_window_has_none(self):
        """At 36 N the circle of a 0.2 degree view was 18 km east-west by 22 km north-south, titled "within 40 km"."""
        spacing, why = ep.neighbourhood_spacing(*self._grid(0.2, 0.2), 22239.0)
        assert spacing == 22239.0 and why

    def test_a_coarse_globe_has_none_and_a_storm_scale_grid_keeps_it(self):
        km = 1.0 / 111.195
        square = lambda dx: self._grid(dx * km, dx * km / np.cos(np.radians(36.0)), n=5)  # noqa: E731
        assert "fewer than two cells" in ep.neighbourhood_spacing(*square(60.0), 60000.0)[1]
        spacing, why = ep.neighbourhood_spacing(*square(3.0), 3000.0)
        assert why is None and spacing == pytest.approx(3000.0, rel=0.01)

    def test_the_long_rain_windows_have_their_chance_within_40_km(self):
        from woof.ensemble import batch_products

        rows = {r.field: r for r in ep.neighbourhood_requests(("nmep", "lpmm"), 3000.0)}
        for name in batch_products.LONG_RAIN_WINDOWS:
            assert rows[name].nmep_km == (40.0,), name
        assert rows["refl"].lpmm_km == 60.0


class TestTheStage:
    @pytest.fixture
    def asked(self, stage, monkeypatch):  # noqa: F811
        """What the stage asks the converter and the collector for."""
        from woof.ensemble import batch_product_output

        seen = SimpleNamespace(sets=[], fields=[], products=())

        class Collector(fx._Collector):
            def __init__(self, root, *, requests=None, render_products=(), **kwargs):
                seen.fields, seen.products = [r.field for r in requests or ()], render_products
                super().__init__(root, **kwargs)

        convert = render_door.convert_frames
        monkeypatch.setattr(render_door, "convert_frames",
                            lambda *a, field_set, **k: (seen.sets.append(field_set), convert(*a, **k))[1])
        monkeypatch.setattr(batch_product_output, "HeadlineDiagnosticCollector", Collector)
        return seen

    def _draw(self, stage, **kwargs):  # noqa: F811
        return ep.run_ensemble_products(stage.root, out=stage.root / "maps", keep_member_frames=False, soundings=False,
                                        **kwargs)

    def test_a_rosters_cycle_is_not_the_map_window(self, stage, asked):  # noqa: F811
        """The cycle went to the converter as the window: a zoom roster given its area by --ensemble-window stopped."""
        record = json.loads((stage.root / "ensemble.json").read_text())
        record.update(schema=ep.ZOOM_SCHEMA, roster={"name": "check", "cycle": "2026-11-18T06"})
        (stage.root / "ensemble.json").write_text(json.dumps(record))
        self._draw(stage, window="region:33.0,-90.0,900,900")
        assert {c["window"] for c in stage.conversions} == {"region:33.0,-90.0,900,900"}

    @pytest.mark.parametrize("newer", [True, False])
    def test_converted_frames_hold_the_rain_and_snow_the_visibility_reads(self, stage, asked, monkeypatch, newer):  # noqa: F811
        """The surface set of a converter up to 0.7.15 leaves them out: a snowstorm's visibility maps showed clear air."""
        monkeypatch.setattr(render_door, "engine_accepts", lambda exe, flag: newer and flag == "QRAIN QSNOW QGRAUP")
        shutil.rmtree(stage.export)
        self._draw(stage)
        assert set(asked.sets) == {"surface" if newer else "full"}

    @pytest.mark.parametrize("held", [True, False])
    def test_an_older_doors_exported_frames_are_converted_again(self, stage, asked, monkeypatch, held):  # noqa: F811
        """The door's own exports are taken when they hold rain and snow; without them a snowstorm's visibility maps
        showed clear air. Every set asks for woof's whole table, and woof leaves the snow maps out of a warm hour."""
        monkeypatch.setattr(ep, "frames_hold_condensate", lambda exported: held)
        receipt = self._draw(stage)
        assert {"snow_10to1_total", "ptype_snow", "visibility"} <= set(asked.fields)
        assert bool(stage.conversions) is not held and "visibility_not_drawn" not in receipt

    def test_a_pass_that_converts_nothing_draws_no_visibility_from_them(self, stage, asked, monkeypatch):  # noqa: F811
        monkeypatch.setattr(ep, "frames_hold_condensate", lambda exported: False)
        read, skipped = ep.read_frame, []
        monkeypatch.setattr(ep, "read_frame", lambda path, extra=(), skip=(): (skipped.append(skip), read(path, extra, skip))[1])
        receipt = self._draw(stage, frames="export-only")
        assert skipped and set(skipped) == {("QCLOUD",)} and "visibility_not_drawn" in receipt
        assert not stage.conversions

    def test_a_computer_with_little_free_memory_reads_one_frame_at_a_time(self, stage, monkeypatch):  # noqa: F811
        """The whole-globe view of three members read its six frames at once, 37 GB on a computer of 31 GB."""
        from woof.hex import first_look

        reads = {}
        for free in (0, 2 ** 40):
            monkeypatch.setattr(first_look, "available_memory_bytes", lambda free=free: free)
            shutil.rmtree(stage.root / "maps", ignore_errors=True)
            stage.reads.clear()
            receipt = self._draw(stage, frames="convert")
            reads[free] = list(stage.reads)
            if not free:
                assert receipt["parallelism"]["frames_read_at_once"] == 1
        assert len(reads[0]) == 3 and sorted(map(str, reads[0])) == sorted(map(str, reads[2 ** 40]))

    def test_no_field_is_asked_for_twice(self, stage, asked, monkeypatch):  # noqa: F811
        """The engine's own table has the winter rows since gpuwm 3.0.20, and refuses a list that names one twice."""
        self._draw(stage, frames="convert")
        assert asked.fields and len(asked.fields) == len(set(asked.fields))


@pytest.mark.parametrize("rows, free, ahead", [
    (2.86, 18, 1),      # a 0.25 degree globe of 55 levels on a computer of 32 GB
    (2.86, 110, 6),     # the same with 128 GB
    (0.1, 18, 16),      # a 3 km region: as before
    (0.1, 0, 1)])
def test_free_memory_sets_how_many_frames_are_read_ahead(rows, free, ahead):
    assert ep.frames_ahead(int(rows * 2 ** 30), 8, free * 2 ** 30) == ahead


def test_an_exported_frame_is_asked_what_it_holds(tmp_path):
    _reader()
    flat = np.zeros((4, 5), np.float32)
    volume = np.zeros((3, 4, 5), np.float32)
    held = _frame(tmp_path / "a", {"XLAT": flat, "QRAIN": volume, "QSNOW": volume, "QGRAUP": volume})
    bare = _frame(tmp_path / "b", {"XLAT": flat, "QCLOUD": volume})
    assert ep.frames_hold_condensate({"m1": {"t": held}, "m2": {}})
    assert not ep.frames_hold_condensate({"m1": {"t": held}, "m2": {"t": bare}})
    assert not ep.frames_hold_condensate({"m1": {}})


def test_a_member_whose_own_maps_failed_stays_in_the_ensemble(tmp_path):
    """A regional member counted as missing as soon as its own maps failed, and left the ensemble's maps with it."""
    from woof.hex.regional_ensemble import Record

    record = Record.__new__(Record)
    record.data = {"members": [{"key": "m001", "outcome": "ran", "forecast": "/f/m001"},
                               {"key": "m002", "outcome": "ran", "forecast": "/f/m002"}], "missing": []}
    record.lose("m001", "products", "the map program stopped")
    record.lose("m002", "forecast", "stopped")
    (tmp_path / "ensemble.json").write_text(json.dumps({"schema": ep.REGIONAL_SCHEMA, "source": "gefs", **record.data}))
    _, ran, missing = ep.read_ensemble(tmp_path)
    assert [ep.member_key(r) for r in ran] == ["m001"] and [ep.member_key(r) for r in missing] == ["m002"]


def test_a_read_hour_gives_its_decoded_values_back(tmp_path, monkeypatch):
    """The reader's 64-bit values go when the 32-bit rows are made, not when Python's cycle collector happens to run.

    THE BREAKAGE THIS PREVENTS (24 Dec 2026): six member hours of a whole globe took 30 GB, read one at a time."""

    from woof import netcdf_bridge

    decoded = []

    class Variable:
        """As woof's: it knows its dataset, and keeps what it decoded."""

        def __init__(self, dataset, shape):
            self.dataset, self.shape, self.values = dataset, shape, None

        def __getitem__(self, key):
            return self.values[key]

    class Dataset:
        def __init__(self, path):
            self.variables = {"XLAT": Variable(self, (1, 4, 5)), "XLONG": Variable(self, (1, 4, 5)),
                              "T2": Variable(self, (1, 4, 5)), "T": Variable(self, (1, 3, 4, 5))}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def prefetch(self, names):
            for name in names:
                values = self.variables[name].values = np.full(self.variables[name].shape, 7.0)
                decoded.append(weakref.ref(values))

    monkeypatch.setattr(netcdf_bridge, "open_dataset", Dataset)
    collecting = gc.isenabled()
    gc.disable()
    try:
        fields, latitude, longitude = ep.read_frame(tmp_path / "wrfout_d01_2026-11-18_07_00_00")
        assert len(decoded) == 4 and sum(one() is not None for one in decoded) == 0
    finally:
        if collecting:
            gc.enable()
    assert fields["T"].shape == (3, 4, 5) and fields["T"].dtype == np.float32 and (fields["T2"] == 7).all()
    assert latitude.shape == longitude.shape == (4, 5)
