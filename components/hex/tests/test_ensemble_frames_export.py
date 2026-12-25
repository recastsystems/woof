"""products --ensemble --ensemble-frames export: the members' frames from the global door's own export.

The site's hex globe percentile pass reads each member frame the door's export step already converted
(``members/<run_id>/export``) instead of converting the member's history again, and reads each frame in one run of the
engine's reader, several frames at once. These tests hold the parts that make it the same pass: the one-run read gives
the row-by-row read's values bit for bit, an export is taken only when it is the frame this stage would convert, and the
stage converts only what no export holds, onto the export's lattice, hands the collector the frames in the same order,
and never removes the door's export. The card path is proven on the real case (the site's shape), not here."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import ensemble_products as ep

START = "2026-11-18_06:00:00"
STAMPS = ("2026-11-18_06:00:00", "2026-11-18_07:00:00", "2026-11-18_08:00:00")


def _write_frame(path: Path, *, ny=3, nx=4, nz=5, odd=True, record=False):
    """A converted-frame shape: XLAT/XLONG/U10/T2 (Time, y, x), U (Time, z, y, x+1); ``record`` writes Time as the
    record dimension, else as a fixed axis of one (both CDF-5, as the converter writes)."""
    np = pytest.importorskip("numpy")
    netCDF4 = pytest.importorskip("netCDF4")
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    lat = np.linspace(-80, 80, ny * nx, dtype=np.float32).reshape(ny, nx)
    lon = np.linspace(-170, 170, ny * nx, dtype=np.float32).reshape(ny, nx)
    u10 = rng.normal(size=(ny, nx)).astype(np.float32)
    if odd:
        # the values the engine reader changes: netCDF's default float fill, NaN payloads and signs; and -0
        u10.flat[0] = np.float32(9.969209968386869e36)
        u10.flat[1] = np.array([0x7FA00001], np.uint32).view(np.float32)[0]
        u10.flat[2] = np.array([0xFFC00002], np.uint32).view(np.float32)[0]
        u10.flat[3] = np.float32(-0.0)
    u = rng.normal(size=(1, nz, ny, nx + 1)).astype(np.float32)
    u[0, 2, 1, 1] = np.float32(9.969209968386869e36)
    t2 = rng.normal(280, 5, size=(ny, nx)).astype(np.float32)
    t2.flat[5] = np.float32(7.0)
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as w:
        w.set_fill_off()
        w.createDimension("Time", None if record else 1)
        w.createDimension("bottom_top", nz)
        w.createDimension("south_north", ny)
        w.createDimension("west_east", nx)
        w.createDimension("west_east_stag", nx + 1)
        w.createVariable("XLAT", "float32", ("Time", "south_north", "west_east"))[:] = lat[None]
        w.createVariable("XLONG", "float32", ("Time", "south_north", "west_east"))[:] = lon[None]
        w.createVariable("U10", "float32", ("Time", "south_north", "west_east"))[:] = u10[None]
        w.createVariable("U", "float32", ("Time", "bottom_top", "south_north", "west_east_stag"))[:] = u
        # an attribute the reader acts on: this variable is read through the engine reader
        variable = w.createVariable("T2", "float32", ("Time", "south_north", "west_east"), fill_value=np.float32(7.0))
        variable.set_auto_mask(False)
        variable[:] = t2[None]
    return path


def _bits(values):
    import numpy as np

    return np.ascontiguousarray(np.asarray(values, np.float32)).view(np.uint32)


class TestOneRunReader:
    @pytest.mark.parametrize("record", [False, True])
    def test_read_frames_values_bit_for_bit(self, tmp_path, record):
        np = pytest.importorskip("numpy")
        from woof import netcdf_bridge

        try:
            netcdf_bridge.resolve_netcdf_bin()
        except netcdf_bridge.NetcdfBridgeMissing:
            pytest.skip("no rw_netcdf here")
        path = _write_frame(tmp_path / "wrfout_d01_2026-11-18_07_00_00", record=record)
        runs = []
        real = netcdf_bridge.Dataset._decode

        def counted(self, name, **kwargs):
            runs.append(name)
            return real(self, name, **kwargs)

        # one run of the reader per row, as every frame was read until 0.7.15
        with netcdf_bridge.open_dataset(path) as dataset:
            rows = {name: np.asarray(dataset.variables[name][:], np.float32) for name in
                    ("XLAT", "XLONG", *(n for n in ep.FRAME_FIELDS + ("U",) if n in dataset.variables))}
        rows = {k: v[0] if v.ndim >= 3 and v.shape[0] == 1 else v for k, v in rows.items()}
        old_lat, old_lon = rows.pop("XLAT"), rows.pop("XLONG")
        old = rows
        netcdf_bridge.Dataset._decode = counted
        try:
            new, new_lat, new_lon = ep.read_frame(path, ("U",))
        finally:
            netcdf_bridge.Dataset._decode = real
        assert len(runs) == 1 and sorted(runs[0]) == ["T2", "U", "U10", "XLAT", "XLONG"]
        assert sorted(old) == sorted(new) == ["T2", "U", "U10"]
        assert (_bits(old_lat) == _bits(new_lat)).all() and (_bits(old_lon) == _bits(new_lon)).all()
        for name in old:
            assert new[name].shape == old[name].shape and new[name].dtype == np.float32, name
            assert (_bits(new[name]) == _bits(old[name])).all(), name

    def test_the_rows_a_percentile_pass_never_reads_are_left_out(self, tmp_path):
        from woof import netcdf_bridge

        try:
            netcdf_bridge.resolve_netcdf_bin()
        except netcdf_bridge.NetcdfBridgeMissing:
            pytest.skip("no rw_netcdf here")
        path = _write_frame(tmp_path / "wrfout_d01_2026-11-18_07_00_00")
        fields, _, _ = ep.read_frame(path, ("U",), skip=("U", "T2"))
        assert sorted(fields) == ["U10"]
        assert not set(ep.PERCENTILE_UNUSED_FIELDS) & {"U10", "V10", "RAINNC", "RAINC", "RAINSH", "T2"}


def _export_run(tmp_path, *, field_set="surface", stack=1, forecast=None, remap="product", start_file=None):
    """A global door's run with one member (mem000): three history frames and its export of all three."""
    root = tmp_path / "run"
    member_forecast = root / "members" / "mem000" / "forecast"
    member_forecast.mkdir(parents=True)
    mesh, init = root / "x1.163842.grid.nc", root / "init.nc"
    mesh.write_bytes(b"mesh")
    init.write_bytes(b"init")
    histories = {}
    for stamp in STAMPS:
        h = member_forecast / f"history.{stamp.replace(':', '.')}.nc"
        h.write_bytes(b"h" * 10)
        histories[stamp] = h
    export = root / "members" / "mem000" / "export"
    ready, frames = [], []
    for stamp, h in histories.items():
        frame = export / "global" / stamp[:10] / f"wrfout_d01_{stamp.replace(':', '_')}"
        frame.parent.mkdir(parents=True, exist_ok=True)
        frame.write_bytes(b"frame-" + stamp.encode())
        st = h.stat()
        row = {"frame": str(frame), "bytes": frame.stat().st_size, "domain": 1, "view": "global",
               "window": "global-mesh", "history": str(h), "history_identity": [st.st_size, st.st_mtime_ns],
               "field_set": field_set, "remap": remap, "nc_format": "cdf5"}
        ready.append(json.dumps(row))
        frames.append({k: row[k] for k in ("frame", "bytes", "domain", "view")} | {"valid_time": stamp})
    (export / "export-ready.jsonl").write_text("\n".join(ready) + "\n")
    (export / "export-receipt.json").write_text(json.dumps({
        "forecast": str(forecast or member_forecast), "mesh": str(mesh),
        "init": str(start_file(member_forecast) if start_file else init),
        "simulation_start": START, "window": "global-mesh", "view": "global",
        "stack": [{"domain": d + 1, "window": "global-mesh"} for d in range(stack)], "field_set": field_set,
        "remap": remap, "nc_format": "cdf5", "frames": frames}))
    item = {"key": "mem000", "forecast": member_forecast, "mesh": mesh, "init": init, "start": START,
            "frames": histories}
    return root, item, export


class TestExportFrames:
    def test_the_members_export_is_taken_frame_by_frame(self, tmp_path):
        root, item, export = _export_run(tmp_path)
        frames, call = ep.member_export_frames(item, root, START)
        assert sorted(frames) == list(STAMPS)
        assert all(p.is_file() and ep.frame_time(p) == s for s, p in frames.items())
        assert call == {"window": "global-mesh", "remap": "product", "nc_format": "netcdf4"}

    def test_a_history_written_again_after_its_export_is_converted(self, tmp_path):
        root, item, _ = _export_run(tmp_path)
        changed = item["frames"][STAMPS[1]]
        st = changed.stat()
        os.utime(changed, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        frames, call = ep.member_export_frames(item, root, START)
        assert sorted(frames) == [STAMPS[0], STAMPS[2]] and call is not None

    def test_a_frame_cut_short_is_converted(self, tmp_path):
        root, item, export = _export_run(tmp_path)
        frame = next((export / "global").rglob("wrfout_d01_2026-11-18_08_00_00"))
        frame.write_bytes(b"x")
        assert sorted(ep.member_export_frames(item, root, START)[0]) == list(STAMPS[:2])

    @pytest.mark.parametrize("change", ["field_set", "stack", "forecast", "remap", "start", "no_receipt"])
    def test_an_export_that_is_not_this_stages_frame_is_not_taken(self, tmp_path, change):
        kwargs = {"field_set": {"field_set": "full"}, "stack": {"stack": 2}, "remap": {"remap": "nearest"},
                  "forecast": {"forecast": tmp_path / "elsewhere"}}.get(change, {})
        root, item, export = _export_run(tmp_path, **kwargs)
        if change == "no_receipt":
            (export / "export-receipt.json").unlink()
        start = "2026-11-18_00:00:00" if change == "start" else START
        assert ep.member_export_frames(item, root, start) == ({}, None)


    def test_an_export_converted_against_the_forecasts_own_physics_start_is_taken(self, tmp_path):
        # A gfs_v17 member's forecast writes <forecast>.physics-init.nc from the member's start and its receipt names
        # that file, so the door's export (which takes its init from the forecast's receipt) names it too.
        def physics_start(forecast):
            path = forecast.with_name(forecast.name + ".physics-init.nc")
            path.write_bytes(b"physics init")
            return path
        root, item, _ = _export_run(tmp_path, start_file=physics_start)
        frames, call = ep.member_export_frames(item, root, START)
        assert sorted(frames) == list(STAMPS) and call is not None

    def test_an_export_converted_against_another_forecasts_start_is_not_taken(self, tmp_path):
        def other_start(forecast):
            path = forecast.parent / "elsewhere.physics-init.nc"
            path.write_bytes(b"another start")
            return path
        root, item, _ = _export_run(tmp_path, start_file=other_start)
        assert ep.member_export_frames(item, root, START) == ({}, None)


class _Collector:
    """The engine collector's surface the stage drives: it records each member frame it is given and, at the end,
    writes the manifest the spool writes."""

    seen: list = []

    def __init__(self, root, **kwargs):
        self.root = Path(root)

    def submit(self, *, streamed, valid_time, member_id, **kwargs):
        _Collector.seen.append((member_id, valid_time.strftime(ep.TIME_FORMAT), Path(str(streamed.history_fields()["path"]))))

    def finish_run(self):
        stamps = sorted({s for _, s, _ in _Collector.seen})
        manifest = self.root / "d01" / "ensemble-manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"frames": [{"valid_time": s, "status": "complete", "maps": ["m.png"]}
                                                   for s in stamps]}))
        return {}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """run_ensemble_products with the converter, the card, the renderer and the collector stood in for."""
    pytest.importorskip("woof.ensemble.batch_product_output")
    from woof import rustwx
    from woof.ensemble import batch_product_output
    from woof.hex import render_door

    root, item, export = _export_run(tmp_path)
    (root / "ensemble.json").write_text(json.dumps({"schema": ep.GLOBAL_SCHEMA, "source": "gefs", "members": [
        {"run_id": "mem000", "forecast": str(item["forecast"])}]}))
    monkeypatch.setattr(ep, "member_inputs", lambda row: dict(item))
    conversions = []

    def convert(exe, *, histories, scratch, window, remap, nc_format, **kwargs):
        conversions.append({"histories": list(histories), "window": window, "remap": remap, "nc_format": nc_format})
        (Path(scratch) / "frames").mkdir(parents=True, exist_ok=True)
        for h in histories:
            stamp = next(s for s, p in item["frames"].items() if p == h)
            (Path(scratch) / "frames" / f"wrfout_d01_{stamp.replace(':', '_')}").write_bytes(b"converted")
        return {}, []

    monkeypatch.setattr(render_door, "convert_frames", convert)
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda exe=None: Path("rw_mpas_convert"))
    monkeypatch.setattr(render_door, "resolve_renderer_exe", lambda exe=None: Path("rw_wrfbatch"))
    monkeypatch.setattr(rustwx, "find_ensemble_product_renderer", lambda renderer: Path("rw_ensbatch"))
    monkeypatch.setattr(rustwx, "require_ensemble_diagnostic_reducer", lambda path: path)
    monkeypatch.setattr(ep, "require_one_renderer_build", lambda path: None)
    monkeypatch.setattr(ep, "renderer_record", lambda path: {})
    monkeypatch.setattr(ep, "_require_netcdf_reader", lambda: None)
    monkeypatch.setattr(ep, "_optional_render_products", lambda renderer, asked=(): ())
    monkeypatch.setattr(ep, "frame_spacing", lambda path: 60000.0)
    monkeypatch.setattr(ep, "_cuda", lambda: SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))))
    np = pytest.importorskip("numpy")
    lattice = (np.zeros((2, 2), np.float32), np.ones((2, 2), np.float32))
    reads = []
    monkeypatch.setattr(ep, "frames_hold_condensate", lambda exported: True)
    monkeypatch.setattr(ep, "read_frame", lambda path, extra=(), skip=(): reads.append((path, skip))
                        or ({"path": np.array(str(path))}, *lattice))
    monkeypatch.setattr(batch_product_output, "HeadlineDiagnosticCollector", _Collector)
    _Collector.seen = []
    return SimpleNamespace(root=root, item=item, export=export, conversions=conversions, reads=reads)


class TestExportRoute:
    def test_every_frame_from_the_export_and_none_removed(self, stage):
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False,
                                           frames="export")
        assert stage.conversions == []
        exported = sorted(str(p) for p in (stage.export / "global").rglob("wrfout_d01_*"))
        assert sorted(str(p) for _, _, p in _Collector.seen) == exported and len(exported) == 3
        assert all(Path(p).is_file() for p in exported)          # the door's export is read, never removed
        assert len(stage.reads) == 3
        assert all(skip == () for _, skip in stage.reads)        # every row unless percentiles only
        assert receipt["member_frames_source"] == {"source": "export", "taken_from_export": 3, "converted": 0,
                                                   "members_without_export": []}
        assert receipt["window"] == "global-mesh"

    def test_a_frame_no_export_holds_is_converted_with_the_exports_call(self, stage):
        frame = next((stage.export / "global").rglob("wrfout_d01_2026-11-18_07_00_00"))
        frame.unlink()
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False,
                                           frames="export")
        assert stage.conversions == [{"histories": [stage.item["frames"][STAMPS[1]]], "window": "global-mesh",
                                      "remap": "product", "nc_format": "netcdf4"}]
        assert receipt["member_frames_source"]["taken_from_export"] == 2
        assert receipt["member_frames_source"]["converted"] == 1
        assert [s for _, s, _ in _Collector.seen] == list(STAMPS)

    def test_export_only_refuses_a_frame_no_export_holds_and_converts_none(self, stage):
        frame = next((stage.export / "global").rglob("wrfout_d01_2026-11-18_07_00_00"))
        frame.unlink()
        with pytest.raises(ep.EnsembleProductsError, match="export-only converts none"):
            ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False,
                                     frames="export-only")
        assert stage.conversions == []

    def test_export_only_with_every_frame_exported_is_the_export_route(self, stage):
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False,
                                           frames="export-only")
        assert stage.conversions == []
        assert receipt["member_frames_source"] == {"source": "export-only", "taken_from_export": 3, "converted": 0,
                                                   "members_without_export": []}

    def test_the_export_is_the_default(self, stage):
        """Fails on 0.7.15's tip, which converted every member's history again unless told not to."""
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False)
        assert stage.conversions == [] and receipt["member_frames_source"]["taken_from_export"] == 3

    def test_an_export_of_another_window_is_not_taken(self, stage):
        ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False, window="refined-core")
        assert [c["window"] for c in stage.conversions] == ["refined-core"]
        assert ep.same_lattice("mesh", "global-mesh", ep.GLOBAL_SCHEMA)
        assert not ep.same_lattice("mesh", "global-mesh", ep.ZOOM_SCHEMA)

    def test_convert_converts_every_frame_again(self, stage):
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False,
                                           frames="convert")
        assert [c["window"] for c in stage.conversions] == ["mesh"]
        assert stage.conversions[0]["histories"] == [stage.item["frames"][s] for s in STAMPS]
        assert len(stage.reads) == 3 and receipt["parallelism"]["frames_read_at_once"] >= 1
        assert "member_frames_source" not in receipt and receipt["window"] == "mesh"
        assert all(p.is_file() for p in (stage.export / "global").rglob("wrfout_d01_*"))

    def test_a_percentile_pass_skips_the_rows_it_never_reads_in_the_same_order(self, stage, monkeypatch):
        batch_products = pytest.importorskip("woof.ensemble.batch_products")
        if not hasattr(batch_products, "with_percentiles"):
            pytest.skip("engine without percentiles")
        monkeypatch.setattr(ep, "_optional_render_products", lambda renderer, asked=(): tuple(asked))
        # The stand-in has one member; the roster woof asks for is the next test's subject.
        monkeypatch.setattr(batch_products, "PERCENTILE_MIN_MEMBERS", 1, raising=False)
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False,
                                           frames="export", percentiles_only=True)
        assert {skip for _, skip in stage.reads} == {ep.PERCENTILE_UNUSED_FIELDS}
        assert [s for _, s, _ in _Collector.seen] == list(STAMPS)
        assert receipt["render_products"] == ["percentile"]

    def test_a_percentile_pass_that_draws_gust_reads_its_temperature_and_moisture(self, stage, monkeypatch):
        """The gust is made from the column's stability: left out, every gust percentile of the site's pass was absent."""
        batch_products = pytest.importorskip("woof.ensemble.batch_products")
        if not hasattr(batch_products, "with_percentiles"):
            pytest.skip("engine without percentiles")
        from woof.ensemble import batch_product_output

        class GustCollector(_Collector):
            def __init__(self, root, *, gust=False, **kwargs):
                super().__init__(root, **kwargs)

        monkeypatch.setattr(batch_product_output, "HeadlineDiagnosticCollector", GustCollector)
        monkeypatch.setattr(ep, "_optional_render_products", lambda renderer, asked=(): tuple(asked))
        monkeypatch.setattr(batch_products, "PERCENTILE_MIN_MEMBERS", 1, raising=False)
        ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False, frames="export",
                                 percentiles_only=True)
        left_out = {skip for _, skip in stage.reads}
        assert left_out == {tuple(n for n in ep.PERCENTILE_UNUSED_FIELDS
                                  if n not in ("T", "QVAPOR", *ep.GUST_FRAME_FIELDS))}

    def test_too_few_members_draw_the_rest_and_the_receipt_never_says_drawn(self, stage, monkeypatch):
        batch_products = pytest.importorskip("woof.ensemble.batch_products")
        if not hasattr(batch_products, "with_percentiles"):
            pytest.skip("engine without percentiles")
        monkeypatch.setattr(ep, "_optional_render_products", lambda renderer, asked=(): tuple(asked))
        from woof.ensemble import batch_product_output

        asked = {}

        class GustCollector(_Collector):
            def __init__(self, root, *, gust=False, **kwargs):
                asked["gust"] = gust
                super().__init__(root, **kwargs)

        monkeypatch.setattr(batch_product_output, "HeadlineDiagnosticCollector", GustCollector)
        why = f"percentile maps need at least {batch_products.PERCENTILE_MIN_MEMBERS} members, and this ensemble has 1"
        receipt = ep.run_ensemble_products(stage.root, out=stage.root / "pct", keep_member_frames=False, percentiles=True)
        assert asked["gust"] is True, "the gust mean, spread and chance maps do not go with the percentiles"
        assert receipt["percentiles"] == f"asked, but not drawn: {why}"
        assert receipt["render_products"] == list(ep.RENDER_PRODUCTS)
        with pytest.raises(ep.EnsembleProductsError, match=why):
            ep.run_ensemble_products(stage.root, out=stage.root / "only", percentiles_only=True)

    def test_an_unknown_source_is_refused(self, tmp_path):
        with pytest.raises(ep.EnsembleProductsError, match="--ensemble-frames"):
            ep.run_ensemble_products(tmp_path, frames="cache")

    def test_the_products_door_takes_the_option(self):
        import argparse
        from woof.hex import products_door

        parser = argparse.ArgumentParser()
        products_door.add_products_arguments(parser)
        assert parser.parse_args(["--ensemble", "R", "--ensemble-frames", "export"]).ensemble_frames == "export"
        assert parser.parse_args(["--ensemble", "R"]).ensemble_frames == "export"
        assert parser.parse_args(["--ensemble", "R", "--ensemble-frames", "export-only"]).ensemble_frames == "export-only"
