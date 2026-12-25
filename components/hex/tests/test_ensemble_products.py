"""products --ensemble: the ensemble record it reads, the words on its maps, its refusals and the door hook.

The card path (converter -> engine collector -> GPU reduction -> rw_ensbatch) is proven on the real case, not
here: these tests need no card and no engine binary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from woof.hex import ensemble_products as ep
from woof.hex import products_door
from woof.hex.errors import MpasPortError

REFS_ROW = {"id": "rrfs-ens", "aliases": ["refs", "refs-member", "rrfsens"], "label": "REFS",
            "display_name": "RRFS v1 ensemble member (REFS), public 3 km CONUS subset"}
GEFS_ROW = {"id": "gefs", "display_name": "NCEP GEFS 0.25 degree ensemble member"}


def _parser():
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    return parser


def _regional(tmp_path, members):
    record = {"schema": ep.REGIONAL_SCHEMA, "source": "rrfs-ens", "start_time": "2026-12-07_00:00:00", "hours": 6,
              "members": members, "missing": [], "stages": {}, "products": {}}
    (tmp_path / "ensemble.json").write_text(json.dumps(record))
    return record


class TestDoorHook:
    def test_products_takes_ensemble(self):
        args = _parser().parse_args(["--ensemble", "RUN", "--ensemble-valid-time", "2026-12-07_01:00:00"])
        assert args.ensemble == "RUN" and args.ensemble_valid_time == ["2026-12-07_01:00:00"]
        assert args.no_member_frames is False and args.ensemble_window == "mesh"

    def test_products_without_ensemble_is_unchanged(self):
        args = _parser().parse_args(["RUN_DIR"])
        assert args.ensemble is None and args.forecast_dir == "RUN_DIR"

    def test_run_products_hands_an_ensemble_to_the_stage(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(ep, "run_from_args", lambda args: seen.setdefault("run", args.ensemble) and 0)
        assert products_door.run_products(_parser().parse_args(["--ensemble", "/runs/x"])) == 0
        assert seen == {"run": "/runs/x"}


class TestEnsembleRecord:
    def test_regional_members_split_by_outcome(self, tmp_path):
        _regional(tmp_path, [{"key": "m001", "row": "rrfs-ens", "outcome": "ran", "forecast": "/f/m001"},
                             {"key": "m002", "row": "rrfs-ens", "outcome": "missing"},
                             {"key": "rrfs", "row": "rrfs", "outcome": "ran", "forecast": "/f/rrfs"}])
        record, ran, missing = ep.read_ensemble(tmp_path)
        assert [ep.member_key(r) for r in ran] == ["m001", "rrfs"]
        assert [ep.member_key(r) for r in missing] == ["m002"]
        assert [ep.member_family(r, record) for r in ran] == ["rrfs-ens", "rrfs"]

    def test_missing_member_is_named_with_its_stage(self, tmp_path):
        record = _regional(tmp_path, [{"key": "m002", "outcome": "missing"}, {"key": "m003", "outcome": "missing"}])
        record["missing"] = [{"key": "m002", "stage": "intermediate", "reason": "not published"}]
        assert ep.missing_reason({"key": "m002"}, record) == {"key": "m002", "stage": "intermediate",
                                                              "reason": "not published"}
        assert ep.missing_reason({"key": "m003"}, record)["stage"] == "forecast"
        assert ep.missing_reason({"run_id": "mem004", "missing": {"stage": "init", "reason": "oom"}}, {}) == {
            "key": "mem004", "stage": "init", "reason": "oom"}

    def test_global_member_whose_products_failed_keeps_its_forecast(self, tmp_path):
        record = {"schema": ep.GLOBAL_SCHEMA, "row": "global-60km", "source": "gefs", "cycle": "2026-12-07T00",
                  "members": [{"run_id": "mem001", "member": 1, "forecast": "/f/1",
                               "missing": {"stage": "products", "reason": "x"}},
                              {"run_id": "mem002", "member": 2, "missing": {"stage": "forecast", "reason": "oom"}}]}
        (tmp_path / "ensemble.json").write_text(json.dumps(record))
        _, ran, missing = ep.read_ensemble(tmp_path)
        assert [r["run_id"] for r in ran] == ["mem001"] and [r["run_id"] for r in missing] == ["mem002"]
        assert ep.member_family(ran[0], record) == "gefs"

    def test_other_schema_is_refused_by_name(self, tmp_path):
        (tmp_path / "ensemble.json").write_text(json.dumps({"schema": "something/v9", "members": []}))
        with pytest.raises(MpasPortError, match=r"^products: .*not gpuwm-hex.regional-ensemble/v1"):
            ep.read_ensemble(tmp_path)

    def test_no_member_ran_is_refused_with_the_missing_named(self, tmp_path):
        _regional(tmp_path, [{"key": "m001", "outcome": "missing"}, {"key": "m002", "outcome": "missing"}])
        with pytest.raises(ep.EnsembleProductsError, match="missing: m001, m002"):
            ep.read_ensemble(tmp_path)

    def test_missing_record_names_the_remedy(self, tmp_path):
        with pytest.raises(ep.EnsembleProductsError, match="holds ensemble.json"):
            ep.read_ensemble(tmp_path / "nowhere")


class TestValidTimeRefusal:
    def test_a_time_no_member_wrote_names_the_option_the_door_has(self, tmp_path, monkeypatch):
        """The refusal names --ensemble-valid-time, the option products takes (it has no --valid-time)."""
        _regional(tmp_path, [{"key": "m001", "row": "rrfs-ens", "outcome": "ran", "forecast": str(tmp_path)}])
        monkeypatch.setattr(ep, "member_inputs", lambda row: {
            "key": "m001", "forecast": tmp_path, "mesh": tmp_path / "ensemble.json", "init": None,
            "start": "2026-12-07_00:00:00", "frames": {"2026-12-07_01:00:00": tmp_path / "f"}})
        with pytest.raises(ep.EnsembleProductsError, match="give --ensemble-valid-time as") as caught:
            ep.run_ensemble_products(tmp_path, valid_times=["2026-12-07_07:00:00"])
        option = str(caught.value).split("give ")[1].split(" as")[0]
        assert any(option in action.option_strings for action in _parser()._actions)
        assert not (tmp_path / "ensemble-products").exists()


class TestMapsAlreadyDrawn:
    """The doors draw these maps themselves; the same command by hand afterwards was refused."""

    def _drawn(self, tmp_path, monkeypatch, asked=None):
        import os

        _regional(tmp_path, [{"key": "m001", "row": "rrfs-ens", "outcome": "ran", "forecast": str(tmp_path)}])
        frame = tmp_path / "history.nc"
        frame.write_text("a frame")
        monkeypatch.setattr(ep, "member_inputs", lambda row: {
            "key": "m001", "forecast": tmp_path, "mesh": tmp_path / "ensemble.json", "init": None,
            "start": "2026-12-07_00:00:00", "frames": {"2026-12-07_01:00:00": frame}})
        out = tmp_path / "ensemble-products"
        (out / "d01").mkdir(parents=True)
        (out / "d01" / "ensemble-manifest.json").write_text("{}")
        plain = {"window": "mesh", "percentiles": False, "gust": False, "frames": "export", "percentiles_only": False,
                 "valid_times": None, "member_frames": True, "points": None, "soundings": True}
        receipt = out / ep.RECEIPT_NAME
        receipt.write_text(json.dumps({"asked": {**plain, **(asked or {})}, "members": [{"key": "m001"}], "maps": 4,
                                       "label": "Init", "missing": [], "manifest": "d01/ensemble-manifest.json",
                                       "frames": [{"valid_time": "t", "status": "complete"}]}))
        later = frame.stat().st_mtime + 60
        os.utime(receipt, (later, later))
        # Whatever has to be drawn stops here, after the old maps were kept or set aside.
        def stop():
            raise ep.EnsembleProductsError("drawing")
        monkeypatch.setattr(ep, "_require_netcdf_reader", stop)
        return out, frame, receipt

    def test_the_same_maps_are_kept(self, tmp_path, monkeypatch, capsys):
        out, _, _ = self._drawn(tmp_path, monkeypatch)
        assert ep.run_from_args(_parser().parse_args(["--ensemble", str(tmp_path)])) == 0
        assert capsys.readouterr().out.startswith("KEPT") and (out / ep.RECEIPT_NAME).is_file()

    @pytest.mark.parametrize("change", ["percentiles", "newer frame", "another member"])
    def test_other_or_older_maps_are_set_aside_and_drawn_again(self, tmp_path, monkeypatch, change):
        import os

        out, frame, receipt = self._drawn(tmp_path, monkeypatch)
        if change == "newer frame":
            later = receipt.stat().st_mtime + 60
            os.utime(frame, (later, later))
        if change == "another member":
            data = json.loads(receipt.read_text())
            when = receipt.stat().st_mtime
            receipt.write_text(json.dumps({**data, "members": [{"key": "m001"}, {"key": "m002"}]}))
            os.utime(receipt, (when, when))
        with pytest.raises(ep.EnsembleProductsError, match="drawing"):
            ep.run_ensemble_products(tmp_path, percentiles=change == "percentiles")
        [aside] = tmp_path.glob("ensemble-products.before-*Z")
        assert (aside / ep.RECEIPT_NAME).is_file() and not out.exists()


class TestNetcdfReaderRefusal:
    def test_a_missing_rust_netcdf_reader_is_refused_in_one_line_before_any_work(self, tmp_path, monkeypatch):
        from woof import netcdf_bridge

        def missing():
            raise netcdf_bridge.NetcdfBridgeMissing("rw_netcdf is not installed, so this NetCDF source cannot be "
                                                    "decoded.\n\n# build it:\n  cd tools/rustwx")
        monkeypatch.setattr(netcdf_bridge, "resolve_netcdf_bin", missing)
        _regional(tmp_path, [{"key": "m001", "row": "rrfs-ens", "outcome": "ran", "forecast": str(tmp_path)}])
        monkeypatch.setattr(ep, "member_inputs", lambda row: {
            "key": "m001", "forecast": tmp_path, "mesh": tmp_path / "ensemble.json", "init": None,
            "start": "2026-12-07_00:00:00", "frames": {"2026-12-07_01:00:00": tmp_path / "f"}})
        with pytest.raises(ep.EnsembleProductsError) as caught:
            ep.run_ensemble_products(tmp_path)
        assert "\n" not in str(caught.value) and "woof fetch-bridges" in str(caught.value)
        assert str(caught.value).startswith("products: rw_netcdf is not installed")
        assert not (tmp_path / "ensemble-products").exists()


class TestWords:
    @pytest.fixture(autouse=True)
    def table(self, monkeypatch):
        from woof.hex import init_sources
        monkeypatch.setattr(init_sources, "load_table", lambda *a, **k: {"sources": [REFS_ROW, GEFS_ROW]})

    def test_refs_line_fits_the_ensemble_slot(self):
        words = ep.init_words("rrfs-ens", "2026-12-07_00:00:00", 14)
        assert words == "Init REFS 2026-12-07 00Z x14" and len(words) <= ep.LABEL_SLOT

    def test_aliases_and_display_names(self):
        assert ep.init_words("refs", "2026-12-06_18:00:00", 5) == "Init REFS 2026-12-06 18Z x5"
        assert ep.init_words("gefs", "2026-12-07_00:00:00", 30) == "Init GEFS 2026-12-07 00Z x30"

    def test_a_long_name_gives_way_to_time_and_count(self):
        words = ep.init_words("some-very-long-unlisted-source-name", "2026-12-07_00:00:00", 14)
        assert words == "Init 2026-12-07 00Z x14"


class TestOneLattice:
    def _item(self, tmp_path, key, mesh_bytes, start="2026-12-07_00:00:00"):
        mesh = tmp_path / f"{key}.grid.nc"
        mesh.write_bytes(mesh_bytes)
        return {"key": key, "mesh": mesh, "start": start}

    def test_same_bytes_are_one_mesh(self, tmp_path):
        items = [self._item(tmp_path, "m001", b"mesh"), self._item(tmp_path, "m002", b"mesh")]
        assert ep.check_one_mesh(items) == items[0]["mesh"]

    def test_another_mesh_is_refused(self, tmp_path):
        items = [self._item(tmp_path, "m001", b"mesh"), self._item(tmp_path, "m002", b"other")]
        with pytest.raises(ep.EnsembleProductsError, match="member m002 ran on .* one lattice"):
            ep.check_one_mesh(items)

    def test_another_start_is_refused(self, tmp_path):
        items = [self._item(tmp_path, "m001", b"m"), self._item(tmp_path, "m001-l06", b"m", "2026-12-06_18:00:00")]
        with pytest.raises(ep.EnsembleProductsError, match="different times"):
            ep.check_one_start(items)


class TestMapLabel:
    """The label reaches the maps through the engine collector's keyword; the installed engine is never patched."""

    def test_an_engine_that_takes_the_label_gets_it_as_a_keyword(self, monkeypatch):
        from woof import rustwx
        from woof.ensemble import batch_product_output

        def takes(self, root, *, source_label=None):
            return None
        monkeypatch.setattr(batch_product_output.HeadlineDiagnosticCollector, "__init__", takes)
        original = rustwx.run_ensemble_product_renderer
        with ep.labelled_maps("Init REFS 2026-12-07 00Z x14") as options:
            assert rustwx.run_ensemble_product_renderer is original
        assert options == {"source_label": "Init REFS 2026-12-07 00Z x14"}

    def test_an_older_engine_keeps_its_renderer_untouched(self, monkeypatch):
        from woof import rustwx
        from woof.ensemble import batch_product_output

        def older(self, root, *, masked_rain_counters=False):
            return None
        monkeypatch.setattr(batch_product_output.HeadlineDiagnosticCollector, "__init__", older)
        original = rustwx.run_ensemble_product_renderer
        with ep.labelled_maps("Init REFS 2026-12-07 00Z x14") as options:
            assert rustwx.run_ensemble_product_renderer is original
        assert options == {}


class TestOffMeshRain:
    def test_only_cells_off_the_mesh_read_zero(self):
        import numpy as np
        nan = np.float32("nan")
        fields = {"T2": np.array([[280., nan], [nan, 281.]], np.float32),
                  "RAINNC": np.array([[1., nan], [2., nan]], np.float32)}
        assert ep.off_mesh_rain(fields, masked_counters=False) == 1
        # off the mesh (T2 NaN too) reads zero; a NaN counter on the mesh stays NaN, for the engine to refuse
        assert fields["RAINNC"][0, 1] == 0 and np.isnan(fields["RAINNC"][1, 1]) and fields["RAINNC"][1, 0] == 2

    def test_an_engine_that_masks_keeps_the_nan(self):
        import numpy as np
        fields = {"T2": np.array([np.nan], np.float32), "RAINNC": np.array([np.nan], np.float32)}
        assert ep.off_mesh_rain(fields, masked_counters=True) == 0 and np.isnan(fields["RAINNC"][0])

    def test_the_engine_mask_is_asked_for_only_when_the_collector_takes_it(self):
        from types import SimpleNamespace

        def takes(root, *, masked_rain_counters=False):
            return None

        def older(root):
            return None

        assert ep.masked_rain_options(SimpleNamespace(MASKED_RAIN_COUNTERS=True, HeadlineDiagnosticCollector=takes))             == {"masked_rain_counters": True}
        assert ep.masked_rain_options(SimpleNamespace(HeadlineDiagnosticCollector=takes)) == {}
        assert ep.masked_rain_options(SimpleNamespace(MASKED_RAIN_COUNTERS=True, HeadlineDiagnosticCollector=older)) == {}

    def test_a_set_with_a_lost_member_tells_the_engine_its_whole_size(self):
        from types import SimpleNamespace

        def takes(root, *, members_planned=None):
            return None

        def older(root):
            return None

        new, old = (SimpleNamespace(HeadlineDiagnosticCollector=c) for c in (takes, older))
        assert ep.planned_options(new, 7, 8) == {"members_planned": 8}
        assert ep.planned_options(new, 8, 8) == {} and ep.planned_options(old, 7, 8) == {}

    def test_member_gust_is_off_by_default_and_asked_only_of_an_engine_that_makes_it(self):
        from types import SimpleNamespace

        def takes(root, *, gust=False):
            return None

        def older(root):
            return None

        assert _parser().parse_args(["--ensemble", "RUN"]).ensemble_gust is False
        assert _parser().parse_args(["--ensemble", "RUN", "--ensemble-gust"]).ensemble_gust is True
        assert ep.gust_options(SimpleNamespace(HeadlineDiagnosticCollector=older), False) == {}
        assert ep.gust_options(SimpleNamespace(HeadlineDiagnosticCollector=takes), True) == {"gust": True}
        # The remedy is a newer woof; it said to reinstall the woof hex wheel, which changes nothing.
        with pytest.raises(ep.EnsembleProductsError, match=r"--ensemble-gust needs woof 3\.0\.16 or later.*pip install -U recast-woof"):
            ep.gust_options(SimpleNamespace(HeadlineDiagnosticCollector=older), True)
        # the frame rows the engine's gust reads (woof.ensemble.gust.INPUTS), the others already among the defaults
        assert set(ep.GUST_DEFAULT_FIELDS) <= set(ep.FRAME_FIELDS)
        assert set(ep.GUST_FRAME_FIELDS + ep.GUST_DEFAULT_FIELDS) >= {"U", "V", "PH", "PHB", "T", "QVAPOR", "HGT", "PSFC",
                                                                      "U10", "V10", "T2", "Q2", "UST", "HFX", "QFX"}
        assert set(ep.GUST_FRAME_FIELDS) - set(ep.FRAME_FIELDS) == {"PBLH"}   # an ordinary run's gust has all but it

    def test_the_door_hands_the_gust_switch_to_the_stage(self, monkeypatch):
        seen = {}

        def stage(run, **kwargs):
            seen.update(kwargs)
            return {"frames": [], "label": "x", "maps": 0, "members": [], "missing": [], "manifest": "m"}

        monkeypatch.setattr(ep, "run_ensemble_products", stage)
        ep.run_from_args(_parser().parse_args(["--ensemble", "/runs/x"]))
        assert seen["gust"] is False
        ep.run_from_args(_parser().parse_args(["--ensemble", "/runs/x", "--ensemble-gust"]))
        assert seen["gust"] is True

    def test_frame_time_reads_converter_names(self):
        assert ep.frame_time(Path("wrfout_d01_2026-12-07_01_00_00")) == "2026-12-07_01:00:00"
        assert ep.frame_time(Path("frame_d01_2026-12-07_06_00_00.nc")) == "2026-12-07_06:00:00"
        assert ep.frame_time(Path("wrfout_d01")) is None


class TestNeighbourhoodProducts:
    def test_plain_products_keep_the_collector_requests(self):
        assert ep.neighbourhood_requests(ep.RENDER_PRODUCTS, 3000.0) is None

    def test_an_engine_without_the_table_keeps_its_requests(self, monkeypatch):
        from woof.ensemble import batch_products
        monkeypatch.delattr(batch_products, "with_neighbourhood_products", raising=False)
        assert ep.neighbourhood_requests(ep.RENDER_PRODUCTS + ("nmep",), 3000.0) is None

    def test_the_table_is_attached_at_the_lattice_spacing(self, monkeypatch):
        from woof.ensemble import batch_products
        seen = {}

        def attach(requests, *, grid_spacing_m, table=None):
            seen["dx"] = grid_spacing_m
            return ("attached",) + tuple(requests)
        monkeypatch.setattr(batch_products, "with_neighbourhood_products", attach, raising=False)
        out = ep.neighbourhood_requests(ep.RENDER_PRODUCTS + ("nmep", "lpmm"), 3000.98)
        assert out[0] == "attached" and seen["dx"] == 3000.98
        with pytest.raises(ep.EnsembleProductsError, match="grid spacing"):
            ep.neighbourhood_requests(ep.RENDER_PRODUCTS + ("lpmm",), None)


class TestPercentileSwitch:
    """--ensemble-percentiles (experimental, off by default): the percentile row is drawn only when asked and only
    when the installed rw_ensbatch advertises it; the doors forward the switch to ``products --ensemble``."""

    @staticmethod
    def _renderer(tmp_path, tokens):
        exe = tmp_path / "rw_ensbatch"
        exe.write_text("#!/bin/sh\nprintf 'gpuwm-ensemble-products.v1\\t" + "\\t".join(tokens) + "\\n'\n")
        exe.chmod(0o755)
        return exe

    def test_not_asked_draws_no_percentile_even_when_the_renderer_has_it(self, tmp_path):
        exe = self._renderer(tmp_path, ["nmep", "lpmm", "percentile"])
        assert ep._optional_render_products(exe) == ("nmep", "lpmm")

    def test_asked_draws_it_when_the_renderer_has_it(self, tmp_path):
        exe = self._renderer(tmp_path, ["nmep", "percentile"])
        assert ep._optional_render_products(exe, ("percentile",)) == ("nmep", "percentile")

    def test_asked_but_absent_from_the_renderer_draws_the_rest(self, tmp_path):
        exe = self._renderer(tmp_path, ["nmep", "lpmm"])
        assert ep._optional_render_products(exe, ("percentile",)) == ("nmep", "lpmm")

    def test_requests_carry_levels_only_with_the_row(self, monkeypatch):
        from woof.ensemble import batch_products
        if not hasattr(batch_products, "PERCENTILE_LEVELS"):
            pytest.skip("the installed woof draws no ensemble percentiles (woof 3.0.16 and later do)")
        seen = {}

        def attach(requests, levels=None):
            seen["n"] = len(requests)
            return tuple(reversed(requests))
        monkeypatch.setattr(batch_products, "with_percentiles", attach, raising=False)
        plain = ep.product_requests(ep.RENDER_PRODUCTS, 3000.0)
        assert "n" not in seen
        asked = ep.product_requests(ep.RENDER_PRODUCTS + ("percentile",), 3000.0)
        assert seen["n"] == len(plain) and [r.field for r in asked] == [r.field for r in reversed(plain)]

    def test_products_door_takes_the_switch_off_by_default(self):
        assert _parser().parse_args(["--ensemble", "RUN"]).ensemble_percentiles is False
        assert _parser().parse_args(["--ensemble", "RUN", "--ensemble-percentiles"]).ensemble_percentiles is True

    def test_the_hosts_switch_is_the_engines(self, monkeypatch):
        from woof.ensemble import production
        monkeypatch.setattr(production, "products_percentile", lambda render_products=None: True, raising=False)
        assert ep._engine_percentiles_asked() is True
        monkeypatch.setattr(production, "products_percentile", lambda render_products=None: False, raising=False)
        assert ep._engine_percentiles_asked() is False

    def test_an_engine_without_percentiles_is_not_asked(self, monkeypatch):
        from woof.ensemble import production
        monkeypatch.delattr(production, "products_percentile", raising=False)
        assert ep._engine_percentiles_asked() is False

    def test_percentiles_only_keeps_the_fields_with_levels(self):
        from woof.ensemble import batch_products
        if not hasattr(batch_products, "PERCENTILE_LEVELS"):
            pytest.skip("the installed woof draws no ensemble percentiles (woof 3.0.16 and later do)")
        requests = batch_products.with_percentiles(ep.product_requests(ep.RENDER_PRODUCTS, 3000.0))
        kept = ep.percentile_only_requests(requests)
        assert kept and all(r.percentiles for r in kept)
        assert {r.field for r in kept} <= set(batch_products.PERCENTILE_FIELDS)
        assert ep.percentile_only_requests(ep.product_requests(ep.RENDER_PRODUCTS, 3000.0)) == ()

    def test_products_door_takes_percentiles_only(self):
        args = _parser().parse_args(["--ensemble", "RUN", "--ensemble-percentiles-only"])
        assert args.ensemble_percentiles_only is True
        assert _parser().parse_args(["--ensemble", "RUN"]).ensemble_percentiles_only is False

    def test_doors_forward_the_switch(self):
        import argparse as _argparse
        from woof.hex import global_ensemble
        parser = _argparse.ArgumentParser()
        global_ensemble.add_ensemble_arguments(parser)
        assert global_ensemble.percentile_argv(parser.parse_args([])) == []
        assert global_ensemble.percentile_argv(parser.parse_args(["--ensemble-percentiles"])) == [
            "--ensemble-percentiles"]
        assert ("--ensemble-percentiles", "ensemble_percentiles", False) in global_ensemble._ZOOM_SHAPING


class TestCardRefusal:
    def test_no_card_stops_with_one_line(self, monkeypatch):
        import sys
        import types
        broken = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(
            getDeviceCount=lambda: 0)))
        monkeypatch.setitem(sys.modules, "cupy", broken)
        with pytest.raises(ep.EnsembleProductsError, match="CUDA card .* sees none"):
            ep._cuda()


class TestRendererPair:
    """rw_ensbatch and the rw_wrfbatch it launches come from one build (7 Dec 2026: black stamps)."""

    def _pair(self, tmp_path, ens: bytes, wrf: bytes):
        (tmp_path / "rw_ensbatch").write_bytes(ens)
        (tmp_path / "rw_wrfbatch").write_bytes(wrf)
        return tmp_path / "rw_ensbatch"

    def _pins(self, monkeypatch, ens: bytes, wrf: bytes):
        import hashlib
        e, w = hashlib.sha256(ens).hexdigest(), hashlib.sha256(wrf).hexdigest()
        monkeypatch.setattr(ep, "renderer_pairs", lambda: ({(e, w)}, {e}, {w}))

    def test_the_wheels_own_pair_passes(self, tmp_path, monkeypatch):
        self._pins(monkeypatch, b"ens-a", b"wrf-a")
        ep.require_one_renderer_build(self._pair(tmp_path, b"ens-a", b"wrf-a"))

    def test_a_pinned_ensbatch_beside_another_wrfbatch_is_refused_in_one_line(self, tmp_path, monkeypatch):
        self._pins(monkeypatch, b"ens-a", b"wrf-a")
        with pytest.raises(ep.EnsembleProductsError) as caught:
            ep.require_one_renderer_build(self._pair(tmp_path, b"ens-a", b"wrf-old"))
        assert "not one build" in str(caught.value) and "\n" not in str(caught.value)

    def test_another_ensbatch_beside_the_pinned_wrfbatch_is_refused(self, tmp_path, monkeypatch):
        self._pins(monkeypatch, b"ens-a", b"wrf-a")
        with pytest.raises(ep.EnsembleProductsError):
            ep.require_one_renderer_build(self._pair(tmp_path, b"ens-new", b"wrf-a"))

    def test_a_source_tree_pair_is_not_judged(self, tmp_path, monkeypatch):
        self._pins(monkeypatch, b"ens-a", b"wrf-a")
        ep.require_one_renderer_build(self._pair(tmp_path, b"ens-dev", b"wrf-dev"))

    def test_no_sibling_is_left_to_the_renderer(self, tmp_path, monkeypatch):
        self._pins(monkeypatch, b"ens-a", b"wrf-a")
        (tmp_path / "rw_ensbatch").write_bytes(b"ens-x")
        ep.require_one_renderer_build(tmp_path / "rw_ensbatch")

    def test_the_wheel_pins_one_build(self):
        """The shipped pins: rw_ensbatch's sha256 is the one rw_wrfbatch's provenance was built beside."""
        pairs, known_ens, known_wrf = ep.renderer_pairs()
        assert len(pairs) == 1 and len(known_ens) == 1 and len(known_wrf) == 1


class TestProvenancePassthrough:
    def test_parent_family_in_provenance_takes_precedence_over_top_level_row(self):
        record = {"schema": ep.REGIONAL_SCHEMA, "source": "rrfs-ens"}
        row = {"key": "m01", "row": "rrfs-ens", "provenance": {"parent_family": "hrrr", "source": "rrfs"}}
        assert ep.member_family(row, record) == "hrrr"
        # Falls back to top-level parent_family / row when provenance omits parent_family
        assert ep.member_family({"key": "m02", "parent_family": "nam", "row": "rrfs-ens"}, record) == "nam"
        assert ep.member_family({"key": "m03", "row": "rrfs-ens"}, record) == "rrfs-ens"

    def test_member_metadata_passes_provenance_whole_without_whitelist_truncation(self):
        record = {"schema": ep.REGIONAL_SCHEMA, "source": "rrfs-ens"}
        rows = [
            {
                "key": "m01", "row": "rrfs-ens", "member_tag": "m01", "member": 1,
                "provenance": {
                    "parent_family": "RRFS",
                    "source": "rrfs",
                    "source_cycle": "2026-12-06T18:00:00Z",
                    "custom_tag": "nested-value",
                    "perturbation": {
                        "method": "paired", "pair_id": 1, "sign": 1,
                        "seed": 101, "scale": 1.0,
                    },
                },
            },
            {
                "key": "m02", "row": "rrfs-ens", "member_tag": "m02", "member": 2,
                "provenance": {
                    "parent_family": "HRRR",
                    "perturbation": {
                        "method": "paired", "pair_id": 1, "sign": -1,
                        "seed": 101, "scale": 1.0,
                    },
                },
            },
        ]
        inputs = [{"key": "m01"}, {"key": "m02"}]
        metadata = ep.build_member_metadata(rows, inputs, record)
        assert [m["family"] for m in metadata] == ["RRFS", "HRRR"]
        assert metadata[0]["provenance"] == rows[0]["provenance"]
        assert metadata[1]["provenance"] == rows[1]["provenance"]
        assert metadata[0]["provenance"] is not rows[0]["provenance"]
        assert metadata[0]["perturbation"] == rows[0]["provenance"]["perturbation"]

    def test_member_metadata_omits_provenance_when_absent_for_byte_identical_default(self):
        record = {"schema": ep.REGIONAL_SCHEMA, "source": "rrfs-ens"}
        rows = [{"key": "m01", "row": "rrfs-ens", "member_tag": "m01", "member": 1}]
        inputs = [{"key": "m01"}]
        metadata = ep.build_member_metadata(rows, inputs, record)
        assert "provenance" not in metadata[0]
        assert "perturbation" not in metadata[0]
        assert metadata[0]["family"] == "rrfs-ens"


class TestWinterRows:
    def test_every_row_the_engine_types_precipitation_from_is_read(self):
        """THE BREAKAGE: the snow counter and the heights were not read from the converted frames, so a hex ensemble
        had no chance of snow, no snow total and no precipitation type, though the engine draws them."""
        precip_type = pytest.importorskip("woof.ensemble.precip_type")
        batch_products = pytest.importorskip("woof.ensemble.batch_products")
        assert {"T2", "PSFC", "QRAIN", "QSNOW", "QGRAUP", "SNOWNC", "GRAUPELNC", "TSK", "SNOWH", "SNOWFALLAC",
                "HGT"} <= set(ep.FRAME_FIELDS)
        assert set(precip_type.COLUMN) <= set(ep.FRAME_FIELDS)
        if not hasattr(batch_products, "PRODUCT_THRESHOLDS"):
            pytest.skip("engine without the winter fields")
        assert {"snow_10to1_total", "snow_kuchera_total", "ice_pellets_total", "ptype_snow"} <= {
            request.field for request in ep.product_requests(("prob",), 3000.0)}

    def test_a_percentile_pass_still_reads_none_of_them(self):
        assert {"SNOWNC", "GRAUPELNC", "TSK", "SNOWH", "SNOWFALLAC"} <= set(ep.PERCENTILE_UNUSED_FIELDS)


class TestPostageStamps:
    """The three stamp items of the 8 Dec 2026 REFS door: one product drawn twice, the member's start, the renderers
    named in the receipt."""

    def test_below_freezing_draws_no_second_temperature_page(self):
        batch_products = pytest.importorskip("woof.ensemble.batch_products")
        engine = {r.field: r for r in batch_products.default_product_requests(batch_products.DEFAULT_THRESHOLDS)[0]}
        assert engine["temperature2_below_freezing"].postage_stamp, "the engine table no longer asks it: drop the row"
        ours = {r.field: r for r in ep.product_requests(ep.RENDER_PRODUCTS, 3000.0)}
        assert set(ours) == set(engine)
        assert ours["temperature2_below_freezing"].postage_stamp is False
        assert ours["temperature2"].postage_stamp is True
        for field, request in engine.items():
            if field not in ep.POSTAGE_DUPLICATES:
                assert ours[field] == request, field
        below = ours["temperature2_below_freezing"]
        assert (below.thresholds, below.comparison, below.paintball) == (
            engine["temperature2_below_freezing"].thresholds, engine["temperature2_below_freezing"].comparison,
            engine["temperature2_below_freezing"].paintball)

    @pytest.mark.parametrize("key,row,want", [
        ("m001", {"source_cycle": "2026-12-08T12", "lead_hours": 0}, "m001 12Z"),
        ("m003-l06", {"source_cycle": "2026-12-08T06", "lead_hours": 6}, "m003-l06 06Z"),
        ("m002", {"source_cycle": "2026-12-08T06", "lead_hours": 6}, "m002 06Z+6h"),
        ("m004", {"source_cycle": "2026-12-07T18", "lead_hours": 18}, "m004 07/18Z+18h"),
        ("mem001", {}, "mem001 12Z"),
    ])
    def test_a_stamp_names_its_member_start(self, key, row, want):
        record = {"start_time": "2026-12-08_12:00:00"}
        assert ep.member_stamp_label(key, row, record) == want

    def test_the_label_reaches_the_engine_metadata(self):
        record = {"source": "rrfs-ens", "start_time": "2026-12-08_12:00:00"}
        rows = [{"key": "m001", "row": "rrfs-ens", "source_cycle": "2026-12-08T12", "lead_hours": 0}]
        metadata = ep.build_member_metadata(rows, [{"key": "m001"}], record)
        assert metadata[0]["label"] == "m001 12Z" and metadata[0]["family"] == "rrfs-ens"

    def test_the_receipt_names_both_renderers_with_sha256(self, tmp_path):
        import hashlib
        (tmp_path / "rw_ensbatch").write_bytes(b"ens")
        (tmp_path / "rw_wrfbatch").write_bytes(b"wrf")
        got = ep.renderer_record(tmp_path / "rw_ensbatch")
        assert got == {"ensbatch_exe": str((tmp_path / "rw_ensbatch").resolve()),
                       "ensbatch_exe_sha256": hashlib.sha256(b"ens").hexdigest(),
                       "renderer_exe": str((tmp_path / "rw_wrfbatch").resolve()),
                       "renderer_exe_sha256": hashlib.sha256(b"wrf").hexdigest()}
        import inspect
        assert "**renderer_record(ensbatch)" in inspect.getsource(ep)


def test_missing_percentiles_name_the_half_that_lacks_them():
    """An older woof is told to upgrade; a renderer without percentiles is never blamed on the woof beside it."""

    older = ep._percentiles_absent()
    assert "need woof 3.0.16 or later" in older and "pip install -U recast-woof" in older
    renderer = ep._percentiles_absent(engine_has_levels=True)
    assert "renderer" in renderer and "woof hex wheel" in renderer and "or later" not in renderer


def test_too_few_members_for_percentiles_is_said_by_number(monkeypatch):
    """woof makes percentiles from five members up; with four the receipt said they were drawn and none were."""
    from woof.ensemble import batch_products

    monkeypatch.setattr(batch_products, "PERCENTILE_MIN_MEMBERS", 5, raising=False)
    assert ep._too_few_for_percentiles(5) is None and ep._too_few_for_percentiles(31) is None
    assert ep._too_few_for_percentiles(4) == ("percentile maps need at least 5 members, and this ensemble has 4")


def test_percentile_requests_take_the_hosts_level_list(monkeypatch):
    """WOOF_ENSEMBLE_PERCENTILES=10,50,90 (the engine's production.percentile_levels) gives the percentile fields
    those levels only; on gives every level of the engine's table."""
    production = pytest.importorskip("woof.ensemble.production")
    if not hasattr(production, "percentile_levels"):
        pytest.skip("engine without percentile level lists")
    from woof.ensemble import batch_products
    from woof.hex import ensemble_products as ep

    monkeypatch.setenv("WOOF_ENSEMBLE_PERCENTILES", "10,50,90")
    got = {r.field: tuple(r.percentiles) for r in ep.product_requests(ep.RENDER_PRODUCTS + ("percentile",), None)
           if r.percentiles}
    assert got and set(got.values()) == {(10.0, 50.0, 90.0)}
    monkeypatch.setenv("WOOF_ENSEMBLE_PERCENTILES", "on")
    got = {r.field: tuple(r.percentiles) for r in ep.product_requests(ep.RENDER_PRODUCTS + ("percentile",), None)
           if r.percentiles}
    assert set(got.values()) == {tuple(batch_products.PERCENTILE_LEVELS)}


def test_the_rotation_maps_name_the_time_the_model_took_the_largest_value_over(tmp_path, monkeypatch):
    """A 15 min history beside hourly diagnostics files: 2-5 km rotation, which only the diagnostics carry, is the largest
    since the last of them, and the 0-1 km layer the history carries since the frame before."""
    import contextlib
    import datetime as dt
    from types import SimpleNamespace

    import woof.netcdf_bridge as bridge
    frames = {}
    for minute in range(0, 121, 15):
        at = dt.datetime(2026, 12, 22, 18) + dt.timedelta(minutes=minute)
        path = tmp_path / f"history.{at:%Y-%m-%d_%H.%M.%S}.nc"
        path.write_text("")
        frames[f"{at:%Y-%m-%d_%H:%M:%S}"] = path
        if minute % 60 == 0:
            (tmp_path / f"diag.{at:%Y-%m-%d_%H.%M.%S}.nc").write_text("")
    words = {"history": ["theta", "updraft_helicity_max_01"], "diag": ["updraft_helicity_max"]}
    monkeypatch.setattr(bridge, "open_dataset", lambda path: contextlib.nullcontext(
        SimpleNamespace(variables=dict.fromkeys(words[Path(path).name.split(".")[0]]))))
    times = ep.window_times(tmp_path, frames)
    valid = dt.datetime(2026, 12, 22, 19, 45)
    assert {field: max(at for at in closed if at < valid) for field, closed in times.items()} == {
        "uh": dt.datetime(2026, 12, 22, 19), "uh01": dt.datetime(2026, 12, 22, 19, 30)}
    # A folder that names nothing gives no time, and no title says one.
    assert ep.window_times(tmp_path / "none", {}) == {}
