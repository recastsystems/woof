"""Shared-path ensemble contract v3 and product-pass gap tests.

Every test here verifies generic ensemble/perturbation contract behaviour:
- GAP-1: manifest-driven products and thresholds in family_products (leaving DEFAULT_THRESHOLDS untouched)
- GAP-2: postage-stamp member labels and parent_family metadata on <field>_members
- GAP-3: schema gpuwm-ensemble-output.v3 perturbation provenance (v2 default unchanged, v2+v3 reader parity)
- GAP-4: --all-frames sub-hourly selection and dot-separated MPAS history filename timestamps
- GAP-5: FieldProducts.describe() CLI parity ("postage"), UH lpmm_km, expanded family render scope
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble import batch_products, batch_product_output, family_products


def _refusing_program(path: Path, line: str) -> Path:
    """A stand-in renderer that prints ``line`` on stderr and exits 1.

    A ``#!/bin/sh`` file is not a program on Windows: launching it raised OSError [WinError 193] on the hosted
    windows-2025 runner (public ci 48251380541). There the stand-in is a ``.cmd`` file, which CreateProcess runs.
    """
    import os
    import stat
    if os.name == "nt":
        fake = path.with_name(path.name + ".cmd")
        fake.write_text(f"@echo off\r\n>&2 echo {line}\r\nexit /b 1\r\n", encoding="utf-8", newline="")
        return fake
    path.write_text(f"#!/bin/sh\necho '{line}' >&2\nexit 1\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# ---------------------------------------------------------------------------
# GAP-1: Manifest-driven thresholds & products (defaults untouched)
# ---------------------------------------------------------------------------

def test_gap1_default_thresholds_remain_unchanged():
    assert batch_products.DEFAULT_THRESHOLDS["uh"] == ("m2 s-2", (75.0,))
    assert batch_products.DEFAULT_THRESHOLDS["refl"] == ("dBZ", (20.0, 35.0, 40.0, 50.0))


def test_gap1_family_products_reads_manifest_products_and_thresholds():
    receipt = {
        "schema": "gpuwm-ensemble-output.v2",
        "products": [
            {"field": "refl", "units": "dBZ", "thresholds": [35.0, 40.0, 45.0],
             "comparison": "ge", "paintball": True, "spaghetti": False, "postage": False},
            {"field": "uh", "units": "m2 s-2", "thresholds": [25.0, 75.0],
             "comparison": "ge", "paintball": True, "spaghetti": False, "postage": False,
             "nmep_km": [40.0], "lpmm_km": 60.0, "grid_spacing_m": 3000.0},
            {"field": "gust", "units": "m s-1", "thresholds": [20.0],
             "comparison": "ge", "paintball": False, "spaghetti": False, "postage": False},
        ],
    }
    requests, missing = family_products.manifest_product_requests(receipt, {"refl", "uh"})
    by_field = {r.field: r for r in requests}
    assert set(by_field) == {"refl", "uh"}
    # Declared thresholds are used; refl keeps the 30/40 dBZ MRMS comparison thresholds beside them.
    assert by_field["refl"].thresholds == (30.0, 35.0, 40.0, 45.0)
    assert by_field["uh"].thresholds == (25.0, 75.0)
    # Declared NMEP/LPMM radii only with --neighbourhood.
    assert by_field["uh"].nmep_km == () and by_field["uh"].lpmm_km is None
    assert missing == ("gust",)
    asked, _ = family_products.manifest_product_requests(receipt, {"refl", "uh"}, neighbourhood=True)
    asked = {r.field: r for r in asked}
    assert asked["uh"].nmep_km == (40.0,)
    assert asked["uh"].lpmm_km == 60.0
    assert asked["uh"].grid_spacing_m == 3000.0


def test_gap1_a_spool_manifest_of_default_products_gives_the_default_family_requests():
    """Every spool manifest declares its products (the hex door's with the NMEP/LPMM table attached), so the
    family pass of a plain run must ask for exactly what it asked for before manifests were read."""
    available = {"refl", "uh", "uh01", "uh02", "uh03", "rain_total"}
    declared, _ = batch_products.default_product_requests(batch_products.DEFAULT_THRESHOLDS)
    declared = batch_products.with_neighbourhood_products(declared, grid_spacing_m=3000.98)
    receipt = {"schema": "gpuwm-ensemble-output.v2", "products": [r.describe() for r in declared]}
    from_manifest, _ = family_products.manifest_product_requests(receipt, available, dx_m=3000.0)
    fallback, _ = family_products.manifest_product_requests({}, available, dx_m=3000.0)
    assert from_manifest == fallback
    assert {30.0, 40.0} <= set({r.field: r for r in from_manifest}["refl"].thresholds)
    assert not any(r.nmep_km or r.lpmm_km is not None for r in from_manifest)


def test_gap1_family_cli_neighbourhood_is_off_by_default():
    parser = family_products.add_arguments(argparse.ArgumentParser())
    assert parser.parse_args(["RUN", "--out", "OUT"]).neighbourhood is False
    assert parser.parse_args(["RUN", "--out", "OUT", "--neighbourhood"]).neighbourhood is True


def test_gap1_family_products_falls_back_identically_when_manifest_omits_products():
    requests, missing = family_products.manifest_product_requests({}, {"refl", "uh"})
    by_field = {r.field: r for r in requests}
    assert by_field["refl"].thresholds == (20.0, 30.0, 35.0, 40.0, 50.0)
    assert by_field["uh"].thresholds == (75.0,)
    assert "rain_total" in missing


# ---------------------------------------------------------------------------
# GAP-2: Postage-stamp member labels & parent_family metadata
# ---------------------------------------------------------------------------

def test_gap2_write_product_frame_carries_member_labels_and_families_only_when_present(tmp_path):
    from woof.netcdf_bridge import open_dataset

    lat = np.array([[35.0, 35.0], [35.1, 35.1]], dtype=np.float32)
    lon = np.array([[-98.0, -97.9], [-98.0, -97.9]], dtype=np.float32)
    members_arr = np.zeros((2, 2, 2), dtype=np.float32)
    req = batch_products.FieldProducts("refl", "dBZ", (35.0,), postage_stamp=True)
    outputs = {
        "refl:mean": np.zeros((2, 2), dtype=np.float32),
        "refl:spread": np.zeros((2, 2), dtype=np.float32),
        "refl:min": np.zeros((2, 2), dtype=np.float32),
        "refl:max": np.zeros((2, 2), dtype=np.float32),
        "refl:finite_count": np.full((2, 2), 2, dtype=np.uint32),
        "refl:probability": np.zeros((1, 2, 2), dtype=np.float32),
        "refl:members": members_arr,
    }
    plain = SimpleNamespace(calls=1, _xp=np, members=2, fields={"refl": members_arr},
                            requests=(req,), outputs=outputs)
    plain_path = batch_products.write_product_frame(
        tmp_path / "plain.nc", plain, valid_time="2026-12-06T19:00:00", latitude=lat, longitude=lon)
    with open_dataset(plain_path) as ds:
        var = ds.variables["refl_members"]
        assert not hasattr(var, "member_labels")
        assert not hasattr(var, "member_families")

    labelled = SimpleNamespace(
        calls=1, _xp=np, members=2, fields={"refl": members_arr},
        requests=(req,), outputs=outputs,
        member_metadata=(
            {"member_id": 0, "key": "m01", "provenance": {"parent_family": "RRFS"}},
            {"member_id": 1, "key": "m05", "provenance": {"parent_family": "HRRR"}},
        ),
    )
    labelled_path = batch_products.write_product_frame(
        tmp_path / "labelled.nc", labelled, valid_time="2026-12-06T19:00:00", latitude=lat, longitude=lon)
    with open_dataset(labelled_path) as ds:
        var = ds.variables["refl_members"]
        assert json.loads(var.member_labels) == ["m01", "m05"]
        assert json.loads(var.member_families) == ["RRFS", "HRRR"]


# ---------------------------------------------------------------------------
# GAP-3: Perturbation provenance under schema gpuwm-ensemble-output.v3
# ---------------------------------------------------------------------------

def test_gap3_schema_v3_perturbation_provenance_and_v2_default_parity(tmp_path):
    lat = np.array([[35.0, 35.0], [35.1, 35.1]], dtype=np.float32)
    lon = np.array([[-98.0, -97.9], [-98.0, -97.9]], dtype=np.float32)
    req = (batch_products.FieldProducts("refl", "dBZ", (35.0,)),)
    renderer = tmp_path / "fake_renderer"
    renderer.write_text("#!/bin/sh\n")

    # Default without perturbation stays byte-identical v2
    spool_v2 = batch_product_output.NativeDiagnosticSpool(
        tmp_path / "run_v2", members=2, requests=req, latitude=lat, longitude=lon,
        renderer=renderer, member_metadata=({"member_id": 0}, {"member_id": 1}))
    doc_v2 = batch_product_output.read_ensemble_output_manifest(spool_v2.manifest_path)
    assert doc_v2["schema"] == "gpuwm-ensemble-output.v2"

    # With perturbation block -> schema v3, validated, readable by v2/v3 readers
    pert_meta = (
        {"member_id": 0, "key": "m01", "provenance": {"parent_family": "RRFS"},
         "perturbation": {"method": "antithetic_pair", "pair_id": 1, "sign": 1,
                          "bg_seed": 1001, "obs_seed": 2001, "rms_scale": 1.0}},
        {"member_id": 1, "key": "m02", "provenance": {"parent_family": "RRFS"},
         "perturbation": {"method": "antithetic_pair", "pair_id": 1, "sign": -1,
                          "bg_seed": 1001, "obs_seed": 2002, "rms_scale": 1.0}},
    )
    spool_v3 = batch_product_output.NativeDiagnosticSpool(
        tmp_path / "run_v3", members=2, requests=req, latitude=lat, longitude=lon,
        renderer=renderer, member_metadata=pert_meta)
    doc_v3 = batch_product_output.read_ensemble_output_manifest(spool_v3.manifest_path)
    assert doc_v3["schema"] == "gpuwm-ensemble-output.v3"
    assert doc_v3["member_metadata"][0]["perturbation"]["pair_id"] == 1
    assert doc_v3["member_metadata"][1]["perturbation"]["sign"] == -1

    # Resume accepts v3 cleanly
    resumed = batch_product_output.NativeDiagnosticSpool(
        tmp_path / "run_v3", members=2, requests=req, latitude=lat, longitude=lon,
        renderer=renderer, member_metadata=pert_meta, resume=True)
    assert resumed.manifest_schema == "gpuwm-ensemble-output.v3"

    # Invalid perturbation block is refused
    with pytest.raises(ValueError, match="perturbation"):
        batch_product_output.NativeDiagnosticSpool(
            tmp_path / "run_bad", members=1, requests=req, latitude=lat, longitude=lon,
            renderer=renderer, member_metadata=({"member_id": 0, "perturbation": {"sign": "invalid"}},))


def test_gap3_enprod_reader_accepts_both_v2_and_v3(tmp_path):
    from woof.da import enprod

    for schema_name in ("gpuwm-ensemble-output.v2", "gpuwm-ensemble-output.v3"):
        run = tmp_path / schema_name.replace(".", "_")
        (run / "d01").mkdir(parents=True)
        member_dir = run / "members" / "m01"
        member_dir.mkdir(parents=True)
        hist = member_dir / "frame_d01_2026-12-06_19_00_00.nc"
        hist.write_bytes(b"placeholder")
        doc = {
            "schema": schema_name,
            "member_order": [0],
            "keep_member_files": True,
            "member_files": [{"member_id": 0, "domain": "d01",
                              "path": "members/m01/frame_d01_2026-12-06_19_00_00.nc",
                              "bytes": hist.stat().st_size}],
            "member_metadata": [{"member_id": 0,
                                 "perturbation": {"method": "antithetic_pair", "pair_id": 0, "sign": 1}}]
            if schema_name.endswith(".v3") else [{"member_id": 0}],
        }
        (run / "d01" / "ensemble-manifest.json").write_text(json.dumps(doc))
        manifest = enprod.load_manifest(run, domain="d01")
        assert manifest.schema == schema_name
        assert manifest.n_members == 1


# ---------------------------------------------------------------------------
# GAP-4: Sub-hourly frames (--all-frames) & MPAS dot-separated history filenames
# ---------------------------------------------------------------------------

def test_gap4_mpas_history_filename_timestamp_parsing_and_all_frames(tmp_path):
    assert family_products._clock("2026-12-06_19.15.00") == "2026-12-06T19:15:00"
    assert family_products._clock("2026-12-06_19_30_00") == "2026-12-06T19:30:00"

    (tmp_path / "d01").mkdir()
    f0 = tmp_path / "members" / "m01" / "history.2026-12-06_19.00.00.nc"
    f15 = tmp_path / "members" / "m01" / "history.2026-12-06_19.15.00.nc"
    f0.parent.mkdir(parents=True)
    f0.write_bytes(b"0")
    f15.write_bytes(b"15")
    manifest = tmp_path / "d01" / "ensemble-manifest.json"
    manifest.write_text(json.dumps({
        "schema": "gpuwm-ensemble-output.v2",
        "member_order": [0],
        "member_metadata": [{"member_id": 0, "family": "rrfs"}],
        "member_files": [
            {"member_id": 0, "domain": "d01", "path": "members/m01/history.2026-12-06_19.00.00.nc"},
            {"member_id": 0, "domain": "d01", "path": "members/m01/history.2026-12-06_19.15.00.nc"},
        ],
    }))
    _, _, _, frames = family_products._input_frames(manifest)
    assert ("d01", "2026-12-06T19:00:00") in frames
    assert ("d01", "2026-12-06T19:15:00") in frames

    # Default selection keeps only whole hours; all_frames=True includes sub-hourly
    default_keys = family_products.select_frame_keys(frames)
    all_keys = family_products.select_frame_keys(frames, all_frames=True)
    assert default_keys == [("d01", "2026-12-06T19:00:00")]
    assert all_keys == [("d01", "2026-12-06T19:00:00"), ("d01", "2026-12-06T19:15:00")]

    # CLI exposes --all-frames (default False)
    parser = family_products.add_arguments(argparse.ArgumentParser())
    assert parser.parse_args(["RUN", "--out", "OUT"]).all_frames is False
    assert parser.parse_args(["RUN", "--out", "OUT", "--all-frames"]).all_frames is True


# ---------------------------------------------------------------------------
# GAP-5: describe() CLI parity ("postage"), UH lpmm_km, expanded render scope
# ---------------------------------------------------------------------------

def test_gap5_describe_uses_postage_and_round_trips_both_spellings():
    req = batch_products.FieldProducts("refl", "dBZ", (35.0,), paintball=True, postage_stamp=True)
    desc = req.describe()
    assert desc["postage"] is True
    assert "postage_stamp" not in desc
    assert batch_products.FieldProducts.from_description(desc) == req
    # Backwards-compatible reader accepts legacy postage_stamp key
    legacy = dict(desc)
    legacy["postage_stamp"] = legacy.pop("postage")
    assert batch_products.FieldProducts.from_description(legacy) == req


def test_gap5_uh_default_neighbourhood_includes_lpmm_km():
    assert batch_products.DEFAULT_NEIGHBOURHOODS["uh"]["lpmm_km"] == 60.0
    uh_req = batch_products.FieldProducts("uh", "m2 s-2", (25.0, 75.0))
    attached = batch_products.with_neighbourhood_products((uh_req,), grid_spacing_m=3000.0)[0]
    assert attached.nmep_km == (40.0,)
    assert attached.lpmm_km == 60.0
    plan = batch_products.product_memory_plan((attached,), {"uh": (8, 8)}, members=4)
    names = {row["name"] for row in plan.inventory(4)}
    assert "uh:lpmm" in names and "uh:nmep" in names


def test_gap5_family_render_scope_expands_only_when_requested():
    refl_plain = batch_products.FieldProducts("refl", "dBZ", (20.0, 35.0, 40.0, 50.0))
    uh_default = batch_products.FieldProducts("uh", "m2 s-2", (75.0,))
    assert family_products.requested_render_products(refl_plain, outputs={"refl:mean": None}) == ("prob", "mean", "pmm")
    assert family_products.should_render_family_field(uh_default, from_manifest=False) is False
    assert family_products.should_render_family_field(uh_default, from_manifest=True) is False

    # Requested via neighbourhood products, custom thresholds, or explicit render_fields
    refl_nb = batch_products.FieldProducts("refl", "dBZ", (35.0, 40.0, 45.0),
                                           nmep_km=(40.0,), lpmm_km=60.0, grid_spacing_m=3000.0)
    assert family_products.requested_render_products(
        refl_nb, outputs={"refl:mean": None, "refl:nmep": None, "refl:lpmm": None}
    ) == ("prob", "mean", "pmm", "nmep", "lpmm")

    uh_custom = batch_products.FieldProducts("uh", "m2 s-2", (25.0, 75.0),
                                             nmep_km=(40.0,), lpmm_km=60.0, grid_spacing_m=3000.0)
    assert family_products.should_render_family_field(uh_custom, from_manifest=True) is True
    assert family_products.requested_render_products(
        uh_custom, outputs={"uh:mean": None, "uh:nmep": None, "uh:lpmm": None}
    ) == ("prob", "mean", "max", "nmep", "lpmm")
    assert family_products.should_render_family_field(uh_default, from_manifest=False, render_fields={"uh"}) is True


def test_gap2_and_gap5_live_rust_postage_labels_and_uh_lpmm_render(tmp_path):
    """End-to-end Rust rw_ensbatch check: postage labels change title strip while plain default stays byte-identical,
    and UH LPMM + NMEP render cleanly through rw_ensbatch."""
    import os
    from woof import rustwx

    renderer = rustwx.find_ensemble_product_renderer(os.environ.get("WOOF_ENSEMBLE_RENDERER"))
    if renderer is None:
        pytest.skip("requires built rw_ensbatch binary (set WOOF_ENSEMBLE_RENDERER)")

    shape = (8, 10)
    lat = np.broadcast_to(np.linspace(35.0, 35.2, shape[0], dtype=np.float32)[:, None], shape).copy()
    lon = np.broadcast_to(np.linspace(-98.0, -97.7, shape[1], dtype=np.float32), shape).copy()
    valid = "2026-12-06T19:00:00"

    refl_members = np.stack([
        np.full(shape, 42.0, dtype=np.float32),
        np.full(shape, 25.0, dtype=np.float32),
    ])
    req_refl = batch_products.FieldProducts("refl", "dBZ", (35.0, 40.0, 45.0), postage_stamp=True)
    refl_outputs = {
        "refl:mean": refl_members.mean(axis=0),
        "refl:spread": refl_members.std(axis=0, ddof=1),
        "refl:min": refl_members.min(axis=0),
        "refl:max": refl_members.max(axis=0),
        "refl:finite_count": np.full(shape, 2, dtype=np.uint32),
        "refl:probability": np.stack([(refl_members >= t).mean(axis=0).astype(np.float32) for t in req_refl.thresholds]),
        "refl:members": refl_members,
    }

    plain = SimpleNamespace(calls=1, _xp=np, members=2, fields={"refl": refl_members},
                            requests=(req_refl,), outputs=refl_outputs)
    nc_plain_a = batch_products.write_product_frame(tmp_path / "plain_a.nc", plain, valid_time=valid, latitude=lat, longitude=lon)
    nc_plain_b = batch_products.write_product_frame(tmp_path / "plain_b.nc", plain, valid_time=valid, latitude=lat, longitude=lon)
    maps_a, _ = rustwx.run_ensemble_product_renderer(renderer, nc_plain_a, out_dir=tmp_path / "maps_a",
                                                     domain="d01", fields=("refl",), products=("postage",))
    maps_b, _ = rustwx.run_ensemble_product_renderer(renderer, nc_plain_b, out_dir=tmp_path / "maps_b",
                                                     domain="d01", fields=("refl",), products=("postage",))
    assert len(maps_a) == 1 and Path(maps_a[0]).read_bytes() == Path(maps_b[0]).read_bytes()

    labelled = SimpleNamespace(
        calls=1, _xp=np, members=2, fields={"refl": refl_members},
        requests=(req_refl,), outputs=refl_outputs,
        member_metadata=(
            {"member_id": 0, "key": "m01", "provenance": {"parent_family": "RRFS"}},
            {"member_id": 1, "key": "m05", "provenance": {"parent_family": "HRRR"}},
        ),
    )
    nc_labelled = batch_products.write_product_frame(tmp_path / "labelled.nc", labelled, valid_time=valid, latitude=lat, longitude=lon)
    maps_lbl, _ = rustwx.run_ensemble_product_renderer(renderer, nc_labelled, out_dir=tmp_path / "maps_lbl",
                                                       domain="d01", fields=("refl",), products=("postage",))
    assert len(maps_lbl) == 1
    assert Path(maps_lbl[0]).read_bytes() != Path(maps_a[0]).read_bytes()

    # UH with custom thresholds [25, 75] + NMEP + LPMM renders cleanly through rw_ensbatch
    uh_members = np.stack([
        np.full(shape, 90.0, dtype=np.float32),
        np.full(shape, 30.0, dtype=np.float32),
    ])
    req_uh = batch_products.FieldProducts("uh", "m2 s-2", (25.0, 75.0),
                                          nmep_km=(40.0,), lpmm_km=60.0, grid_spacing_m=3000.0)
    uh_outputs = {
        "uh:mean": uh_members.mean(axis=0),
        "uh:spread": uh_members.std(axis=0, ddof=1),
        "uh:min": uh_members.min(axis=0),
        "uh:max": uh_members.max(axis=0),
        "uh:finite_count": np.full(shape, 2, dtype=np.uint32),
        "uh:probability": np.stack([(uh_members >= t).mean(axis=0).astype(np.float32) for t in req_uh.thresholds]),
        "uh:nmep": np.stack([np.stack([(uh_members >= t).mean(axis=0).astype(np.float32) for t in req_uh.thresholds])]),
        "uh:lpmm": uh_members.mean(axis=0).astype(np.float32),
    }
    uh_prod = SimpleNamespace(calls=1, _xp=np, members=2, fields={"uh": uh_members},
                              requests=(req_uh,), outputs=uh_outputs)
    nc_uh = batch_products.write_product_frame(tmp_path / "uh.nc", uh_prod, valid_time=valid, latitude=lat, longitude=lon)
    maps_uh, _ = rustwx.run_ensemble_product_renderer(renderer, nc_uh, out_dir=tmp_path / "maps_uh",
                                                      domain="d01", fields=("uh",),
                                                      products=("prob", "mean", "max", "nmep", "lpmm"))
    names = [Path(p).name for p in maps_uh]
    assert any("ens_lpmm_uh" in n for n in names)
    assert any("ens_nmep_uh" in n for n in names)
    assert sum("ens_prob_uh" in n for n in names) == 2


def test_gap5_a_mismatched_renderer_pair_is_refused_in_the_launchers_own_words(tmp_path, monkeypatch):
    """rw_ensbatch refuses a sibling rw_wrfbatch from another build in one line; the engine passes that line on
    instead of telling the user to rebuild rw_ensbatch."""
    import stat
    from woof import rustwx

    line = ("rw_ensbatch: sibling rw_wrfbatch ABI/version mismatch (expected A, got B); "
            "rebuild or reinstall rw_ensbatch and rw_wrfbatch together")
    fake = _refusing_program(tmp_path / "rw_ensbatch", line)
    monkeypatch.setenv("WOOF_RW_ENSBATCH", str(fake))
    with pytest.raises(RuntimeError) as caught:
        rustwx.require_ensemble_diagnostic_reducer()
    assert str(caught.value) == line


def test_gap5_ensemble_products_refuses_a_mismatched_renderer_pair_in_one_line(tmp_path, capsys, monkeypatch):
    """Through the `woof ensemble-products` front door a mismatched rw_ensbatch / rw_wrfbatch pair is one
    refusal line on stderr with exit 2, before any output is written. It ended in a Python traceback (rc 1)."""
    import stat
    from woof import provenance_gate
    from woof.cli import main as cli_main

    monkeypatch.setattr(provenance_gate, "announce", lambda *a, **k: None)
    # The door is reached through --renderer.  An exported WOOF_RW_ENSBATCH or
    # WOOF_ENSEMBLE_RENDERER outranks it (rustwx.find_ensemble_product_renderer),
    # and a machine with built natives exports one: the matched real pair then
    # passed the probe and the run refused the absent manifest instead.
    monkeypatch.delenv("WOOF_RW_ENSBATCH", raising=False)
    monkeypatch.delenv("WOOF_ENSEMBLE_RENDERER", raising=False)

    line = ("rw_ensbatch: sibling rw_wrfbatch ABI/version mismatch (expected A, got B); "
            "rebuild or reinstall rw_ensbatch and rw_wrfbatch together")
    fake = _refusing_program(tmp_path / "rw_ensbatch", line)
    out = tmp_path / "products"
    rc = cli_main(["ensemble-products", str(tmp_path / "ensemble-manifest.json"), "--out", str(out),
                   "--renderer", str(fake), "--offline"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Traceback" not in err
    assert err.strip().splitlines() == [f"woof ensemble-products: {line}"]
    assert not out.exists()


def test_gap5_the_renderer_pair_refusal_reaches_every_front_door_as_a_refusal(tmp_path, monkeypatch):
    """The launcher's refusal is a ValueError, which the `woof` print boundary shows as one line with exit 2,
    and still a RuntimeError for the callers that catch one. As a bare RuntimeError it left as a traceback."""
    import stat
    from woof import rustwx

    fake = _refusing_program(tmp_path / "rw_ensbatch", "rw_ensbatch: sibling rw_wrfbatch ABI/version mismatch")
    monkeypatch.setenv("WOOF_RW_ENSBATCH", str(fake))
    with pytest.raises(ValueError) as caught:
        rustwx.require_ensemble_diagnostic_reducer()
    assert isinstance(caught.value, RuntimeError)
    assert str(caught.value) == "rw_ensbatch: sibling rw_wrfbatch ABI/version mismatch"


def test_gap2_a_gpuwm_ensemble_members_provenance_gives_readable_postage_titles(tmp_path):
    """A `woof ensemble` member's metadata row carries its provenance record, whose "label" is the record's
    canonical JSON. The stamp title is "Member N" (its number in the run's order) and the subtitle its start cycle where
    cycles differ ("Init 12Z"); the title was the JSON."""
    from woof.ensemble.lineage import trajectory_records
    from woof.netcdf_bridge import open_dataset

    records, _ = trajectory_records(
        [{"source": "gfs", "cycle": "2026-10-31T12"}, {"source": "gfs", "cycle": "2026-10-31T06"},
         {"source": "gfs", "cycle": "2026-10-31T12"}],
        variants=[{"name": "base"}, {"name": "base"}, {"name": "thompson-ysu", "wind": 1.5}])
    assert all(row["label"].startswith("{") for row in records)
    # production.py merges each record into the member's metadata row.
    metadata = tuple({**row, "member_id": member, "seed": row["seed"]} for member, row in enumerate(records))
    lat = np.array([[35.0, 35.0], [35.1, 35.1]], dtype=np.float32)
    lon = np.array([[-98.0, -97.9], [-98.0, -97.9]], dtype=np.float32)
    members_arr = np.zeros((3, 2, 2), dtype=np.float32)
    req = batch_products.FieldProducts("refl", "dBZ", (35.0,), postage_stamp=True)
    outputs = {"refl:mean": members_arr[0], "refl:spread": members_arr[0], "refl:min": members_arr[0],
               "refl:max": members_arr[0], "refl:finite_count": np.full((2, 2), 3, dtype=np.uint32),
               "refl:probability": np.zeros((1, 2, 2), dtype=np.float32), "refl:members": members_arr}
    products = SimpleNamespace(calls=1, _xp=np, members=3, fields={"refl": members_arr}, requests=(req,),
                               outputs=outputs, member_metadata=metadata)
    path = batch_products.write_product_frame(tmp_path / "stamps.nc", products, valid_time="2026-10-31T13:00:00",
                                              latitude=lat, longitude=lon)
    with open_dataset(path) as ds:
        var = ds.variables["refl_members"]
        assert json.loads(var.member_labels) == ["Member 1", "Member 2", "Member 3"]
        assert json.loads(var.member_families) == ["Init 12Z", "Init 06Z", "Init 12Z"]


def test_gap2_postage_keeps_a_plain_label_and_never_draws_ai_or_physics():
    record = {"schema": "gpuwm-member-provenance.v2", "member": 4, "source": "rrfs-ens", "source_member": 3,
              "cycle": "2026-07-17 18:00:00", "physics_arm": "base"}
    # A plain label (the hex door's `m001 12Z`) is kept as it was; "physics" is a sort key, never a stamp line.
    products = SimpleNamespace(members=1, member_metadata=(
        {"member_id": 0, "label": "m001 12Z", "provenance": {**record, "parent_family": "physics"}},))
    assert batch_products._member_stamp_metadata(products) == (["m001 12Z"], None)
