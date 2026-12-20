"""A region's gfs_v17 start finds the analysis its init was made from.

THE BREAKAGE THIS PREVENTS (reproduced on a rented card on 3 Dec 2026, and so through 0.7.11):
`woof hex regional --point 40.6,-91.3 --fine-dx-m 3000 --source gfs --forecast-arg=--physics-suite=gfs_v17` wrote its
init with `woof hex init` from the decoded lead, and the forecast stopped at its start on "the gfs_v17 start needs the
GFS analysis this init was made from; <work>/init/init-source-receipt.json is absent". The lead's own receipt names
the pgrb2 and the sfcanl; the init stage now writes it beside the init, with the cull's grid, for a gfs_v17 run only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from woof.hex import gfs_v17_start
from woof.hex import regional_door as door
from woof.hex.cli import build_parser


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _region(tmp_path, *suite_words):
    args = build_parser().parse_args(
        ["regional", "--point", "40.6,-91.3", "--fine-dx-m", "3000", "--radius-km", "300", "--background-km", "96",
         "--source", "gfs", "--cycle", "2024-05-21T00", "--hours", "1", "--work-dir", str(tmp_path / "run"),
         *suite_words])
    return args, door.plan(args)


def _decoded_lead(tmp_path, value):
    """The table road's first lead as the intermediate stage leaves it: its MET file, its receipt naming both GFS
    files, and the listing the init reads."""
    met = Path(value["paths"]["met"])
    lead = met / "leads" / "f000"
    (lead / "products").mkdir(parents=True)
    pgrb = lead / "products" / "gfs.t00z.pgrb2.0p25.f000"
    sfcanl = lead / "products" / "gfs.t00z.sfcanl.nc"
    for path in (pgrb, sfcanl):
        path.write_bytes(b"x")
    made = lead / ("MET:" + value["start_time"][:13])
    made.write_bytes(b"MET")
    target = met / made.name
    target.symlink_to(made)
    (lead / "init-source-receipt.json").write_text(json.dumps({
        "schema": "gpuwm-hex.init-source-receipt/v1", "source": "gfs", "cycle": "2024-05-21_00:00:00",
        "valid_time": "2024-05-21_00:00:00", "lead_hours": 0,
        "products": [{"role": "primary", "file": str(pgrb), "url": "https://example.invalid/pgrb",
                      "index_url": "https://example.invalid/pgrb.idx", "sha256": _sha(pgrb)},
                     {"role": "cold-soil-donor", "file": str(sfcanl), "sha256": _sha(sfcanl)}]}))
    (met / "intermediate-receipt.json").write_text(json.dumps({
        "schema": "gpuwm-hex.table-intermediates/v1", "source": "gfs", "cycle": value["cycle"],
        "files": [{"lead_hours": 0, "path": str(target), "source_dir": str(lead)}]}))
    return pgrb, sfcanl


def _init_stage(tmp_path, monkeypatch, args, value):
    grid = tmp_path / "cull.grid.nc"
    monkeypatch.setattr(door, "_generated", lambda value: {
        "vertical": {"cull_artifact": str(tmp_path / "v.nc")},
        "cull": {"static": str(tmp_path / "s.nc"), "grid": str(grid)}})
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append([str(w) for w in argv]) or 0)
    notes = []
    result = door._stage_init_state(args, value, argparse.Namespace(note=notes.append))
    assert result["returncode"] == 0 and seen[0][0] == "init"
    return grid, notes


def test_a_gfs_v17_region_writes_the_start_its_sources_beside_the_init(tmp_path, monkeypatch):
    args, value = _region(tmp_path, "--forecast-arg=--physics-suite=gfs_v17")
    pgrb, sfcanl = _decoded_lead(tmp_path, value)
    grid, notes = _init_stage(tmp_path, monkeypatch, args, value)
    init = Path(value["paths"]["init"])
    found = gfs_v17_start.analysis_sources(init)        # 0.7.11: "... init-source-receipt.json is absent"
    assert found["pgrb"] == pgrb and found["sfcanl"] == sfcanl and found["grid"] == grid
    assert found["cycle"] == "2024-05-21_00:00:00" and found["pgrb_url"] == "https://example.invalid/pgrb"
    assert gfs_v17_start.init_source(init) == "gfs"
    receipt = json.loads(init.with_name("init-source-receipt.json").read_text())
    assert receipt["regional_init"]["lead_receipt"].endswith("leads/f000/init-source-receipt.json")
    assert any("gfs_v17 start's sources" in note for note in notes)


def test_another_suite_writes_nothing_beside_the_init(tmp_path, monkeypatch):
    """Every other region keeps its start, products and brand as before: no receipt appears beside its init."""
    args, value = _region(tmp_path, "--forecast-arg=--physics-suite=convection_permitting")
    _decoded_lead(tmp_path, value)
    _init_stage(tmp_path, monkeypatch, args, value)
    assert not Path(value["paths"]["init"]).with_name("init-source-receipt.json").exists()
    args, value = _region(tmp_path / "plain")
    _decoded_lead(tmp_path / "plain", value)
    _init_stage(tmp_path / "plain", monkeypatch, args, value)
    assert not Path(value["paths"]["init"]).with_name("init-source-receipt.json").exists()


def test_a_start_with_no_decoded_lead_names_the_missing_file_as_before(tmp_path):
    """A start on the composition road (a storm merge) decodes no lead receipt: nothing is written, and the gfs_v17
    start names the missing file as before."""
    _, value = _region(tmp_path, "--forecast-arg=--physics-suite=gfs_v17")
    init = Path(value["paths"]["init"])
    assert door.write_start_source_receipt(value, init) is None
    with pytest.raises(ValueError, match="init-source-receipt.json is absent"):
        gfs_v17_start.analysis_sources(init)


def test_the_grid_is_read_from_either_spelling():
    assert gfs_v17_start.receipt_grid({"init_argv": ["--grid", "/a.grid.nc"]}) == Path("/a.grid.nc")
    assert gfs_v17_start.receipt_grid({"grid": "/b.grid.nc"}) == Path("/b.grid.nc")
    assert gfs_v17_start.receipt_grid({"init_argv": ["--grid", "/a.grid.nc"], "grid": "/b.grid.nc"}) == Path(
        "/a.grid.nc")
    assert gfs_v17_start.receipt_grid({}) is None
