"""The 127-level grid with its lid at 66.3 km (l127-v3), and an init that keeps the analysis above 1 hPa.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, 28 Nov 2026): on l127-v2 (127 levels, rigid lid at 45 km) the winds
of the top ~2 km ran fast against the GFS analysis (+1.71 m/s global mean at 1.5 hPa at +12 h, 120 km,
``tempo_edmf``, GFS 2026-11-25 12Z) while the zonal-mean flow alone carried no excess: waves reaching the lid, zonal
wavenumber 1 first, are reflected and add to themselves there.  The same start and physics with the lid at 64.7 km
and the same levels below 45 km gave +0.03 at +6 h; no damping at the 45 km lid removed the excess without slowing
3-5 hPa.  l127-v3 keeps l127-v2's levels to 26.3 km and moves the lid to 66.3 km (+0.49 at +12 h).  A lid above
1 hPa also needs the source's levels above 1 hPa: the writer's WPS default PMIN (100 Pa) dropped GFS's eight levels
from 0.7 to 0.01 hPa and the init's top levels started 37 K too warm.
"""
import json
from pathlib import Path

import pytest

from woof.hex import global_door, init_sources
from woof.hex.cli import build_parser
from woof.hex.vertical_spec import (PACKAGED_SPECS, VerticalSpec, reflecting_lid_note, resolve_spec_path,
                                   unsponged_high_lid_note)

V2 = PACKAGED_SPECS / "l127-v2.json"
V3 = PACKAGED_SPECS / "l127-v3.json"


def test_v3_keeps_v2s_levels_below_26_km_and_moves_the_lid():
    v2, v3 = VerticalSpec.from_file(V2), VerticalSpec.from_file(V3)
    z2 = json.loads(V2.read_text())
    z3 = json.loads(V3.read_text())["specified_interfaces_m"]
    assert v3.n_vert_levels == v2.n_vert_levels == 127
    assert v3.ztop_m == pytest.approx(66318.7) and z3[-1] == v3.ztop_m
    # l127-v2 is a "tc" grid: its interfaces are the ones its own builder makes (the sea-cell column of its init)
    assert z3[96] == pytest.approx(26326.8, abs=1.0)
    thick = [b - a for a, b in zip(z3, z3[1:])]
    assert all(t > 0 for t in thick) and max(thick) < 2300 and thick[95] < thick[96] < thick[97]
    # 128 interfaces at most: the GSL orographic drag kernel holds a column of at most 128 levels
    assert len(z3) <= 129
    assert v3.sponge == json.loads(V2.read_text())["sponge"] == z2["sponge"]
    assert v3.rayleigh_damping_start_m == 52000.0
    assert v3.sha256()[:12] == "f49cdb88dcfc"
    # l127-v2 itself is untouched: its digest is the one it was folded with
    assert v2.sha256() == "911e0919d835dfd682980762ab5d6827e2eed260b0412fba1433b7aa09e85172"
    assert v3.forecast_arguments()[:6] == ["--cam-coefficient", "0.2", "--cam-damping-levels", "8",
                                           "--damping-start-m", "52000.0"]


def test_the_door_takes_v3_by_name_and_names_the_45_km_lid(tmp_path, capsys):
    assert resolve_spec_path("l127-v3") == V3.resolve()
    assert reflecting_lid_note(VerticalSpec.from_file(V2))
    assert not reflecting_lid_note(VerticalSpec.from_file(V3))
    assert not unsponged_high_lid_note(VerticalSpec.from_file(V3))
    for name in ("tc55-v1",):
        assert not reflecting_lid_note(VerticalSpec.from_file(PACKAGED_SPECS / f"{name}.json"))


def test_the_init_keeps_every_level_above_1_hpa_only_for_a_lid_above_50_km():
    assert init_sources.met_pmin_for_vertical_spec(V3) == 1.0
    assert init_sources.met_pmin_for_vertical_spec("l127-v3") == 1.0
    for name in ("l127-v2", "s2s80-v1", "tc55-v1"):
        assert init_sources.met_pmin_for_vertical_spec(PACKAGED_SPECS / f"{name}.json") is None, name
    assert init_sources.met_pmin_for_vertical_spec(None) is None


def _fake_writer(tmp_path):
    writer = tmp_path / "writer"
    writer.write_text("#!/bin/sh\nfor a; do :; done\necho \"$@\" > \"$(dirname \"$0\")/argv.txt\"\n"
                      "out=''; prev=''; for a; do [ \"$prev\" = --out ] && out=$a; prev=$a; done\n"
                      ": > \"$out\"\necho '{\"fields\": [{\"field\": \"HGT\", \"levels\": 41}]}'\n")
    writer.chmod(0o755)
    return writer


def test_decode_passes_pmin_only_when_asked(tmp_path, monkeypatch):
    row = {"id": "gfs", "decode": {"map_source": "ncep-gfs", "vtable": "x"}}
    monkeypatch.setattr(init_sources, "resolve_vtable", lambda row, root=None: tmp_path / "Vtable")
    (tmp_path / "Vtable").write_text("v")
    cycle = init_sources.Cycle.parse("2026-11-25T12") if hasattr(init_sources.Cycle, "parse") else None
    if cycle is None:
        pytest.skip("Cycle has no parse helper on this tree")
    writer = _fake_writer(tmp_path)
    init_sources.decode(row, ["a.grb2"], cycle, tmp_path, writer)
    assert "--pmin" not in (tmp_path / "argv.txt").read_text()
    init_sources.decode(row, ["a.grb2"], cycle, tmp_path, writer, pmin_pa=1.0)
    argv = (tmp_path / "argv.txt").read_text().split()
    assert argv[argv.index("--pmin") + 1] == "1" and argv[-1] == "a.grb2"
    mapped = {"id": "ifs", "decode": {"mapping": "m"}}
    with pytest.raises(Exception, match="above 1 hPa"):
        init_sources.decode(mapped, [], cycle, tmp_path, writer, pmin_pa=1.0)




def test_the_127_level_grid_the_package_names_is_l127_v3(capsys):
    """The global door's help and the no-sponge note send a user to l127-v3, not the 45 km l127-v2."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["global", "--help"])
    help_text = "".join(capsys.readouterr().out.split())
    assert "l127-v3:the127-levelgrid,lidat66.3km" in help_text
    note = unsponged_high_lid_note(VerticalSpec.from_file(Path(__file__).parent / "data" / "l127-v1.json"))
    assert note and "--vertical-spec l127-v3" in note and "l127-v2" not in note
