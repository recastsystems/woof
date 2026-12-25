"""A member through the blend (experimental): --member names the inside row's member, --outside-member the outside's.

THE BREAKAGE THIS CLOSES: published 0.7.6 refused any --member on a blend row ("is a deterministic start"), so no REFS
member could start inside GFS and no GEFS member could start outside HRRR or REFS on a zoom globe; and with
--outside-init only a self-built outside half carried its ugwp_oro_data.nc beside the blend, so members sharing one
outside init started hrrrv5 without the GSL drag statistics."""
import json
from pathlib import Path

import numpy as np
import pytest

from woof.hex import blend_start as blend
from woof.hex import init_sources
from woof.hex.cli import build_parser


def _file(path: Path) -> Path:
    """A mesh file that is there: the checks before the fetch read no more of it here (no region in it)."""
    path.write_bytes(b"mesh")
    return path


def _rows(name):
    table = init_sources.load_table(None)
    row = init_sources.resolve_source(table, name)
    outside, inside = blend.blend_rows(table, row)
    return table, row, inside, outside


def _ns(**words):
    from argparse import Namespace

    return Namespace(**{"member": None, "outside_member": None, "start_condensate": None, "source_cache": None,
                        **words})


def test_member_rows_are_blends_of_their_rows_and_never_the_automatic_start():
    for name, pair in (("refs-gfs", ("rrfs-ens", "gfs")), ("refs-gefs", ("rrfs-ens", "gefs")),
                       ("hrrr-gefs", ("hrrr", "gefs"))):
        _, row, inside, outside = _rows(name)
        assert (inside["id"], outside["id"]) == pair
    assert _rows("refs-gfs")[1]["blend"]["taper_km"] == 400
    assert _rows("hrrr-gefs")[1]["blend"]["lid_taper_m"] == [15000, 20000]
    table = init_sources.load_table(None)
    # Every blend over an ensemble row needs a member, so auto_source never offers one (no grid: the default).
    assert blend.auto_source(table, None, 0.0)[0] == "gfs"
    blends = [r["id"] for r in table["sources"] if r.get("blend")]
    assert blends[0] == "rrfs-gfs"


def test_each_member_is_admitted_against_its_own_row():
    _, row, inside, outside = _rows("refs-gefs")
    assert blend.blend_members(row, inside, outside, _ns(member=3, outside_member=5)) == {"inside": 3, "outside": 5}
    with pytest.raises(blend.BlendRefusal, match="rrfs-ens is an ensemble; pass --member"):
        blend.blend_members(row, inside, outside, _ns(outside_member=5))
    with pytest.raises(blend.BlendRefusal, match="gefs is an ensemble; pass --outside-member"):
        blend.blend_members(row, inside, outside, _ns(member=3))
    with pytest.raises(blend.BlendRefusal, match="--member 9 is outside rrfs-ens's declared members"):
        blend.blend_members(row, inside, outside, _ns(member=9, outside_member=5))
    with pytest.raises(blend.BlendRefusal, match="--outside-member 31 is outside gefs's declared members"):
        blend.blend_members(row, inside, outside, _ns(member=3, outside_member=31))
    # With --outside-init the outside half is the caller's file: its member is optional.
    assert blend.blend_members(row, inside, outside, _ns(member=3), outside_given=True) == {"inside": 3, "outside": None}

    _, row, inside, outside = _rows("refs-gfs")
    assert blend.blend_members(row, inside, outside, _ns(member=1)) == {"inside": 1, "outside": None}
    with pytest.raises(blend.BlendRefusal, match="outside row gfs declares no members"):
        blend.blend_members(row, inside, outside, _ns(member=1, outside_member=2))

    _, row, inside, outside = _rows("hrrr-gefs")
    assert blend.blend_members(row, inside, outside, _ns(outside_member=0)) == {"inside": None, "outside": 0}
    with pytest.raises(blend.BlendRefusal, match="hrrr declares no members; a member of the outside row gefs is "
                                                 "--outside-member"):
        blend.blend_members(row, inside, outside, _ns(member=5, outside_member=5))
    with pytest.raises(blend.BlendRefusal, match="no companion"):
        blend.blend_members(row, inside, outside, _ns(outside_member=5, start_condensate="companion"))

    # The deterministic rows are unchanged: no member either side.
    _, row, inside, outside = _rows("hrrr-gfs")
    assert blend.blend_members(row, inside, outside, _ns()) == {"inside": None, "outside": None}


def test_companion_condensate_is_the_refs_inside_halfs(monkeypatch):
    from woof.hex import packaged_intermediate

    monkeypatch.setattr(packaged_intermediate, "handles", lambda name: name == "rrfs-ens")
    _, row, inside, outside = _rows("refs-gfs")
    words = _ns(member=3, start_condensate="companion", source_cache=Path("cache"))
    assert blend.blend_members(row, inside, outside, words)["inside"] == 3
    assert blend.inside_words(words) == ["--member", "3", "--start-condensate", "companion",
                                         "--source-cache", str(Path("cache").absolute())]
    assert blend.inside_words(words, prefetch=True) == ["--member=3", "--start-condensate=companion",
                                                        f"--source-cache={Path('cache').absolute()}"]
    # A deterministic blend's intermediate argv is unchanged.
    assert blend.inside_words(_ns()) == []


def test_prefetch_passes_the_member_to_the_packaged_fetch(tmp_path, monkeypatch):
    from datetime import datetime

    from woof.hex import packaged_intermediate, regional_door

    monkeypatch.setattr(packaged_intermediate, "handles", lambda name: name == "rrfs-ens")
    seen = {}
    monkeypatch.setattr(regional_door, "_prefetch_source", lambda argv: seen.setdefault("argv", argv) and 0)
    blend._prefetch_inside(tmp_path, "rrfs-ens", datetime(2026, 12, 10, 6), 0, 4, _ns(member=3))
    assert seen["argv"][6:] == ["--member=3"]


def _init(path: Path, stamp: str) -> Path:
    from netCDF4 import Dataset

    with Dataset(str(path), "w") as d:
        d.createDimension("Time", None)
        d.createDimension("StrLen", 64)
        x = d.createVariable("xtime", "S1", ("Time", "StrLen"))
        x[0, :] = np.array(list(stamp.ljust(64)), dtype="S1")
    return path


def test_run_blend_routes_each_member_and_writes_the_member_block(tmp_path, monkeypatch):
    from woof.hex import regional_door

    out = tmp_path / "blend"
    args = build_parser().parse_args([
        "init-source", "--source", "refs-gefs", "--cycle", "2026-12-10T06", "--out-dir", str(out),
        "--grid", str(_file(tmp_path / "g.nc")), "--static", str(_file(tmp_path / "s.nc")), "--member", "3",
        "--outside-member", "5", "--vertical-spec", "tc55-v1.json"])
    monkeypatch.setattr(regional_door, "admit_boundary_cycle", lambda row, cycle: None)
    monkeypatch.setattr(blend, "start_region", lambda *a, **k: None)
    monkeypatch.setattr(init_sources, "resolve_writer", lambda explicit: tmp_path / "writer")
    children = []

    def outside(child):
        children.append(child)
        (child.out_dir).mkdir(parents=True, exist_ok=True)
        (child.out_dir / "init-source-receipt.json").write_text(json.dumps({"source": child.source}))
        (child.out_dir / "init.nc").write_bytes(b"outside")
        return 0

    monkeypatch.setattr(init_sources, "run_init_source_command", outside)
    seen = {}

    def fake(arguments, row, block, inside_row, intermediate, source_cycle, lead, valid, outside_init, inside_dir,
             init, receipt, stages, outside=None):
        if outside is not None:  # the outside half runs beside the inside one (default-start/hex); wait for it
            outside.ready()
        seen.update(member=arguments.member, inside=inside_row["id"], words=blend.inside_words(arguments))
        init.write_bytes(b"blended")
        return {"weights": {"cells": {"parent": 3, "weight_one": 1}}, "spent_inputs": []}

    monkeypatch.setattr(blend, "_build_inside_and_blend", fake)
    assert blend.run_blend(args, init_sources.load_table(None),
                           init_sources.resolve_source(init_sources.load_table(None), "refs-gefs")) == 0
    # The outside child is GEFS member 5 and carries none of the inside half's words.
    (child,) = children
    assert (child.source, child.member, child.outside_member, child.start_condensate) == ("gefs", 5, None, None)
    assert seen == {"member": 3, "inside": "rrfs-ens", "words": ["--member", "3"]}
    receipt = json.loads((out / "init-source-receipt.json").read_text())
    assert receipt["member"] == {"inside": 3, "outside": 5}


def test_given_outside_init_carries_its_drag_beside_the_blend(tmp_path, monkeypatch):
    (tmp_path / "shared").mkdir()
    given = _init(tmp_path / "shared" / "init.nc", "2026-12-10_06:00:00")
    (tmp_path / "shared" / "ugwp_oro_data.nc").write_bytes(b"gsl statistics")
    out = tmp_path / "member-3"
    args = build_parser().parse_args([
        "init-source", "--source", "refs-gfs", "--cycle", "2026-12-10T06", "--out-dir", str(out),
        "--grid", str(_file(tmp_path / "g.nc")), "--static", str(_file(tmp_path / "s.nc")), "--outside-init", str(given),
        "--member", "3"])
    monkeypatch.setattr(blend, "start_region", lambda *a, **k: None)
    run = init_sources.run_init_source_command
    monkeypatch.setattr(init_sources, "run_init_source_command",
                        lambda *a, **k: pytest.fail("the outside row must not run when --outside-init is given"))

    def fake(arguments, row, block, inside_row, intermediate, source_cycle, lead, valid, outside_init, inside_dir,
             init, receipt, stages, outside=None):
        if outside is not None:  # the outside half runs beside the inside one (default-start/hex); wait for it
            outside.ready()
        init.write_bytes(b"blended")
        return {"weights": {"cells": {"parent": 3, "weight_one": 1}}, "spent_inputs": []}

    monkeypatch.setattr(blend, "_build_inside_and_blend", fake)
    assert run(args) == 0
    assert (out / "ugwp_oro_data.nc").read_bytes() == b"gsl statistics"
    receipt = json.loads((out / "init-source-receipt.json").read_text())
    assert receipt["drag"]["source"] == str(tmp_path / "shared" / "ugwp_oro_data.nc")
    assert receipt["member"] == {"inside": 3, "outside": None}


def test_from_decoded_refuses_another_members_decode(tmp_path, monkeypatch):
    out = tmp_path / "blend"
    out.mkdir()
    (out / "init-source-receipt.json").write_text(json.dumps(
        {"source": "refs-gfs", "cycle": "2026-12-10T06", "member": {"inside": 1, "outside": None}}))
    args = build_parser().parse_args([
        "init-source", "--source", "refs-gfs", "--cycle", "2026-12-10T06", "--out-dir", str(out), "--member", "3",
        "--from-decoded", "--grid", str(_file(tmp_path / "g.nc")), "--static", str(_file(tmp_path / "s.nc")),
        "--vertical-spec", "tc55-v1.json"])
    from woof.hex import regional_door

    monkeypatch.setattr(blend, "start_region", lambda *a, **k: None)
    monkeypatch.setattr(init_sources, "resolve_writer", lambda explicit: tmp_path / "writer")

    monkeypatch.setattr(regional_door, "admit_boundary_cycle", lambda row, cycle: None)
    with pytest.raises(blend.BlendRefusal, match="written for another request"):
        init_sources.run_init_source_command(args)


def test_a_single_row_refuses_the_blend_only_words(tmp_path):
    for extra, said in ((["--outside-member", "5"], "--outside-member applies to a named blend"),
                        (["--start-condensate", "companion"], "--start-condensate companion applies to a named blend")):
        args = build_parser().parse_args(["init-source", "--source", "gfs", "--cycle", "2026-12-09T00",
                                          "--out-dir", str(tmp_path / "x"), *extra])
        with pytest.raises(init_sources.InitSourceRefusal, match=said):
            init_sources.run_init_source_command(args)


def _mesh_plan(tmp_path, *extra):
    return build_parser().parse_args(['mesh-plan', '--global-mesh', '--point=35.5,-97.5', '--radius-km', '150',
                                      '--fine-dx-m', '3000', '--background-km', '96', '--card', '32gb',
                                      '--out', str(tmp_path / 'plan.json'), '--out-dir', str(tmp_path / 'run'),
                                      '--physics-suite', 'hrrrv5', '--run', '--generate', *extra])


class _Admitted(Exception):
    pass


def _stop_after_admission(monkeypatch):
    from woof.hex.swath import sizing

    monkeypatch.setattr(sizing, 'dry_run', lambda *a, **kw: {'predicted_cells': 92818})
    monkeypatch.setattr('woof.hex.engines.resolve', lambda *a: Path('/engine'))
    monkeypatch.setattr(init_sources, 'resolve_writer', lambda *a: (_ for _ in ()).throw(_Admitted()))


@pytest.mark.parametrize('extra', [
    ['--source', 'refs-gfs', '--member', '3', '--cycle', '2026-12-10T06', '--boundary-cycle', '2026-12-10T00'],
    ['--source', 'hrrr-gefs', '--outside-member', '5', '--cycle', '2026-12-10T06', '--boundary-cycle',
     '2026-12-10T00'],
    ['--source', 'refs-gefs', '--member', '3', '--outside-member', '5', '--cycle', '2026-12-10T06',
     '--boundary-cycle', '2026-12-10T00', '--lead-hours', '0'],
])
def test_mesh_plan_admits_each_member_against_its_own_row(tmp_path, monkeypatch, extra):
    from woof.hex import mesh_plan_door

    _stop_after_admission(monkeypatch)
    with pytest.raises(_Admitted):
        mesh_plan_door.run_global_mesh(_mesh_plan(tmp_path, *extra))


@pytest.mark.parametrize('extra, said', [
    (['--source', 'hrrr-gefs', '--cycle', '2026-12-10T06', '--boundary-cycle', '2026-12-10T00'],
     'gefs is an ensemble; pass --outside-member'),
    (['--source', 'refs-gfs', '--cycle', '2026-12-10T06', '--boundary-cycle', '2026-12-10T00'],
     'rrfs-ens is an ensemble; pass --member'),
    (['--source', 'gfs', '--cycle', '2026-12-09T00', '--outside-member', '5'],
     '--outside-member and --start-condensate apply to a named blend'),
])
def test_mesh_plan_refuses_a_missing_or_misplaced_member_before_the_mesh(tmp_path, monkeypatch, extra, said):
    from woof.hex import card_fit, mesh_plan_door

    _stop_after_admission(monkeypatch)
    monkeypatch.setattr(card_fit, 'run_stage', lambda *a, **kw: pytest.fail('must not build'))
    with pytest.raises(Exception, match=said):
        mesh_plan_door.run_global_mesh(_mesh_plan(tmp_path, *extra))


def test_zoom_run_without_a_source_takes_the_automatic_start(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE: the 0.7.6 changelog says the zoom globe's automatic start takes the blend for a core the fitted
    box holds; no door called auto_source, and `mesh-plan --run` with no --source answered "--run requires --source
    and --cycle"."""
    from woof.hex import mesh_plan_door

    _stop_after_admission(monkeypatch)
    arguments = _mesh_plan(tmp_path, '--cycle', '2026-12-10T06', '--boundary-cycle', '2026-12-10T00')
    with pytest.raises(_Admitted):
        mesh_plan_door.run_global_mesh(arguments)
    assert arguments.source == 'rrfs-gfs'
    assert 'SOURCE rrfs-gfs (automatic' in capsys.readouterr().out


def test_automatic_start_passes_over_a_blend_whose_inside_cycle_is_not_posted(monkeypatch):
    real = init_sources.admit_cycle

    def admit(row, cycle):
        if row['id'] == 'rrfs':
            raise init_sources.InitSourceRefusal('rrfs posted no such cycle')
        return real(row, cycle)

    monkeypatch.setattr(init_sources, 'admit_cycle', admit)
    from woof.hex import regional_door

    monkeypatch.setattr(regional_door, 'admit_boundary_cycle', lambda row, cycle: None)
    table = init_sources.load_table(None)
    row, why = blend.auto_source(table, (35.5, -97.5), 150.0, cycle='2026-12-10T06')
    assert row == 'hrrr-gfs', why


def test_a_region_takes_a_blend_with_an_ensemble_inside(tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS (to 0.7.13): `regional --source refs-gfs --member 3` refused."""
    import json

    from woof.hex.cli import main

    words = ['regional', '--point', '35.5,-97.5', '--radius-km', '480', '--fine-dx-m', '3000', '--background-km',
             '96', '--source', 'refs-gfs', '--cycle', '2026-12-10T06', '--hours', '6',
             '--work-dir', str(tmp_path / 'w'), '--stage', 'plan']
    assert main([*words, '--member', '3']) == 0
    value = json.loads(capsys.readouterr().out)
    assert (value["blend_source"], value["blend_member"], value["source"]["id"]) == ("refs-gfs", 3, "gfs")
    assert value.get("member") is None
    assert main(words) != 0 and "name its member with --member" in capsys.readouterr().err
    assert not (tmp_path / 'w' / 'mesh').exists()


def test_a_regions_own_member_is_the_blends_outside_member(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from woof.hex import regional_door as rd

    init = tmp_path / "init" / "init.nc"
    init.parent.mkdir()
    init.write_text("gefs member 5")
    seen = []

    def cli(argv, status):
        seen.append(argv)
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True)
        (out / "init.nc").write_text("blended")
        return 0

    monkeypatch.setattr(rd, "_cli", cli)
    monkeypatch.setattr(rd, "_generated", lambda value: {"cull": {"grid": "g", "static": "s"}})
    value = {"blend_source": "hrrr-gefs", "cycle": "2026-12-10T06", "lead_hours": 0, "source": {"id": "gefs"},
             "member": 5, "member_rows": ["gefs"]}
    rd._blend_over_init(SimpleNamespace(workers=4, geog=None), value, SimpleNamespace(note=lambda text: None), init, [])
    assert seen[0][seen[0].index("--outside-member") + 1] == "5" and "--member" not in seen[0]
