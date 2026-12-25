"""A region folder that was copied uses its own mesh records and writes its own edge files."""
from argparse import Namespace
import json
import os
from pathlib import Path
import shutil

import pytest

from woof.hex import regional_door, regional_ensemble

NAME = "point-n30.00w90.00-3000m-r150km"


def _mesh(run: Path) -> Path:
    mesh = run / "mesh"
    (mesh / f"{NAME}-cull.lbc").mkdir(parents=True)
    for name in ("grid", "static"):
        (mesh / f"{NAME}-cull.{name}.nc").write_text(name)
    (mesh / f"{NAME}.grid.nc").write_text("the large mesh")
    cull = {"grid": str(mesh / f"{NAME}-cull.grid.nc"), "static": str(mesh / f"{NAME}-cull.static.nc"),
            "lbc_dir": str(mesh / f"{NAME}-cull.lbc"), "row": "q3"}
    (mesh / f"{NAME}.point-generate.json").write_text(json.dumps({"cull": cull, "rows_file": str(mesh / "mesh-rows.json")}))
    (mesh / "mesh-rows.json").write_text(json.dumps({"schema": "s", "rows": [
        {"name": "p3", "kind": "generated-parent-grid", "grid": str(mesh / f"{NAME}.grid.nc")},
        {"name": "q3", "kind": "generated-cull", "grid": cull["grid"], "static": cull["static"],
         "lbc_source": cull["lbc_dir"] + " (made by the boundary stage)"}]}))
    return mesh


def _value(run: Path) -> dict:
    return {"paths": {"mesh": str(run / "mesh"), "work": str(run), "init": str(run / "init" / "init.nc"),
                      "met": str(run / "met")}, "stop_time": "2026-08-20_18:00:00", "parent": {"kept": True}}


class _Status:
    def note(self, text):
        pass


def _write_edges(monkeypatch, value):
    def produce(args, value, status):
        folder = Path(regional_door._generated(value)["cull"]["lbc_dir"])
        folder.mkdir(exist_ok=True)
        (folder / "lbc.2026-08-20_17.00.00.nc").write_text(value["paths"]["work"])
        return {"returncode": 0}

    monkeypatch.setattr(regional_door, "_stage_lbc_from_parent", produce)
    return regional_door._stage_lbc(Namespace(boundary_recipe=None), value, _Status())


@pytest.mark.parametrize("how", ["copy", "hard links"])
def test_a_copied_region_writes_its_edges_into_its_own_folder(tmp_path, monkeypatch, how):
    # THE BREAKAGE (Iowa, 23 Dec 2026): the copy's hourly edge files went over those of the run it was copied from.
    first, second = tmp_path / "first", tmp_path / "second"
    mesh = _mesh(first)
    _write_edges(monkeypatch, _value(first))
    before = {path.name: path.read_text() for path in mesh.glob("*.json")}
    shutil.copytree(first, second, copy_function=os.link if how == "hard links" else shutil.copy2)
    # (hard links share the edge file too: written again, a new file is made there)
    (second / "mesh" / f"{NAME}-cull.lbc" / "lbc.2026-08-20_17.00.00.nc").unlink()
    _write_edges(monkeypatch, _value(second))
    edge = f"{NAME}-cull.lbc/lbc.2026-08-20_17.00.00.nc"
    assert (first / "mesh" / edge).read_text() == str(first)
    assert (second / "mesh" / edge).read_text() == str(second)
    assert {path.name: path.read_text() for path in mesh.glob("*.json")} == before
    for path in (second / "mesh").glob("*.json"):
        assert str(first) not in path.read_text()


def test_a_region_copied_to_another_machine_without_its_large_mesh_reads_its_own_files(tmp_path):
    # THE BREAKAGE: "names a grid at ... that is not a file" for the large mesh the region was cut from.
    first, second = tmp_path / "first", tmp_path / "second"
    _mesh(first)
    shutil.copytree(first, second, ignore=shutil.ignore_patterns(f"{NAME}.grid.nc"))
    shutil.rmtree(first)
    assert regional_door._stage_mesh(Namespace(), {**_value(second), "source": {}}, _Status())["reused"]
    cull = regional_door._generated(_value(second))["cull"]
    assert cull["grid"] == str(second / "mesh" / f"{NAME}-cull.grid.nc")
    rows = json.loads((second / "mesh" / "mesh-rows.json").read_text())["rows"]
    assert [row["name"] for row in rows] == ["q3"] and Path(rows[0]["static"]).is_file()


def test_a_copy_of_a_copy_whose_rows_name_a_third_folder_uses_its_own(tmp_path):
    # As found (Iowa, 23 Dec 2026): the record still named the first run, the rows the second.
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    _mesh(first)
    shutil.copytree(first, second)
    rows = second / "mesh" / "mesh-rows.json"
    rows.write_text(rows.read_text().replace(str(first), str(second)))
    shutil.copytree(second, third)
    regional_door._generated(_value(third))
    for path in (third / "mesh").glob("*.json"):
        assert str(first) not in path.read_text() and str(second) not in path.read_text()


def test_records_without_their_mesh_are_refused(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    _mesh(first)
    shutil.copytree(first, second, ignore=shutil.ignore_patterns("*.nc"))
    with pytest.raises(regional_door.RegionalRefusal, match="copy the whole mesh folder"):
        regional_door._generated(_value(second))


def test_a_copied_ensemble_links_its_members_to_its_own_mesh(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    shared = _mesh(first)
    member = regional_ensemble.link_member_mesh(shared, first / "members" / "m1" / "mesh")
    _write_edges(monkeypatch, _value(member.parent))
    shutil.copytree(first, second, symlinks=True)
    # A member taken out of its ensemble still names the first run's edge folder: refused, nothing is written there.
    with pytest.raises(regional_door.RegionalRefusal, match="of another run"):
        _write_edges(monkeypatch, _value(second / "members" / "m1"))
    regional_door._generated(_value(second))
    copied = regional_ensemble.link_member_mesh(second / "mesh", second / "members" / "m1" / "mesh")
    _write_edges(monkeypatch, _value(copied.parent))
    edge = f"{NAME}-cull.lbc/lbc.2026-08-20_17.00.00.nc"
    assert (member / edge).read_text() == str(first / "members" / "m1")
    assert (copied / edge).read_text() == str(second / "members" / "m1")
    assert os.readlink(copied / f"{NAME}-cull.grid.nc") == str(second / "mesh" / f"{NAME}-cull.grid.nc")
    assert str(first) not in (copied / "mesh-rows.json").read_text()


def test_a_member_may_write_the_edges_it_shares_with_another_of_its_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    shared = _mesh(run)
    maker = run / "members" / "m1" / "mesh"
    maker.mkdir(parents=True)
    reader = regional_ensemble.link_member_mesh(shared, run / "members" / "m2" / "mesh", maker)
    _write_edges(monkeypatch, _value(reader.parent))
    assert (maker / f"{NAME}-cull.lbc" / "lbc.2026-08-20_17.00.00.nc").is_file()
