"""A region's mesh stage is reused on its exact plan, every file sha256-checked (woof.hex.mesh_cache).

THE BREAKAGE (WOOF gate row hex-region-refs-m001, woof hex 0.7.8, 16 Dec 2026): every run of a region generated its
mesh again (40 s on a customer box, 65 s on a loaded one) although the same plan writes the same bytes.
"""
from __future__ import annotations

import json
import os
from argparse import Namespace
from pathlib import Path

import pytest

from woof.hex import mesh_cache, regional_door


def _plan(tmp_path, out: Path, radius="220.0"):
    return ["mesh-plan", "--point=41.5,-75.0", "--radius-km", radius, "--fine-dx-m", "3000.0", "--generate",
            "--out-dir", str(out), "--vertical-spec", str(tmp_path / "vertical.json"), "--geog", str(tmp_path / "geog")]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Engines, a vertical declaration and a geography for plan_key, and a fake generator for the stage."""
    from woof.hex import engines, mesh_point
    (tmp_path / "vertical.json").write_text('{"n_vert_levels": 59}')
    geog = tmp_path / "geog" / "topo_gmted2010_30s"
    geog.mkdir(parents=True)
    (geog / "00001-01200.00001-01200").write_bytes(b"terrain")
    for name in ("rw_mpas_mesh", "rw_mpas_static"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(engines, "resolve",
                        lambda spec, explicit=None: tmp_path / ("rw_mpas_mesh" if spec is engines.MESH else "rw_mpas_static"))
    monkeypatch.setattr(mesh_point, "resolve_geog", lambda explicit: Path(explicit))
    calls = []

    def generate(argv, status):
        out = Path(argv[argv.index("--out-dir") + 1])
        calls.append(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "logs").mkdir(exist_ok=True)
        (out / "logs" / "mesh.log").write_text("GENERATE ...")
        (out / "point-cull.grid.nc").write_bytes(bytes(range(256)) * 64)
        (out / ".rw-mpas-plans").mkdir(exist_ok=True)
        (out / ".rw-mpas-plans" / "a.plan").write_bytes(b"plan")
        (out / "point.point-generate.json").write_text(json.dumps(
            {"cull": {"grid": str(out / "point-cull.grid.nc"), "lbc_dir": str(out / "point-cull.lbc")}}))
        return 0

    monkeypatch.setattr(regional_door, "_cli", generate)
    monkeypatch.setenv(mesh_cache.ENV, str(tmp_path / "cache"))
    return Namespace(calls=calls, geog=geog)


class _Notes:
    def __init__(self):
        self.said = []

    def note(self, text):
        self.said.append(text)


def test_the_cache_is_under_the_cache_root_and_off_when_asked():
    assert mesh_cache.cache_dir({}) == Path.home() / ".cache" / "woof hex" / "mesh"
    assert mesh_cache.cache_dir({"XDG_CACHE_HOME": "/x"}) == Path("/x/woof hex/mesh")
    assert mesh_cache.cache_dir({"WOOF_HEX_CACHE_ROOT": "/c"}) == Path("/c/mesh")
    assert mesh_cache.cache_dir({"WOOF_HEX_CACHE_ROOT": "/c", mesh_cache.ENV: "off"}) is None
    assert mesh_cache.cache_dir({mesh_cache.ENV: "/m"}) == Path("/m")


def test_the_mesh_stage_generates_once_and_the_next_run_of_the_same_plan_reads_the_cache(tmp_path, world):
    first, second = tmp_path / "a" / "mesh", tmp_path / "b" / "mesh"
    cold = regional_door._generate_mesh(_plan(tmp_path, first), first, _Notes())
    assert cold["returncode"] == 0 and cold["mesh_cache"]["hit"] is False and cold["mesh_cache"]["stored"]["stored"]
    notes = _Notes()
    hit = regional_door._generate_mesh(_plan(tmp_path, second), second, notes)
    assert world.calls == [first], "the second run of the same plan generated again"
    assert hit["returncode"] == 0 and hit["mesh_cache"]["hit"] is True and any("from the cache" in t for t in notes.said)
    assert (second / "point-cull.grid.nc").read_bytes() == (first / "point-cull.grid.nc").read_bytes()
    assert (second / ".rw-mpas-plans" / "a.plan").read_bytes() == b"plan"
    assert not (second / "logs").exists()
    receipt = json.loads((second / "point.point-generate.json").read_text())
    assert receipt["cull"]["grid"] == str(second / "point-cull.grid.nc")     # the receipt names this run's folder
    assert (second / "point.point-generate.json").read_text().replace(str(second), str(first)) == \
        (first / "point.point-generate.json").read_text()


def test_another_plan_or_a_changed_geography_generates_again(tmp_path, world):
    one = tmp_path / "a" / "mesh"
    regional_door._generate_mesh(_plan(tmp_path, one), one, _Notes())
    two = tmp_path / "b" / "mesh"
    regional_door._generate_mesh(_plan(tmp_path, two, radius="250.0"), two, _Notes())
    tile = world.geog / "00001-01200.00001-01200"
    stat = tile.stat()
    os.utime(tile, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    three = tmp_path / "c" / "mesh"
    regional_door._generate_mesh(_plan(tmp_path, three), three, _Notes())
    assert world.calls == [one, two, three]


def test_an_entry_whose_bytes_changed_is_refused_and_the_stage_generates(tmp_path, world):
    one = tmp_path / "a" / "mesh"
    stored = regional_door._generate_mesh(_plan(tmp_path, one), one, _Notes())["mesh_cache"]["stored"]
    held = tmp_path / "cache" / stored["key"] / "files" / "point-cull.grid.nc"
    held.write_bytes(b"\xff" + held.read_bytes()[1:])          # the first byte was 0
    two = tmp_path / "b" / "mesh"
    notes = _Notes()
    result = regional_door._generate_mesh(_plan(tmp_path, two), two, notes)
    assert world.calls == [one, two] and result["mesh_cache"]["hit"] is False
    assert "sha256 differs" in result["mesh_cache"]["refused"]
    assert (two / "point-cull.grid.nc").read_bytes() == (one / "point-cull.grid.nc").read_bytes()


def test_with_the_cache_off_the_stage_generates_as_before(tmp_path, world, monkeypatch):
    monkeypatch.setenv(mesh_cache.ENV, "off")
    for name in ("a", "b"):
        out = tmp_path / name / "mesh"
        assert regional_door._generate_mesh(_plan(tmp_path, out), out, _Notes()) == {"returncode": 0}
    assert len(world.calls) == 2 and not (tmp_path / "cache").exists()


def test_a_stage_that_wrote_no_plan_receipt_is_not_stored(tmp_path, world, monkeypatch):
    monkeypatch.setattr(regional_door, "_cli", lambda argv, status: 0)
    out = tmp_path / "a" / "mesh"
    result = regional_door._generate_mesh(_plan(tmp_path, out), out, _Notes())
    assert result["mesh_cache"]["stored"]["stored"] is False
    assert not [path for path in (tmp_path / "cache").glob("*") if path.name != "memo"]
