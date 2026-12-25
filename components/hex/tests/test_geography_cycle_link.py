"""A geography folder holding a link back to its own ancestor builds a static: the link is skipped in one line.

THE BREAKAGE THIS PREVENTS (0.7.6 to 0.7.13): a geography holding `landuse_30s/landuse_30s -> landuse_30s` stopped every
regional, global, nest and mesh run before its mesh, though no dataset is read through such a link.
"""
import hashlib
import os
from pathlib import Path

import pytest

from woof.hex import static_cache
from woof.hex.static_cache import geography


@pytest.fixture(autouse=True)
def _nothing_said_yet(monkeypatch):
    monkeypatch.setattr(static_cache, "_SKIPPED_LINKS", set())


def _tree(root: Path) -> Path:
    (root / "landuse_30s").mkdir(parents=True)
    (root / "landuse_30s" / "index").write_text("type=categorical\n")
    (root / "landuse_30s" / "00001-01200.00001-01200").write_bytes(b"\x01\x02" * 64)
    (root / "topo_30s").mkdir()
    (root / "topo_30s" / "index").write_text("type=continuous\n")
    (root / ".keep").write_text("")
    return root


@pytest.mark.parametrize("link, target", [("landuse_30s/landuse_30s", "landuse_30s"), ("topo_30s/back", ".")])
def test_a_link_to_its_own_ancestor_is_skipped_in_one_line(tmp_path, capsys, link, target):
    root = _tree(tmp_path / "WPS_GEOG")
    plain = geography(root, tmp_path / "digests")
    os.symlink((root / target).resolve(), root / link)
    held = geography(root, tmp_path / "digests")
    geography(root, tmp_path / "digests")
    assert held == plain   # the same files and the same cache key as the tree without the link
    said = capsys.readouterr().err.splitlines()
    assert len(said) == 1 and said[0].startswith(f"geography: skipped {root / link}, a link back to the folder")
    assert (root / link).is_symlink()


def test_a_link_out_of_the_tree_is_still_geography(tmp_path, capsys):
    root = _tree(tmp_path / "WPS_GEOG")
    elsewhere = tmp_path / "shared" / "modis"
    elsewhere.mkdir(parents=True)
    (elsewhere / "index").write_text("type=categorical\n")
    os.symlink(elsewhere, root / "modis_landuse_20class_30s")
    manifest = geography(root, tmp_path / "digests")
    expected = []
    for name in ("landuse_30s/00001-01200.00001-01200", "landuse_30s/index", "modis_landuse_20class_30s/index",
                 "topo_30s/index"):
        data = (root / name).read_bytes()
        expected.append(dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    assert manifest["files"] == expected
    assert manifest["sha256"] == hashlib.sha256(static_cache._json(expected)).hexdigest()
    assert capsys.readouterr().err == ""


def test_no_door_stops_on_such_a_link():
    src = Path(static_cache.__file__).parent
    for name in ("regional_door.py", "global_door.py", "add_nest_door.py", "mesh_point.py", "static_cache.py"):
        assert "geography_cycle_refusal" not in (src / name).read_text(encoding="utf-8"), name
