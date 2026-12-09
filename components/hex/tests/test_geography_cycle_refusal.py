"""A geography root holding a directory link to its own ancestor is refused by name before any static.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 release doors, a test host, 8 Dec 2026): a test host's WPS_GEOG held
`landuse_30s/landuse_30s -> landuse_30s`.  A plain regional run stopped in its static step with exit 2, and
regional.log and status.json said only "the mesh stage exited 2".  A tree without cycles keeps the same
static cache manifest and key bytes.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from woof.hex import static_cache
from woof.hex.static_cache import door_geography_cycle_refusal, geography, geography_cycle_refusal


def _tree(root: Path) -> Path:
    (root / "landuse_30s").mkdir(parents=True)
    (root / "landuse_30s" / "index").write_text("type=categorical\n")
    (root / "landuse_30s" / "00001-01200.00001-01200").write_bytes(b"\x01\x02" * 64)
    (root / "topo_30s").mkdir()
    (root / "topo_30s" / "index").write_text("type=continuous\n")
    (root / ".keep").write_text("")
    return root


def test_self_link_is_refused_by_name(tmp_path):
    root = _tree(tmp_path / "WPS_GEOG")
    os.symlink(root / "landuse_30s", root / "landuse_30s" / "landuse_30s")
    words = geography_cycle_refusal(root)
    link = root / "landuse_30s" / "landuse_30s"
    assert words.startswith(f"geography symlink cycle: {link} links to {root / 'landuse_30s'}")
    assert "its own ancestor folder" in words
    assert "Remove that link, or replace it with the folder it should name" in words
    assert "nothing was built" in words
    assert door_geography_cycle_refusal(root) == words
    # The static cache's own walk raises the same words; the link and the tree are left as they were.
    with pytest.raises(ValueError) as raised:
        geography(root, tmp_path / "digests")
    assert str(raised.value) == words
    assert link.is_symlink() and os.readlink(link) == str(root / "landuse_30s")


def test_link_to_the_root_is_refused(tmp_path):
    root = _tree(tmp_path / "WPS_GEOG")
    os.symlink(root, root / "topo_30s" / "back")
    assert f"{root / 'topo_30s' / 'back'} links to {root}," in geography_cycle_refusal(root)


def test_tree_without_cycles_is_unaffected(tmp_path):
    root = _tree(tmp_path / "WPS_GEOG")
    elsewhere = tmp_path / "shared" / "modis"
    elsewhere.mkdir(parents=True)
    (elsewhere / "index").write_text("type=categorical\n")
    os.symlink(elsewhere, root / "modis_landuse_20class_30s")   # a dataset link out of the tree is still geography
    assert geography_cycle_refusal(root) is None
    manifest = geography(root, tmp_path / "digests")
    expected = []
    for name in ("landuse_30s/00001-01200.00001-01200", "landuse_30s/index", "modis_landuse_20class_30s/index",
                 "topo_30s/index"):
        data = (root / name).read_bytes()
        expected.append(dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    assert manifest["files"] == expected
    assert manifest["sha256"] == hashlib.sha256(static_cache._json(expected)).hexdigest()


def test_missing_root_is_left_to_the_stage(tmp_path):
    assert geography_cycle_refusal(tmp_path / "absent") is None
    assert door_geography_cycle_refusal(tmp_path / "absent") is None


def test_every_door_that_builds_a_static_reads_it_first():
    src = Path(static_cache.__file__).parent
    for name, before in (("regional_door.py", "result = _RUNNERS[name](args, value, status)"),
                         ("global_door.py", "from .global_ensemble import run_ensemble"),
                         ("add_nest_door.py", "note_live_nest(forecast_dir, {\"event\": \"started\""),
                         ("mesh_point.py", "out_dir.mkdir(parents=True, exist_ok=True)\n    logs = out_dir")):
        text = (src / name).read_text(encoding="utf-8")
        assert "geography_cycle_refusal" in text, name
        assert text.index("geography_cycle_refusal(") < text.index(before), name
