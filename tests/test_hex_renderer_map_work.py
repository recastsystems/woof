"""The renderer behind `woof hex render` has WOOF's map work.

THE BREAKAGE THIS PREVENTS (1.2.10, a real 3 km case): the hex forecast's maps are drawn by the renderer of the hex
helper archive, and that program was without the map fixes the release notes listed. Every test of those fixes ran
WOOF's other renderer and passed. Since 1.2.12 the renderer is hex 0.8's own, whose source has WOOF's last patch (arrows
with room); the pins in woof/hex/data/engine-bridges.json name what the program says it has.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "woof/hex/data/engine-bridges.json").read_text(encoding="utf-8"))["source_prebuilts"]["files"]
MAP_WORK = {"height-lines", "label-decimal", "contours-end-at-frame", "barbs-by-cells-shown", "quivers",
            "curved-quivers"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_pinned_renderer_names_the_map_work():
    built = PINS["rw_wrfbatch"]["provenance"]
    assert set(built["maps"][1:]) >= MAP_WORK


def test_the_renderer_and_its_companions_are_one_build():
    built = PINS["rw_wrfbatch"]["provenance"]
    for key, name in (("ensemble_renderer", "rw_ensbatch"), ("points_renderer", "rw_hex_points"),
                      ("click_soundings", "rw_soundings"), ("tile_packer", "rw_wxtiles"),
                      ("section_columns", "rw_mpas_columns"), ("hex_path", "rw_hexpath")):
        assert (built[key]["sha256"], built[key]["bytes"]) == (PINS[name]["sha256"], PINS[name]["bytes"]), name
        assert re.fullmatch(r"[0-9a-f]{64}", PINS[name]["sha256"]), name


def test_the_installed_hex_renderer_says_it_has_the_map_work():
    from woof.hex import engines
    path, where = engines.locate(engines.RENDERER)
    if path is None or not Path(path).is_file() or where == "woof's bridge directories":
        pytest.skip(f"no hex helper programs here (rw_wrfbatch: {where})")
    done = subprocess.run([str(path), "--maps-abi"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, f"{path} does not know --maps-abi: it was built without WOOF's map work"
    assert done.stdout.strip().split("\t") == PINS["rw_wrfbatch"]["provenance"]["maps"]
    assert sha(Path(path)) == PINS["rw_wrfbatch"]["sha256"]
