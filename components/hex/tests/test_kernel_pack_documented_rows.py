"""Every forecast row the README and the manual name gets every module it asks for from the kernel pack.

THE BREAKAGE (woof hex 0.6.2, a fresh install running the README's ``woof hex global --row global-120km``): 117
modules loaded from kernel-packs-v0.6.2 and six shape-specialised x1.40962 dycore modules compiled on the card on
first use (``reason: module_missing``, 6.2 s). The pack builder's census had no shape module at all: they are named
by a specialised source no generic declaration carries, and the recipe merge drops them as one mesh's.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from woof.hex import assets
from woof.hex.cuda_backend import aot_build
from woof.hex.cuda_shape import specialize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "../../woof/hex/data"


def _census():
    return json.loads((DATA / aot_build.SHAPE_CENSUS).read_text(encoding="utf-8"))


def _documented_global_rows():
    rows = {row["id"]: row for row in json.loads((DATA / "global-runs.v1.json").read_text())["rows"]}
    texts = [ROOT / "README.md", ROOT.parent / "README.md", *sorted((ROOT / "docs/manual").glob("*.md"))]
    named = set()
    for path in texts:
        if path.is_file():
            named |= set(re.findall(r"--row[ =]([A-Za-z0-9_.-]+)", path.read_text(encoding="utf-8")))
    return {name: rows[name] for name in named if name in rows}


def test_every_documented_global_row_has_its_shape_census():
    documented = _documented_global_rows()
    assert "global-120km" in documented
    census = {row["row"] for row in _census()["rows"]}
    missing = sorted(set(documented) - census)
    assert not missing, f"documented rows with no entry in data/{aot_build.SHAPE_CENSUS}: {missing}"


def test_each_census_entry_agrees_with_its_mesh_and_levels():
    from woof.hex.vertical_spec import VerticalSpec

    table = json.loads((DATA / "global-runs.v1.json").read_text())
    rows = {row["id"]: row for row in table["rows"]}
    for entry in _census()["rows"]:
        row = rows[entry["row"]]
        assert entry["mesh"] == row["mesh"]
        levels = VerticalSpec.from_file(DATA / row.get("vertical_spec", table["vertical_spec"])).n_vert_levels
        assert entry["levels"] == levels
        cells = table["meshes"][row["mesh"]]["cells"]
        expected = {"nlev": levels, "ncells": cells, "nedges": 3 * (cells - 2), "nvertices": 2 * (cells - 2),
                    "vertex_degree": 3, "max_edges": entry["max_edges"], "max_edges2": entry["max_edges"],
                    "width": entry["max_edges"]}
        for request in entry["requests"]:
            for name, value in request["dimensions"]:
                if name in expected:
                    assert value == expected[name], (entry["row"], request["kernel"], name)


@pytest.mark.parametrize("mode", ["strict", "fast"])
def test_the_pack_builder_compiles_every_documented_shape_module(mode):
    declared = {(row["module_key"], row["source_sha256"])
                for row in aot_build.inventory(numerics=mode, catalogs=False)}
    import importlib

    lacking = []
    for entry in _census()["rows"]:
        for request in entry["requests"]:
            generic = importlib.import_module(request["module"])._CUDA_SOURCE
            source, suffix = specialize(generic, request["kernel"],
                                        tuple((name, value) for name, value in request["dimensions"]))
            key = (request["module"] + suffix, aot_build.source_hash(source))
            if key not in declared:
                lacking.append((entry["row"], key[0]))
    assert not lacking, f"the pack builder's inventory lacks: {lacking}"


@pytest.mark.parametrize("name", ["kernel-pack-cuda12.json", "kernel-pack-cuda13.0.json", "kernel-pack-cuda13.2.json",
                                  "kernel-pack-cuda13.4.59.json", "kernel-pack-cuda13.4.json", "kernel-pack-cuda13.json"])
def test_the_shipped_pack_holds_every_documented_shape_module(name):
    pin = assets.load_pins()["assets"][name]
    path = assets.checkout_asset(name) or assets.asset_path(name, pin)
    if not path.is_file():
        pytest.skip("optional release-asset check needs staged or private checkout packs")
    assets.verify(path, pin)
    held = {entry["arguments"].get("module_key") for entry in json.loads(path.read_text())["entries"]}
    wanted = {row["module_key"] for row in aot_build.shape_inventory("fast")}
    assert not wanted - held, sorted(wanted - held)
