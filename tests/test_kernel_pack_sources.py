"""Every kernel image the wheels ship is one this tree can still ask for (tools/kernel_pack_sources.py)."""
from __future__ import annotations

import json

import pytest

from conftest import requires_cupy

# CuPy must import (its compiler door is replaced by a recorder); no device is opened, so the CPU legs run this file.
pytestmark = requires_cupy


@pytest.fixture(scope="module")
def tool():
    from tools import kernel_pack_sources
    return kernel_pack_sources


def test_every_shipped_kernel_row_is_composed_by_this_tree(tool):
    """THE BREAKAGE (3.0.17 and 3.0.18, counted 19 Dec 2026): 522 shipped rows matched no module source, so UDM, RCON,
    ISHMAEL, Deng, GRIMS and several Noah forms had images in the wheel and compiled at every first run.  A kernel edit
    that moves a shipped source rebuilds or drops its rows in the same change:

        python tools/kernel_pack_sources.py --prune    # drop them
        python tools/kernel_pack_sources.py --write    # after a rebuild: name each new source's call
    """
    packs = tool.shipped_packs()
    assert {path.name.split("-")[0] for path in packs} >= {"compiler", "firstrun", "gfdleta", "mskf", "kernel"}
    stale, changed = tool.stale_rows()
    assert set(stale) == set(packs)
    assert not changed and not any(stale.values()), "\n".join([*changed, *tool.describe(stale)])


def test_a_pack_that_no_recording_asks_for_keeps_its_proofs(tool, tmp_path, monkeypatch):
    """THE BREAKAGE (3.0.20): MSKF without aerosol has a pack of its own.  ``--write`` tried a ledger call only when some
    recorded first run carried its defines, so those sources lost their proof and ``--prune`` would have dropped their
    rows."""
    pack = next(path for path in tool.shipped_packs() if path.name.startswith("mskf-"))
    held = {row["source_sha256"] for row in tool.read_rows(pack)[1]}
    before = json.loads(tool.LEDGER.read_text(encoding="utf-8"))["sources"]
    assert held <= set(before) and any(len(before[source]["call"]) > 2 for source in held)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"schema": tool.SCHEMA, "sources": {source: before[source] for source in held}}))
    monkeypatch.setattr(tool, "LEDGER", ledger)
    monkeypatch.setattr(tool, "shipped_packs", lambda: [pack])
    monkeypatch.setattr(tool, "MODES", {mode: tool.MODES[mode] for mode in {before[source]["mode"] for source in held}})
    assert tool.write_ledger([])["without_a_call"] == []
    assert json.loads(ledger.read_text(encoding="utf-8"))["sources"] == {source: before[source] for source in held}


def test_a_row_whose_source_moved_is_named(tool, monkeypatch):
    """The same check on a ledger whose call composes another source: the rows of that source are reported, no others."""
    ledger = json.loads(tool.LEDGER.read_text(encoding="utf-8"))
    source, proof = next((key, value) for key, value in ledger["sources"].items() if value["call"] == ["module", "mynn_pbl"])
    other = next(value for value in ledger["sources"].values() if value["call"] == ["module", "mynn_surface"])
    ledger["sources"] = {source: {**proof, "call": other["call"]}}
    good, changed = tool.proven(ledger)
    assert good == set() and len(changed) == 1 and source[:12] in changed[0]
    pack = next(path for path in tool.shipped_packs()
                if any(row["source_sha256"] == source for row in tool.read_rows(path)[1]))
    monkeypatch.setattr(tool, "proven", lambda _ledger: (
        {row["source_sha256"] for row in tool.read_rows(pack)[1]} - {source}, []))
    monkeypatch.setattr(tool, "shipped_packs", lambda: [pack])
    stale, _ = tool.stale_rows(ledger)
    assert {row["source_sha256"] for row in stale[pack]} == {source}


def test_every_shipped_row_s_image_is_in_a_pack_loaded_beside_it(tool):
    """THE BREAKAGE (19 Dec 2026, caught before a release): dropping 506 stale rows of the 13.4.92 compiler pack took the
    only copy of the images 12 live rows of its first-run pack name by digest (YSU and the joined acoustic step), and
    those kernels would have compiled at every first run."""
    unheld = tool.unheld_rows({path: tool.read_rows(path)[1] for path in tool.shipped_packs()})
    assert {path.name: len(rows) for path, rows in unheld.items() if rows} == {}


def test_dropping_a_row_hands_its_image_to_the_row_that_names_it(tool, tmp_path, monkeypatch):
    """A first-run row that names a compiler-pack row's image keeps it when that row is dropped."""
    from woof.kernel_pack import SHARED_IMAGE, _IMAGE_FIELDS, alone, image, write
    source = next(path for path in tool.shipped_packs() if path.name.startswith("compiler-"))
    identity, rows = tool.read_rows(source)
    holder = alone(rows[0])
    stays = alone(next(row for row in rows if row["source_sha256"] != holder["source_sha256"]
                       and row["cubin_sha256"] != holder["cubin_sha256"]))
    shared = {key: value for key, value in holder.items() if key not in _IMAGE_FIELDS}
    shared.update(source_sha256="f" * 64, **{SHARED_IMAGE: True})
    compiler, firstrun = tmp_path / "compiler-x.json.xz", tmp_path / "firstrun-x.json.xz"
    write(compiler, identity, [holder, stays], grouped=True)
    write(firstrun, identity, [shared], grouped=True)
    packs = [compiler, firstrun]
    assert not any(tool.unheld_rows({path: tool.read_rows(path)[1] for path in packs}).values())
    write(compiler, identity, [stays], grouped=True)
    assert len(tool.unheld_rows({path: tool.read_rows(path)[1] for path in packs})[firstrun]) == 1
    write(compiler, identity, [holder, stays], grouped=True)
    assert tool.prune({compiler: [holder], firstrun: []}) == {compiler: 1, firstrun: 0}
    assert len(tool.read_rows(compiler)[1]) == 1
    row, = tool.read_rows(firstrun)[1]
    assert SHARED_IMAGE not in row and tool.digest(image(row)) == row["cubin_sha256"] == holder["cubin_sha256"]


def test_a_whole_pack_with_a_row_without_its_image_is_not_pinned(tool, tmp_path, monkeypatch):
    """The whole 13.4.92 pack of 3.0.18 names 18 images that only dropped compiler-pack rows held: pinned for a release
    beside the pruned compiler pack, those kernels would compile at every first run."""
    from woof.kernel_pack import SHARED_IMAGE, _IMAGE_FIELDS, read, write
    from tools import build_kernel_image_bundles as bundles
    source = next(path for path in tool.shipped_packs() if path.name.startswith("compiler-"))
    identity, rows = tool.read_rows(source)
    shared = {key: value for key, value in rows[0].items() if key not in _IMAGE_FIELDS} | {SHARED_IMAGE: True}
    whole, pins = tmp_path / "full.json.xz", tmp_path / "pins.json"
    monkeypatch.setattr("sys.argv", ["x", str(whole), "--out", str(tmp_path / "out"), "--pins", str(pins)])
    write(whole, identity, [shared], grouped=True)
    bundles.main()
    assert pins.is_file() and len(read(next((tmp_path / "out").iterdir()), identity)) == 1
    pins.unlink()
    write(whole, identity, [{**shared, "cubin_sha256": "0" * 64}], grouped=True)
    with pytest.raises(SystemExit, match="1 rows name an image"):
        bundles.main()
    assert not pins.exists()
