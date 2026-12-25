"""The wheel bundles the three engine bridges no released woof carries.

THE BREAKAGE THIS PREVENTS (release readiness B5, 2026-10-14): the init door
needs rw_mpas_geometry speaking hex-vertical-v1 and the stream I/O needs
rw_mpas_stream.  The frozen 2.9.0 engine bundle carries a geometry bridge
without hex-vertical-v1 and no stream bridge, so a clean install refused the
init door ("lacks hex-vertical-v1") and every native stream read and write
("rw_mpas_stream not found").  The wheel now carries both, pinned by SHA-256
(src/hexcore/data/engine-bridges.json), and the engines ladder reads the
wheel's own woof/hex/libexec before woof's bridge directories.  rw_mpas_static
joined them (2026-10-15): 2.9.0's static builder gives a
generated grid a static declaring binary64 coordinates it does not hold, and
the point door could not build a regional mesh.  These checks need no network,
compiler or device.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

import site_support

from woof.hex import engines
from woof.hex.engines import GEOMETRY, EngineRefusal, locate, resolve

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "../../woof/hex/data/engine-bridges.json"


def _renderer_row(directory, binary, **extra):
    """A complete rw_wrfbatch receipt in setup.py's current contract.

    tools/build_s2s_diagnostics.sh is the renderer recipe since the S2S diagnostics
    lane: it builds rw_wrfbatch, its rw_ensbatch sibling and the rw_s2s reducer
    together, and setup.py checks all three by SHA-256 with the reducer's sources.
    """
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sibling = directory / "rw_ensbatch"
    sibling.write_bytes(b"ensemble renderer build")
    reducer = directory / "rw_s2s"
    reducer.write_bytes(b"native reducer build")
    points = directory / "rw_hex_points"
    points.write_bytes(b"sounding renderer build")
    soundings = directory / "rw_soundings"
    soundings.write_bytes(b"column-store writer build")
    columns = directory / "rw_mpas_columns"
    columns.write_bytes(b"column companion build")
    hexpath = directory / "rw_hexpath"
    hexpath.write_bytes(b"hex path walker build")
    row = {"sha256": sha(binary), "recipe_sha256": sha(ROOT / "tools/build_s2s_diagnostics.sh"),
           "patches": {"renderer.patch": sha(ROOT / "engine-patches/renderer.patch")},
           "ensemble_renderer": {"sha256": sha(sibling)},
           "points_renderer": {"sha256": sha(points)},
           "click_soundings": {"sha256": sha(soundings)},
           "section_columns": {"sha256": sha(columns)},
           "hex_path": {"sha256": sha(hexpath)},
           "diagnostics": {"rw_s2s_sha256": sha(reducer),
                           "reducer_lock_sha256": sha(ROOT / "tools/rustwx/Cargo.lock"),
                           "reducer_sources": {str(p.relative_to(ROOT)): sha(p) for p in
                                               sorted((ROOT / "tools/rustwx/crates/rw-s2s").rglob("*.rs"))},
                           "renderer_source_sha256": sha(ROOT / "tools/s2s_renderer/s2s_diagnostics.rs")}}
    row.update(extra)
    return row


@pytest.fixture(scope="module")
def hexsetup():
    setuptools = site_support.setuptools_or_skip("loading setup.py's bridge bundling")

    original = setuptools.setup
    setuptools.setup = lambda *args, **kwargs: None
    try:
        spec = importlib.util.spec_from_file_location("_hex_setup_bridges_under_test", ROOT / "setup.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        setuptools.setup = original
    return module


def test_the_pins_name_both_bridges_their_source_and_where_the_release_fetches_them(hexsetup):
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    assert pins["schema"] == "gpuwm-hex.engine-bridges/v1"
    assert re.fullmatch(r"[0-9a-f]{40}", pins["gpuwm_source_rev"])
    assert set(pins["bridges"]) == {name.removesuffix(".exe") for name in hexsetup.ENGINE_BRIDGES}
    for name, row in pins["bridges"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), name
        assert re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]), name
        # rw_igra2 is crate rw-obs (its bin file is igra2.rs); every other bridge is an rw-mpas bin, a file or
        # (rw_mpas_static since gpuwm 2.9.7) a bin directory whose entry point is main.rs.
        assert row["source"] in (("tools/rustwx/crates/rw-obs/src/bin/igra2.rs",) if name == "rw_igra2"
                                 else (f"tools/rustwx/crates/rw-mpas/src/bin/{name}.rs",
                                       f"tools/rustwx/crates/rw-mpas/src/bin/{name}/main.rs")), name
    assert "hex-vertical-v1" in pins["bridges"]["rw_mpas_geometry"]["protocols"]
    assert "netcdf4" in pins["bridges"]["rw_mpas_stream"]["formats"]
    assert "binary64" in pins["bridges"]["rw_mpas_static"]["holds"]
    # The case-9 port lives in the library; its four sources are pinned beside the bin file.
    assert "case 9" in pins["bridges"]["rw_mpas_lbc"]["holds"]
    assert len(pins["bridges"]["rw_mpas_lbc"]["port_sources"]) == 4
    assert set(pins["release_assets"]) == {"repository", "tag"}
    assert (ROOT / pins["recipe"]).is_file()
    assert (ROOT / "tools/build_netcdf4_static.sh").is_file()
    assert pins["retire_when"]


def _pinned_root(tmp_path: Path, files: dict[str, bytes]) -> Path:
    root = tmp_path / "tree"
    (root / "src/hexcore/data").mkdir(parents=True)
    pins = {"bridges": {name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in files.items()}}
    (root / "src/hexcore/data/engine-bridges.json").write_text(json.dumps(pins))
    return root


def test_prebuilt_bridges_are_bundled_only_with_their_pinned_bytes(hexsetup, tmp_path, monkeypatch):
    files = {"rw_mpas_geometry": b"\x7fELF geometry", "rw_mpas_stream": b"\x7fELF stream"}
    root = _pinned_root(tmp_path, files)
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    for name, data in files.items():
        (prebuilt / name).write_bytes(data)
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(prebuilt))
    assert sorted(path.name for path in hexsetup.engine_bridges(root)) == sorted(files)
    (prebuilt / "rw_mpas_stream").write_bytes(b"\x7fELF another build")
    with pytest.raises(SystemExit, match="is not the pinned"):
        hexsetup.engine_bridges(root)
    (prebuilt / "rw_mpas_stream").unlink()
    with pytest.raises(SystemExit, match="has no rw_mpas_stream"):
        hexsetup.engine_bridges(root)



@pytest.mark.parametrize("name,marker", [
    ("rw_mpas_stream", "ordered_metadata"),
    ("rw_mpas_stream", "codec-deflate-fast"),
    ("rw_mpas_static", "--preserve-lake-mask"),
])
def test_hash_matched_old_bridge_cannot_satisfy_required_capability(hexsetup, tmp_path, monkeypatch, name, marker):
    # Old release assets matched their own hashes but stopped forecasts on
    # ordered metadata or stopped TC member preparation on the lake mask; an rw_mpas_stream without the
    # deflate-fast codec stopped an MPAS-route --history-codec deflate-fast run at its first history write.
    required = json.loads(PINS.read_text())["bridges"][name]["required_markers"]
    assert marker in required
    # every other required marker present, so the refusal is this one's
    data = b"\x7fELF bridge without the required capability " + b" ".join(
        other.encode("ascii") for other in required if other != marker)
    root = _pinned_root(tmp_path, {name: data})
    pins_path = root / "src/hexcore/data/engine-bridges.json"
    pins = json.loads(pins_path.read_text())
    pins["bridges"][name]["required_markers"] = required
    pins_path.write_text(json.dumps(pins))
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    (prebuilt / name).write_bytes(data)
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(prebuilt))
    with pytest.raises(SystemExit, match=f"missing required bridge capability {re.escape(marker)}"):
        hexsetup.engine_bridges(root)


def test_without_a_pinned_directory_or_a_carrying_engine_nothing_is_bundled_and_it_says_so(
        hexsetup, tmp_path, monkeypatch, capsys):
    root = _pinned_root(tmp_path, {"rw_mpas_geometry": b"g", "rw_mpas_stream": b"s", "rw_mpas_static": b"t"})
    monkeypatch.delenv("WOOF_HEX_ENGINE_BRIDGES", raising=False)
    monkeypatch.setattr(hexsetup, "engine_source", lambda: None)
    assert hexsetup.engine_bridges(root) == []
    assert "NOT BUNDLED" in capsys.readouterr().err


def _released_root(tmp_path: Path, files: dict[str, bytes]) -> Path:
    root = _pinned_root(tmp_path, files)
    pins_path = root / "src/hexcore/data/engine-bridges.json"
    pins = json.loads(pins_path.read_text())
    pins["release_assets"] = {"repository": "example/hex", "tag": "engine-bridges-test"}
    pins_path.write_text(json.dumps(pins))
    return root


def _serve(hexsetup, monkeypatch, files: dict[str, bytes], asked: list[str]):
    import io
    import urllib.request

    def opening(url, timeout=None):
        asked.append(url)
        return io.BytesIO(files[url.rsplit("/", 1)[1]])
    monkeypatch.setattr(urllib.request, "urlopen", opening)
    monkeypatch.setattr(hexsetup.sys, "platform", "linux")
    monkeypatch.setattr(hexsetup.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("WOOF_HEX_ENGINE_BRIDGES", raising=False)
    monkeypatch.setattr(hexsetup, "engine_source", lambda: None)


def test_a_source_build_with_no_bridges_named_fetches_the_pinned_release_bytes(hexsetup, tmp_path, monkeypatch):
    # hex 0.6.0 candidate: pip install of the source on a box bundled none of the nine bridges, so a door --init
    # run could not make its forecast from that wheel alone. The build now fetches them as publish.yml does.
    files = {"rw_mpas_geometry": b"\x7fELF geometry", "rw_igra2": b"\x7fELF igra2"}
    root = _released_root(tmp_path, files)
    asked = []
    _serve(hexsetup, monkeypatch, files, asked)
    bundled = hexsetup.engine_bridges(root)
    assert sorted(path.name for path in bundled) == sorted(files)
    assert all(path.read_bytes() == files[path.name] for path in bundled)
    assert asked == [f"https://github.com/example/hex/releases/download/engine-bridges-test/{name}"
                     for name in sorted(files)]
    assert {path for path in hexsetup.bundled_engine_bridges(root) if path.is_file()} == set(bundled)


def test_a_fetched_bridge_whose_bytes_are_not_pinned_stops_the_build(hexsetup, tmp_path, monkeypatch):
    files = {"rw_mpas_geometry": b"\x7fELF geometry"}
    root = _released_root(tmp_path, files)
    _serve(hexsetup, monkeypatch, {"rw_mpas_geometry": b"\x7fELF another build"}, [])
    with pytest.raises(SystemExit, match="is not the pinned"):
        hexsetup.engine_bridges(root)


def test_with_no_network_a_source_build_says_not_bundled(hexsetup, tmp_path, monkeypatch, capsys):
    import urllib.error
    import urllib.request

    root = _released_root(tmp_path, {"rw_mpas_geometry": b"g"})
    _serve(hexsetup, monkeypatch, {}, [])

    def offline(url, timeout=None):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert hexsetup.engine_bridges(root) == []
    assert "NOT BUNDLED" in capsys.readouterr().err


def test_source_build_cannot_bundle_a_bridge_from_another_revision(hexsetup, tmp_path, monkeypatch):
    files = {name: ("pinned " + name).encode() for name in hexsetup.ENGINE_BRIDGES}
    root = _pinned_root(tmp_path, files)
    engine = tmp_path / "engine"
    workspace = engine / "tools/rustwx"
    sources = workspace / "crates/rw-mpas"
    (sources / "src/bin").mkdir(parents=True)
    for name in hexsetup.ENGINE_BRIDGES:
        (sources / "src/bin" / (name + ".rs")).write_bytes(b"hex-vertical-v1")
    (sources / "src/static_builder.rs").write_bytes(hexsetup.STATIC_BUILDER_MARK)
    (sources / "src/init").mkdir()
    (sources / "src/init/metfile.rs").write_bytes(hexsetup.LBC_CASE9_MARK)
    (workspace / "crates/rw-obs/src/bin").mkdir(parents=True)
    (workspace / "crates/rw-obs/src/bin/igra2.rs").write_bytes(b"source")
    output = workspace / "target/release"
    output.mkdir(parents=True)
    for name, data in files.items():
        (output / name).write_bytes(data)
    monkeypatch.delenv("WOOF_HEX_ENGINE_BRIDGES", raising=False)
    # Cargo emits into the lane scratch override, not workspace/target.
    external = tmp_path / "scratch-target"
    (external / "release").mkdir(parents=True)
    for path in output.iterdir():
        path.rename(external / "release" / path.name)
    output = external / "release"
    monkeypatch.setenv("CARGO_TARGET_DIR", str(external))
    monkeypatch.setattr(hexsetup, "engine_source", lambda: engine)
    monkeypatch.setattr(hexsetup.subprocess, "run", lambda *a, **k: type("Built", (), {"returncode": 0})())
    assert {path.name for path in hexsetup.engine_bridges(root)} == set(files)
    (output / "rw_mpas_stream").write_bytes(b"a successful build from another revision")
    with pytest.raises(SystemExit, match="is not the pinned"):
        hexsetup.engine_bridges(root)


def test_the_wheel_tag_counts_the_bundled_bridges(hexsetup, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(tmp_path))
    names = {path.name for path in hexsetup.bundled_helpers(ROOT)}
    assert set(hexsetup.ENGINE_BRIDGES) <= names
    assert "rw_wrfbatch" in names


def test_s2s_renderer_prebuilt_rejects_stale_source_or_corrupt_bytes(hexsetup, tmp_path, monkeypatch):
    directory = tmp_path / "bridges"
    directory.mkdir()
    binary = directory / "rw_wrfbatch"
    binary.write_bytes(b"renderer build")
    row = _renderer_row(directory, binary)
    receipt = directory / "provenance.json"
    receipt.write_text(json.dumps({"bridges": {"rw_wrfbatch": row}}))
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(directory))
    assert hexsetup.s2s_renderer_bridge(ROOT) == binary
    binary.write_bytes(b"corrupt build")
    with pytest.raises(SystemExit, match="hash mismatch"):
        hexsetup.s2s_renderer_bridge(ROOT)
    row["patches"] = {}
    receipt.write_text(json.dumps({"bridges": {"rw_wrfbatch": row}}))
    with pytest.raises(SystemExit, match="current S2S fixes"):
        hexsetup.s2s_renderer_bridge(ROOT)


def test_the_renderer_prebuilt_must_carry_its_rw_soundings(hexsetup, tmp_path, monkeypatch):
    """hex 0.6.2 and the 0.7.0 candidate shipped no rw_soundings: a stock pip install rendered every map and
    `woof hex render` exited 1 on the column store. The pinned directory must hold the renderer receipt's own."""
    binary = tmp_path / "rw_wrfbatch"
    binary.write_bytes(b"renderer build")
    row = _renderer_row(tmp_path, binary)
    (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_wrfbatch": row}}))
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(tmp_path))
    assert hexsetup.s2s_renderer_bridge(ROOT) == binary
    (tmp_path / "rw_soundings").write_bytes(b"another build")
    with pytest.raises(SystemExit, match="rw_soundings prebuilt"):
        hexsetup.s2s_renderer_bridge(ROOT)
    (tmp_path / "rw_soundings").unlink()
    with pytest.raises(SystemExit, match="rw_soundings prebuilt"):
        hexsetup.s2s_renderer_bridge(ROOT)
    assert "rw_soundings" in {path.name for path in hexsetup.bundled_helpers(ROOT)}


def test_chemistry_converter_prebuilt_matches_source_and_binary(hexsetup, tmp_path, monkeypatch):
    binary = tmp_path / "rw_mpas_convert"
    binary.write_bytes(b"chemistry converter")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    # What the recipe writes. THE BREAKAGE (public CI on 0.6.2, both Pythons): this row was behind the recipe's, and a run
    # whose interpreter had no setuptools skipped the whole file and never saw it.
    keepplan = tmp_path / "rw_mpas_keepplan"
    keepplan.write_bytes(b"store start-up")
    levels = tmp_path / "rw_mpas_levels"
    levels.write_bytes(b"native levels")
    row = {"sha256": sha(binary),
           "patch_sha256": sha(ROOT / "engine-patches/converter.patch"),
           "recipe_sha256": sha(ROOT / "tools/build_chemistry_converter.sh"),
           "keepplan_sha256": sha(keepplan), "levels_sha256": sha(levels)}
    receipt = tmp_path / "provenance.json"
    receipt.write_text(json.dumps({"chemistry_converter": row}))
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(tmp_path))
    assert hexsetup.chemistry_converter_bridge(ROOT) == binary
    binary.write_bytes(b"old converter")
    with pytest.raises(SystemExit, match="converter.patch"):
        hexsetup.chemistry_converter_bridge(ROOT)
    binary.write_bytes(b"chemistry converter")
    for field in ("patch_sha256", "recipe_sha256"):
        stale = dict(row, **{field: "0" * 64})
        receipt.write_text(json.dumps({"chemistry_converter": stale}))
        with pytest.raises(SystemExit, match="converter.patch"):
            hexsetup.chemistry_converter_bridge(ROOT)


def test_the_prebuilts_must_carry_the_globe_lines_four_programs(hexsetup, tmp_path, monkeypatch):
    """hex 0.7.0 candidate: the bridges predated the globe line, so from a wheel rw_mpas_levels, rw_mpas_columns and
    rw_hexpath were found only by hand (env or beside rw_wxtiles) and rw_mpas_keepplan never rode the wheel (each
    store planned in Python). Each must now sit in the pinned directory with its receipt's own bytes, or the build
    stops naming it."""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(tmp_path))
    binary = tmp_path / "rw_wrfbatch"
    binary.write_bytes(b"renderer build")
    (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_wrfbatch": _renderer_row(tmp_path, binary)}}))
    assert hexsetup.s2s_renderer_bridge(ROOT) == binary
    for program in ("rw_mpas_columns", "rw_hexpath"):
        good = (tmp_path / program).read_bytes()
        (tmp_path / program).write_bytes(b"another build")
        with pytest.raises(SystemExit, match=f"{program} prebuilt"):
            hexsetup.s2s_renderer_bridge(ROOT)
        (tmp_path / program).unlink()
        with pytest.raises(SystemExit, match=f"{program} prebuilt"):
            hexsetup.s2s_renderer_bridge(ROOT)
        (tmp_path / program).write_bytes(good)
    converter = tmp_path / "rw_mpas_convert"
    converter.write_bytes(b"converter build")
    for program in ("rw_mpas_keepplan", "rw_mpas_levels"):
        (tmp_path / program).write_bytes(program.encode())
    record = {"sha256": sha(converter),
              "patch_sha256": sha(ROOT / "engine-patches/converter.patch"),
              "recipe_sha256": sha(ROOT / "tools/build_chemistry_converter.sh"),
              "keepplan_sha256": sha(tmp_path / "rw_mpas_keepplan"), "levels_sha256": sha(tmp_path / "rw_mpas_levels")}
    receipt = {"bridges": {"rw_wrfbatch": _renderer_row(tmp_path, binary), "rw_mpas_convert": record}}
    (tmp_path / "provenance.json").write_text(json.dumps(receipt))
    assert hexsetup.chemistry_converter_bridge(ROOT) == converter
    # Built from another patch: 0.7.6 to 0.7.15 each repaired a map in the converter (level winds, snow depth, infrared).
    (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_mpas_convert": dict(record, patch_sha256="0" * 64)}}))
    with pytest.raises(SystemExit, match="converter.patch"):
        hexsetup.chemistry_converter_bridge(ROOT)
    (tmp_path / "provenance.json").write_text(json.dumps(receipt))
    for program in ("rw_mpas_keepplan", "rw_mpas_levels"):
        (tmp_path / program).write_bytes(b"another build")
        with pytest.raises(SystemExit, match=f"{program} prebuilt"):
            hexsetup.chemistry_converter_bridge(ROOT)
        (tmp_path / program).write_bytes(program.encode())
    names = {path.name for path in hexsetup.bundled_helpers(ROOT)}
    assert {"rw_mpas_columns", "rw_hexpath", "rw_mpas_keepplan", "rw_mpas_levels"} <= names


def test_the_bridge_build_takes_the_globe_programs_from_their_own_recipes():
    """The bare bridge source (gpuwm 5bf7ed8ca24) has no rw-columns or rw-hexpath crate and no rw_mpas_levels, so a
    bridge build that compiled them there stopped in the image (the sections branch's first recipe). They come from
    the renderer recipe's patched source and from beside the converter, and are checked and summed with the rest."""
    script = (ROOT / "tools/build_engine_bridges.sh").read_text(encoding="utf-8")
    assert "-p rw-columns" not in script and "-p rw-hexpath" not in script
    for program in ("rw_mpas_columns", "rw_hexpath"):
        assert f"cp /out/renderer/{program} /out/{program}" in script
    assert "cp /out/converter-build/rw_mpas_levels /out/rw_mpas_levels" in script
    assert "cp /out/converter-build/rw_mpas_keepplan /out/rw_mpas_keepplan" in script
    for line in (l for l in script.splitlines() if l.startswith(("for b in ${BRIDGES} ${OBS_BRIDGES}", "cd /out && sha256sum"))):
        assert "rw_mpas_columns rw_hexpath" in line and "${KEEPPLAN}" in line, line
    assert "--bin rw_mpas_columns --bin rw_hexpath" in (ROOT / "tools/build_s2s_diagnostics.sh").read_text(encoding="utf-8")
    assert "--bin rw_mpas_levels" in (ROOT / "tools/build_chemistry_converter.sh").read_text(encoding="utf-8")
    # THE BREAKAGE THIS PREVENTS: the renderer's folder was renamed and the receipt still read from the old one, so the
    # build stopped after its last program.
    assert '(out / "renderer/provenance.json")' in script and "bash /hex/tree/tools/build_s2s_diagnostics.sh /build /out/renderer" in script


def test_pinned_chemistry_converter_provenance_is_the_trees():
    """The converter the publish build stages (engine-bridges.json, ``rw_mpas_convert``) was built from this tree's
    patch and recipe: the hashes setup.py demands of the staged prebuilt, so a pin left behind by a patch or recipe change
    fails here, before the publish build refuses it."""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    pins = json.loads((ROOT / "../../woof/hex/data/engine-bridges.json").read_text(encoding="utf-8"))
    rows = [row for row in _walk_rows(pins) if row.get("provenance", {}).get("schema")
            == "gpuwm-hex.chemistry-converter-build/v1"]
    assert rows, "engine-bridges.json pins no chemistry converter"
    for row in rows:
        record = row["provenance"]
        assert record["patch_sha256"] == sha(ROOT / "engine-patches/converter.patch")
        assert record["recipe_sha256"] == sha(ROOT / "tools/build_chemistry_converter.sh")
        assert record["sha256"] == row["sha256"]


def _walk_rows(node):
    if isinstance(node, dict):
        if "sha256" in node and isinstance(node.get("provenance"), dict):
            yield node
        for value in node.values():
            yield from _walk_rows(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_rows(value)


def test_a_renderer_of_another_recipe_or_patch_is_refused(hexsetup, tmp_path, monkeypatch):
    binary = tmp_path / "rw_wrfbatch"
    binary.write_bytes(b"renderer build")
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(tmp_path))

    def bridge(**changed):
        row = _renderer_row(tmp_path, binary, **changed)
        (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_wrfbatch": row}}))
        return hexsetup.s2s_renderer_bridge(ROOT)

    assert bridge() == binary
    for changed in ({"recipe_sha256": "0" * 64}, {"patches": {"renderer.patch": "0" * 64}}, {"patches": {}}):
        with pytest.raises(SystemExit, match="current S2S fixes"):
            bridge(**changed)
    with pytest.raises(SystemExit, match="hash mismatch"):
        bridge(sha256="0" * 64)


def test_s2s_renderer_is_reachable_from_the_wheel(tmp_path, monkeypatch):
    from woof.hex.engines import RENDERER
    binary = _executable(tmp_path / "woof/hex/libexec" / RENDERER.name)
    for name in (*RENDERER.env_names, RENDERER.gpuwm_env):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec, **_: binary)
    assert locate(RENDERER) == (binary, "this distribution's woof/hex/libexec")


@pytest.mark.skipif(os.name != "posix", reason="executable bits are a POSIX notion")
@pytest.mark.parametrize("spec", [engines.LEVELS, engines.COLUMNS, engines.HEXPATH, engines.STORE_WRITER,
                                  engines.STORE_MESH], ids=lambda spec: spec.name)
def test_the_globe_lines_programs_are_found_in_the_wheels_libexec(tmp_path, monkeypatch, spec):
    """hex 0.7.0 candidate: rw_mpas_levels, rw_mpas_columns and rw_hexpath were found only by hand (an environment
    variable, beside rw_wxtiles, PATH), so a wheel install refused a levels run. They ride the wheel now, and the
    ordinary ladder reads its libexec; an explicit setting still wins, the legacy variable included."""
    bundled = _executable(tmp_path / "woof/hex/libexec" / spec.name)
    staged = _executable(tmp_path / "elsewhere" / spec.name)
    for name in (*spec.env_names, spec.gpuwm_env):
        monkeypatch.delenv(name, raising=False)
    # (WOOF) locate() asks bundled_candidate(spec, fetch=False): WOOF fetches the hex helpers on first use, and a
    # stand-in without the keyword stopped on TypeError before the ladder was read
    monkeypatch.setattr(engines, "bundled_candidate", lambda s, **_: bundled if s is spec else tmp_path / "none")
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda s: ())
    assert locate(spec) == (bundled, "this distribution's woof/hex/libexec")
    monkeypatch.setenv(spec.env_names[-1], str(staged))
    assert resolve(spec) == staged


def _executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"#!/bin/sh\n")
    path.chmod(0o755)
    return path


@pytest.mark.skipif(os.name != "posix", reason="executable bits are a POSIX notion")
def test_the_ladder_reads_the_wheels_libexec_before_gpuwms_bridges(tmp_path, monkeypatch):
    bundled = _executable(tmp_path / "woof/hex/libexec" / GEOMETRY.name)
    staged = _executable(tmp_path / "bridges" / GEOMETRY.name)
    for name in (*GEOMETRY.env_names, GEOMETRY.gpuwm_env):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec, **_: bundled)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: (staged,))
    assert resolve(GEOMETRY) == bundled
    assert locate(GEOMETRY) == (bundled, "this distribution's woof/hex/libexec")
    # An explicit setting still wins, and a wheel without the file falls through to woof.
    monkeypatch.setenv(GEOMETRY.env_names[0], str(staged))
    assert resolve(GEOMETRY) == staged
    monkeypatch.delenv(GEOMETRY.env_names[0])
    bundled.unlink()
    assert resolve(GEOMETRY) == staged.resolve()


@pytest.mark.skipif(os.name != "posix", reason="executable bits are a POSIX notion")
def test_a_bundled_bridge_without_its_executable_bit_is_refused_by_name(tmp_path, monkeypatch):
    bundled = _executable(tmp_path / "libexec" / GEOMETRY.name)
    bundled.chmod(0o644)
    for name in (*GEOMETRY.env_names, GEOMETRY.gpuwm_env):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec, **_: bundled)
    with pytest.raises(EngineRefusal, match="not executable"):
        resolve(GEOMETRY)


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT.parent / ".git").exists(), reason="needs a git checkout")
def test_the_source_tracks_no_program_so_a_checkouts_ladder_is_unchanged():
    # Checkout runs (G0, the gates) resolve down the ladder: the source holds no program for the wheel's rung. A battery
    # that lays a wheel's programs in its tree to test them is not that breakage; a program committed here is.
    folder = engines.bundled_candidate(GEOMETRY).parent
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", str(folder)], capture_output=True, text=True, check=True)
    assert folder == ROOT / "../../woof/hex/libexec" and tracked.stdout.split() == []


def test_the_release_build_fetches_checks_and_requires_every_bridge():
    path = ROOT.parent / ".github/workflows/publish.yml"
    if not path.is_file():
        pytest.skip("an sdist carries no .github; the repository checkout does")
    workflow = path.read_text(encoding="utf-8")
    assert "WOOF_HEX_ENGINE_BRIDGES" in workflow and "engine-bridges.json" in workflow
    for name in ("rw_mpas_geometry", "rw_mpas_stream", "rw_mpas_static", "rw_mpas_rrfs_connectivity",
                 "rw_mpas_rrfs_damping", "rw_mpas_rrfs_deformation", "rw_mpas_lbc", "rw_igra2", "rw_soundings"):
        assert workflow.count(f"--require-libexec {name}") == 2, name
    script = (ROOT / "tools/build_manylinux_artifacts.sh").read_text(encoding="utf-8")
    assert "WOOF_HEX_ENGINE_BRIDGES" in script


def test_source_prebuilts_match_this_tree_so_publish_can_build():
    """publish.yml downloads rw_wrfbatch and rw_sfc_series by pin, with this provenance (source_prebuilts.breakage).

    setup.py refuses a prebuilt whose provenance differs from the tree (s2s_renderer_bridge,
    surface_series_bridge), so a pin that went stale after a recipe, patch or crate edit would stop the
    public build after the tag exists. This test stops it at the commit instead: re-pin from a fresh build.
    """
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    files = pins["source_prebuilts"]["files"]
    # setup.py s2s_renderer_bridge also requires rw_ensbatch, rw_s2s and rw_hex_points beside rw_wrfbatch, and ships
    # rw_wxtiles from beside it (`woof hex tiles`); publish.yml stages only what is pinned here, so a tile packer
    # left off this list never reached a wheel and every `woof hex tiles` on a pip install refused. rw_soundings
    # likewise: unpinned, no wheel carried it and every `woof hex render` on a pip install exited 1 (hex 0.7.0).
    # The globe line (hex 0.7.0): the column companion and the path walker beside the renderer, the store's start-up
    # and the native levels beside the converter; unpinned, none reached a wheel.
    assert set(files) == {"rw_wrfbatch", "rw_ensbatch", "rw_s2s", "rw_hex_points", "rw_soundings", "rw_wxtiles",
                          "rw_sfc_series", "rw_mpas_convert", "rw_mpas_columns", "rw_hexpath", "rw_mpas_keepplan",
                          "rw_mpas_levels", "rw_mpas_store", "rw_store_mesh", "rw_store_preview"}
    # setup.py chemistry_converter_bridge refuses a converter whose patch or recipe differs from the tree;
    # publish.yml cannot build it from the sparse engine checkout, so it rides the bridge release too.
    converter = files["rw_mpas_convert"]["provenance"]
    assert converter["patch_sha256"] == hashlib.sha256((ROOT / "engine-patches/converter.patch").read_bytes()).hexdigest()
    assert converter["recipe_sha256"] == hashlib.sha256((ROOT / "tools/build_chemistry_converter.sh").read_bytes()).hexdigest()
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    for name, row in files.items():
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) and row["provenance"]["sha256"] == row["sha256"]
        assert isinstance(row["bytes"], int) and row["bytes"] > 0
    renderer = files["rw_wrfbatch"]["provenance"]
    # The recipe setup.py checks and build_engine_bridges.sh runs.
    assert renderer["recipe_sha256"] == sha(ROOT / "tools/build_s2s_diagnostics.sh")
    assert renderer["patches"] == {"renderer.patch": sha(ROOT / "engine-patches/renderer.patch")}
    assert renderer["ensemble_renderer"]["sha256"] == files["rw_ensbatch"]["sha256"]
    assert renderer["points_renderer"]["sha256"] == files["rw_hex_points"]["sha256"]
    assert renderer["tile_packer"]["sha256"] == files["rw_wxtiles"]["sha256"]
    assert renderer["click_soundings"]["sha256"] == files["rw_soundings"]["sha256"]
    assert renderer["click_soundings"]["bytes"] == files["rw_soundings"]["bytes"]
    assert renderer["section_columns"]["sha256"] == files["rw_mpas_columns"]["sha256"]
    assert renderer["hex_path"]["sha256"] == files["rw_hexpath"]["sha256"]
    assert converter["keepplan_sha256"] == files["rw_mpas_keepplan"]["sha256"]
    assert converter["levels_sha256"] == files["rw_mpas_levels"]["sha256"]
    diagnostics = renderer["diagnostics"]
    assert diagnostics["rw_s2s_sha256"] == files["rw_s2s"]["sha256"]
    assert diagnostics["reducer_lock_sha256"] == sha(ROOT / "tools/rustwx/Cargo.lock")
    assert diagnostics["reducer_sources"] == {
        str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "tools/rustwx/crates/rw-s2s").rglob("*.rs"))}
    assert diagnostics["renderer_source_sha256"] == sha(ROOT / "tools/s2s_renderer/s2s_diagnostics.rs")
    crate = ROOT / "tools/rustwx/crates/rw-sfc-series"
    assert files["rw_sfc_series"]["provenance"]["sources"] == {
        str(p.relative_to(crate)).replace(os.sep, "/"): sha(p) for p in sorted(crate.rglob("*")) if p.is_file()}


def test_the_pinned_converter_draws_a_global_start_with_a_float32_pole_cell():
    """The converter every release pins must carry engine commit f717cd5e2c.

    THE BREAKAGE THIS PREVENTS (2026-11-11): every hex release up to 0.5.0 pinned rw_mpas_convert
    c38b6f95..., built from an engine without that commit, and ``woof hex render`` refused every global
    x1.40962 start: "mesh cell 2 sits at latitude 90.00000250447816, outside [-90, 90]" (latCell is float32 and
    its nearest value to pi/2 lies 2.5e-06 degree past the pole), then "--window mesh" refused a uniform globe,
    then init.nc had no time stamp. f717cd5e2c clamps a latitude within 1e-4 degree of a pole, draws a uniform
    globe at its own spacing and takes an unstamped file's time from its first xtime. Re-pinning the converter
    from an engine without it puts the refusal back in every global render.
    """
    row = json.loads(PINS.read_text(encoding="utf-8"))["source_prebuilts"]["files"]["rw_mpas_convert"]
    fix = "f717cd5e2c9399e75e2233593547f58729f5dad9"
    assert row["provenance"]["engine_fixes"]["global-start-float32-pole"] == fix
    assert row["sha256"] != "c38b6f950e7fc69793dee6c368737c768c4914af36590060c135d5f5b2d9e998"
    # woof's release branch carries the fix; the programs are built from the commit the patches are cut against.
    for name, file in (("rw_mpas_convert", "converter.patch"), ("rw_wrfbatch", "renderer.patch")):
        if not (ROOT / "engine-patches" / file).is_file():
            continue        # (WOOF) the patches stay in the gpuwm-hex repository
        base = re.search(r"^Base: woof ([0-9a-f]{40}) ", (ROOT / "engine-patches" / file).read_text(encoding="utf-8"), re.M)[1]
        pin = json.loads(PINS.read_text(encoding="utf-8"))["source_prebuilts"]["files"][name]
        assert pin["gpuwm_source_rev"] == pin["built_source_rev"] == base, name
    assert row["provenance"]["engine_source"] == f"gpuwm {row['gpuwm_source_rev']}"
    assert row["provenance"]["sha256"] == row["sha256"] and row["provenance"]["bytes"] == row["bytes"]
    assert re.fullmatch(r"[0-9a-f]{64}", row["cargo_lock_sha256"])


def test_the_store_writer_rides_the_wheel_with_its_own_pins(hexsetup, tmp_path, monkeypatch):
    """hex 0.7.0, the globe store door: rw_mpas_store and rw_store_mesh are pinned with their own engine revision
    (as rw_sfc_series has its own), their receipt names this tree's recipe, and setup.py bundles them only with
    those bytes. THE BREAKAGE THIS PREVENTS: no wheel carried the store writer, so `woof hex globe-store` would
    refuse on every install, or a writer of another build would write the store the page reads."""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    files = pins["source_prebuilts"]["files"]
    store, mesh, preview = files["rw_mpas_store"], files["rw_store_mesh"], files["rw_store_preview"]
    # The engine integration branch of the globe fold (int/070-globe-polish): the ML parcel, the sea-level pressure
    # from the model's ground, the check that asks the writer's rule, the computed radar of a TEMPO frame, previews.
    assert (store["gpuwm_source_rev"] == mesh["gpuwm_source_rev"] == preview["gpuwm_source_rev"]
            == "06099559bad7249ccebb39cabad78683aceea315")
    assert store["gpuwm_source_rev"] != pins["source_prebuilts"]["gpuwm_source_rev"]
    assert store["release_tag"] == mesh["release_tag"] == preview["release_tag"] == "engine-bridges-v0.7.0"
    assert store["provenance"]["recipe_sha256"] == sha(ROOT / "tools/build_store_writer.sh")
    assert store["provenance"]["store_mesh_sha256"] == mesh["sha256"]
    assert store["provenance"]["store_preview_sha256"] == preview["sha256"]
    assert store["provenance"]["store_preview_bytes"] == preview["bytes"]
    assert (store["provenance"]["cargo_lock_sha256"] == store["cargo_lock_sha256"] == mesh["cargo_lock_sha256"]
            == preview["cargo_lock_sha256"])
    assert "tools/build_store_writer.sh" in pins["source_prebuilts"]["recipe"]
    monkeypatch.setenv("WOOF_HEX_ENGINE_BRIDGES", str(tmp_path))
    binary, packer, previewer = tmp_path / "rw_mpas_store", tmp_path / "rw_store_mesh", tmp_path / "rw_store_preview"
    binary.write_bytes(b"store writer build")
    packer.write_bytes(b"store mesh build")
    previewer.write_bytes(b"store preview build")
    record = {"sha256": sha(binary), "store_mesh_sha256": sha(packer), "store_preview_sha256": sha(previewer),
              "recipe_sha256": sha(ROOT / "tools/build_store_writer.sh")}
    (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_mpas_store": record}}))
    assert hexsetup.store_writer_bridge(ROOT) == binary
    for key, match in (("recipe_sha256", "rw_mpas_store prebuilt"), ("sha256", "rw_mpas_store prebuilt"),
                       ("store_mesh_sha256", "rw_store_mesh prebuilt"),
                       ("store_preview_sha256", "rw_store_preview prebuilt")):
        (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_mpas_store": dict(record, **{key: "0" * 64})}}))
        with pytest.raises(SystemExit, match=match):
            hexsetup.store_writer_bridge(ROOT)
    (tmp_path / "provenance.json").write_text(json.dumps({"bridges": {"rw_mpas_store": record}}))
    packer.unlink()
    with pytest.raises(SystemExit, match="rw_store_mesh prebuilt"):
        hexsetup.store_writer_bridge(ROOT)
    names = {path.name for path in hexsetup.bundled_helpers(ROOT)}
    assert {"rw_mpas_store", "rw_store_mesh", "rw_store_preview"} <= names
    recipe = (ROOT / "tools/build_store_writer.sh").read_text(encoding="utf-8")
    assert "-p rw-mpas-store --bin rw_mpas_store -p rw-store-mesh $bins --features rw-store-mesh/tools" in recipe
    assert 'bins="--bin rw_store_mesh"' in recipe and 'bins="$bins --bin rw_store_preview"' in recipe
    assert "patch" not in recipe.split("set -euo pipefail", 1)[1]
    # rw_mpas_store is built in a private copy, and the one change made there is the built-in theme tables' `text`
    # block (site title wording the store writer never draws; daily rehearsal 20261129's leak scan stopped on it).
    # rw_store_mesh, which links no theme table, is built in the engine source as given. The copy is written only by
    # the copy step and that one change.
    body = recipe.split("set -euo pipefail", 1)[1]
    assert 'build "$engine"\ninstall -m 0755 "$CARGO_TARGET_DIR/release/rw_store_mesh"' in body
    assert 'build "$source"\ninstall -m 0755 "$CARGO_TARGET_DIR/release/rw_mpas_store"' in body
    assert "del data['text']" in body and body.count("table.write_text(") == 1


def test_the_pinned_boundary_producer_reads_negative_relative_humidity_as_zero():
    """hex 0.7.0 (IN6): the bundled rw_mpas_lbc is built from woof int/070-lbc-rh-nonnegative (5bf7ed8ca24 with the
    relative-humidity floor of fix/308-init-rh-nonnegative).  THE BREAKAGE THIS PREVENTS: the sixteen-point horizontal
    stencil returns relative humidity below zero beside air at 0 %, and the 0.6.2 pin (ed5aa09b..., 5bf7ed8ca24) turned
    it into negative water vapour in the MPAS suites' boundary files.  Re-pinning from an engine without the floor
    puts it back in every limited-area run's boundaries."""
    row = json.loads(PINS.read_text(encoding="utf-8"))["bridges"]["rw_mpas_lbc"]
    assert row["sha256"] != "ed5aa09b7d07280498cbd48cbbf206814d3c07fd7567c0f8f59fbf66fd2b109f"
    assert row["gpuwm_source_rev"] == row["built_source_rev"] == "2daf2e0595cabb0c92125249ef171ddfeeedcc79"
    assert row["floor_source"] == "tools/rustwx/crates/rw-mpas/src/init/hinterp.rs"
    assert re.fullmatch(r"[0-9a-f]{64}", row["floor_source_sha256"])
    assert row["release_tag"] == "engine-bridges-v0.8.0"
    assert "IN6" in row["holds"] and "exact mode keeps native case 9" in row["holds"]


def test_the_pinned_boundary_producer_carries_cloud_and_rain():
    """hex 0.7.15 (IN7): the bundled rw_mpas_lbc is built from gpuwm 8058ae153d.  THE BREAKAGE THIS PREVENTS: the 0.7.0
    pin (7f41b4d0..., 8b26a95320) does not know the two options, so on a plain install cloud, rain, ice, snow and
    graupel stop at the edge of every limited-area run."""
    row = json.loads(PINS.read_text(encoding="utf-8"))["bridges"]["rw_mpas_lbc"]
    assert row["sha256"] != "7f41b4d06bddf6c7357bd94a24872bbf7a13978ea03098c0d171736caee2446d"
    assert row["required_markers"] == ["--first-guess-hydrometeors", "--column-cloud", "--corrections"]
    assert "IN7" in row["holds"]


def test_the_pinned_stream_bounds_its_chunks_and_the_pinned_cut_maps_its_parent():
    """hex 0.7.4: rw_mpas_stream from gpuwm 5c0788584 (no NetCDF-4 chunk past 4 MiB) and rw_mpas_mesh from woof
    96eedf6efa (the mapped, parallel, bounded cut), under their own release engine-bridges-v0.7.4; hex 0.7.15 takes the
    generator from 14338200e0, which holds that cut.
    THE BREAKAGE THIS PREVENTS: the 0.7.1 stream (80c332bd..., 4846fcbb05) chunked a field on its last two axes only,
    so the North America ozone climatology was two 20.7 GB chunks and the history write was killed at a 56 GiB limit
    with no file; the 0.7.1 cut (d67b9e14..., 63c195dd69) read a 190 GB parent whole. Re-pinning either from an
    engine without the fix brings its defect back; re-using the public engine-bridges-v0.7.0 tag for these bytes
    would make the release fetch the old files."""
    rows = json.loads(PINS.read_text(encoding="utf-8"))["bridges"]
    stream, mesh = rows["rw_mpas_stream"], rows["rw_mpas_mesh"]
    assert stream["sha256"] != "80c332bd9fdc15a6a6e02eb10da4f0995ed4a0a88cb887e5de0e32adb1890888"
    assert stream["gpuwm_source_rev"] == stream["built_source_rev"] == "5c0788584beb4016c9d8cfb88caf3518baef34af"
    assert mesh["sha256"] != "d67b9e144f14021610d521c8672e348045ff0994764da046e74591684cc84e53"
    assert mesh["gpuwm_source_rev"] == mesh["built_source_rev"] == "14338200e0f06cda847e9179ab278fb5bc6a8c4a"
    assert "--cull-parent-sha256" in mesh["required_markers"]
    assert stream["release_tag"] == "engine-bridges-v0.7.4" and mesh["release_tag"] == "engine-bridges-v0.8.0"
    assert "4 MiB" in stream["holds"] and "RW_MPAS_CULL_BUFFER_GIB" in mesh["holds"]


def test_the_pinned_generator_leaves_no_pinched_edge_and_makes_an_even_globe_even():
    """hex 0.7.15: rw_mpas_mesh from gpuwm 14338200e0. THE BREAKAGE THIS PREVENTS: the 0.7.4 generator (59682122...),
    from before gpuwm 3.0.16's edge-ratio finish, left the default 3 km zoom globe 35 edges whose dvEdge is under 0.15
    of dcEdge, the shortest 0.080 (the potential-vorticity gradient along an edge is divided by dvEdge, and was wrong
    by 0.8 of its own size there), and gave a globe asked for at 60 km cells from 43 to 65 km wide. Re-pinning those
    bytes brings both back; tests/test_mesh_geometry2.py builds the two globes with the generator that resolves."""
    row = json.loads(PINS.read_text(encoding="utf-8"))["bridges"]["rw_mpas_mesh"]
    assert row["sha256"] != "5968212206f77a06b327072dff7c5b009b162f1c0963f2b54368e426ab319755"
    # EDGERATIO is in gpuwm 3.0.16 to 3.0.19's generators too, which make even globes uneven; the relaxed coarser globes are not.
    assert {"EDGERATIO", "coarse_levels"} <= set(row["required_markers"])
    assert "mesh/pinch.rs" in row["parallel_sources"] and "mesh/multigrid.rs" in row["parallel_sources"]


def test_the_pinned_static_builder_is_the_all_cores_build():
    """rw_mpas_static is gpuwm 3.1.0 with engine-patches/rw-mpas-static-allcores.patch, built by
    tools/build_static_bridge.sh (which runs the patch's gates), under release engine-bridges-v0.8.0. THE BREAKAGE THIS PREVENTS: a zoom globe at a new point waits for its static before the first step, and the 0.7.7
    builder (51ffc09d..., the same source without the patch) took 50.9-54.3 s of it on a 16-core box. Re-pinning those
    bytes brings the wait back; naming the public engine-bridges-v0.4.12 tag for the new bytes would make the release
    fetch the old file."""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    row = json.loads(PINS.read_text(encoding="utf-8"))["bridges"]["rw_mpas_static"]
    assert row["sha256"] != "51ffc09d7774d96b568fb63d2bbe74f3195ab3d300d7bf214a6d20400894bbe2"
    assert row["release_tag"] == "engine-bridges-v0.8.0"
    assert row["gpuwm_source_rev"] == row["built_source_rev"] == "2daf2e0595cabb0c92125249ef171ddfeeedcc79"
    assert row["patch"] == "engine-patches/rw-mpas-static-allcores.patch"
    carried = (ROOT / row["patch"]).is_file()   # gpuwm-hex keeps engine-patches/ beside its source; WOOF links to it
    assert not carried or row["patch_sha256"] == sha(ROOT / row["patch"])
    assert row["recipe"] == "tools/build_static_bridge.sh"
    assert not carried or row["recipe_sha256"] == sha(ROOT / row["recipe"])   # (WOOF) the script names WOOF here
    assert "--preserve-lake-mask" in row["required_markers"]
    recipe = (ROOT / row["recipe"]).read_text(encoding="utf-8")
    for gate in ("the_run_walk_passes_write_the_reference_passes_bytes",
                 "decode_words_equals_the_per_word_decode_it_replaced",
                 "a_band_read_by_rows_equals_the_band_read_by_planes", "fast_reduction_equals_reduce_box",
                 "a_row_stretch_sums_as_its_pixels_one_by_one", "a_repaired_tile_reads_the_same_by_every_route"):
        assert gate in recipe, gate
        assert not carried or gate in (ROOT / row["patch"]).read_text(encoding="utf-8"), gate
    bridges = (ROOT / "tools/build_engine_bridges.sh").read_text(encoding="utf-8")
    assert "bash /hex/tree/tools/build_static_bridge.sh /build /out/static-build" in bridges


def test_the_surface_series_lock_follows_the_gpuwm_the_map_programs_come_from():
    """THE BREAKAGE THIS PREVENTS (22 Dec 2026): gpuwm 3.0.20's rw-mpas has two dependencies the program's lock did not
    list under it; cargo stopped at --locked and tools/build_engine_bridges.sh with it. The two lines are a patch beside
    the crate, because the pinned program's receipt names every file inside the crate."""
    recipe = (ROOT / "tools/build_sfc_series.sh").read_text(encoding="utf-8")
    assert "engine-patches/rw-sfc-series-lock-3020.patch" in recipe
    patch = (ROOT / "engine-patches/rw-sfc-series-lock-3020.patch").read_text(encoding="utf-8")
    lines = patch[patch.index("--- a/Cargo.lock"):].splitlines()[2:]
    changed = [line for line in lines if line[:1] in "+-"]
    assert changed == ['+ "flate2",', '+ "windows-sys 0.61.2",']
    lock = (ROOT / "tools/rustwx/crates/rw-sfc-series/Cargo.lock").read_text(encoding="utf-8")
    for hunk in "\n".join(lines).split("@@ -")[1:]:                     # each part finds its place in the lock as it is
        before = [line[1:] for line in hunk.splitlines()[1:] if line[:1] == " "]
        assert lock.count("\n".join(before)) == 1
    assert 'name = "flate2"' in lock and 'name = "windows-sys"\nversion = "0.61.2"' in lock     # no new package


def test_the_pinned_static_builder_puts_every_field_in_its_place():
    """rw_mpas_static comes from gpuwm 3.1.0, which holds what hex carried as patches and three repairs more.

    THE BREAKAGE THIS PREVENTS: re-pinning an older build brings one of these back. 239bfbc1 (0.7.8) lays the parts of a cut
    pixel to the north-east: 232 m on a 1 km mesh, 75 m rms of terrain in the Alps. e0a86e8b has both albedo fields 1.85 km
    south-east. 5648e7d4 reads the source's false water beside 180 degrees: a land cell of the 60 km globe at 65.4N 179.7W
    was sea, and eight cells had water for soil. 8bb9c17a keeps that repair on under --native-subpixels, so exact mode's
    static of the same globe was not MPAS-A's in nine cells. f9339f0c counts the satellite's blank pixels, two thirds of every
    town, as bare ground."""
    row = json.loads(PINS.read_text(encoding="utf-8"))["bridges"]["rw_mpas_static"]
    assert row["sha256"][:8] not in {"239bfbc1", "e0a86e8b", "5648e7d4", "8bb9c17a", "f9339f0c"}
    assert {"--native-subpixels", "albedo-place"} <= set(row["required_markers"])
    recipe = (ROOT / row["recipe"]).read_text(encoding="utf-8")
    for gate in ("a_factor_above_one_leaves_the_field_where_its_pixels_are",
                 "a_start_takes_the_wanted_form_and_keeps_rewritten_cells",
                 "a_packed_table_moves_a_start_without_the_geography", "native_reading_reads_the_line_as_stored"):
        assert gate in recipe, gate
