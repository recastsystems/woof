# SPDX-License-Identifier: Apache-2.0
"""The F08 taped TEMPO image is a pinned download of its own, fetched only when a window needs it.

THE BREAKAGE: the door read the image at <asset root>/latest/aux/split2-f08.cubin and no pinned file held it (the
operator-row file that holds latest/ does not carry it), so on an empty cache the image that differentiates TEMPO's boundary-layer subgrid radii (NOAA's hrrrv5 deck) was in no asset
root, so a window of a plan recorded from --init on that deck could run only after the user built the image with
NVRTC 13.4.92 and named the file. It is now pinned in data/ad-assets.json in a download file of its own; a door fetches
it into its own asset root when its window needs it (or --tempo-image f08 asks for it), and a door on an example plan
does not fetch it.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
import types

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad import assets

PACK = "ad-aux-tempo-f08-sm120-v1.tar.gz"
PLAIN = types.SimpleNamespace(plan=None, init=None, boundary_layer=None)
F08 = b"\x7fELF the image with the path\0g_tempo_bl\0"


def test_the_image_is_pinned_where_the_door_reads_it():
    pins = assets.load_pins()
    row = pins["assets"][PACK]
    assert row["kind"] == "ad-aux" and d.TEMPO_F08_REL in row["holds"]
    assert d.TEMPO_IMAGES["f08"] in row["what"]   # the pin names the image the door's own pin checks
    held = [name for name, pin in pins["assets"].items() if d.TEMPO_F08_REL in (pin.get("holds") or ())]
    assert held == [PACK]                           # one download file holds it, by its full path
    assert PACK in assets.wanted(pins, [d.TEMPO_F08_REL], rows=False)
    assert d.tempo_f08_file("ROOT").as_posix() == "ROOT/" + d.TEMPO_F08_REL


def test_no_door_fetches_it_for_an_example_plan():
    """The shipped rows' example plans do not run the path: their doors' first fetch leaves the file out."""
    pins = assets.load_pins()
    for name, row in d.load_table()["rows"].items():
        if row.get("generated") or "assets" not in row:
            continue
        assert PACK not in assets.wanted(pins, d.example_reads(row, PLAIN)), name


def _pack(path, members):
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name, data in sorted(members.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    path.write_bytes(raw.getvalue())
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _door(tmp_path, monkeypatch, **args):
    """A door whose own asset root lacks the image, with a plan that runs the path at step 15, and a stand-in release
    folder holding a stand-in download file pinned by its own sums."""
    source = tmp_path / "release"
    source.mkdir()
    sums = _pack(source / PACK, {d.TEMPO_F08_REL: F08, "latest/aux/split2-f08.NOTICE.txt": b"notice\n"})
    pins = {"schema": assets._assets.SCHEMA, "release_assets": {"repository": "x/y", "tag": "t"},
            "assets": {PACK: {**sums, "kind": "ad-aux",
                             "holds": [d.TEMPO_F08_REL, "latest/aux/split2-f08.NOTICE.txt"]}}}
    monkeypatch.setattr(assets, "load_pins", lambda: pins)
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    # The prep cache root comes first in assets.cache_root(): a host that has one (a rehearsal's test home) must
    # not lend its fetched image to this door. THE BREAKAGE (rehearsal HX4, 2 Dec): three tests found the real
    # f08 image there and the door took it.
    monkeypatch.setenv("WOOF_HEX_PREP_CACHE", "off")
    monkeypatch.setenv(assets.FROM_ENV, str(source))
    for name in (d.TEMPO_F08_ENV, "WOOF_HEX_AD_ASSETS", assets.URL_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(d.TEMPO_IMAGES, "f08", hashlib.sha256(F08).hexdigest())
    monkeypatch.setattr(d, "_plan_facts", lambda plan: types.SimpleNamespace(tempo_pbl_radii_steps=lambda: [15]))
    root = assets.asset_root(want=[], rows=False)   # the door's own root, nothing fetched into it yet
    root.mkdir(parents=True, exist_ok=True)
    shipped = root / "latest" / "aux" / "split2.cubin"
    shipped.parent.mkdir(parents=True, exist_ok=True)
    shipped.write_bytes(b"shipped image")
    ctx = types.SimpleNamespace(assets={"tempo_cubin": shipped}, root=root, steps=15, plan=tmp_path / "plan",
                                row_name="hrrrv5-q12.96.2890.n40.60w91.30", plan_how="recorded from init.nc (x)")
    return ctx, types.SimpleNamespace(tempo_image="shipped", assets=None, **args)


def test_a_window_that_needs_it_fetches_it_into_the_doors_own_root(tmp_path, monkeypatch, capsys):
    ctx, args = _door(tmp_path, monkeypatch)
    assert not (ctx.root / d.TEMPO_F08_REL).exists()
    d.tempo_image_for_plan(ctx, args)
    assert ctx.assets["tempo_cubin"] == ctx.root / d.TEMPO_F08_REL
    assert ctx.assets["tempo_cubin"].read_bytes() == F08
    assert "taken without the word" in capsys.readouterr().out
    monkeypatch.delenv(assets.FROM_ENV)   # a second command: the file is there, nothing is fetched
    ctx.assets = {"tempo_cubin": ctx.root / "latest" / "aux" / "split2.cubin"}
    d.tempo_image_for_plan(ctx, args)
    assert ctx.assets["tempo_cubin"] == ctx.root / d.TEMPO_F08_REL


def test_the_word_fetches_it_too(tmp_path, monkeypatch):
    ctx, args = _door(tmp_path, monkeypatch)
    args.tempo_image = "f08"
    d.tempo_image_word(ctx, args)
    assert ctx.assets["tempo_cubin"] == ctx.root / d.TEMPO_F08_REL


def test_nothing_is_fetched_into_a_root_the_user_named(tmp_path, monkeypatch):
    ctx, args = _door(tmp_path, monkeypatch)
    args.assets = ctx.root
    with pytest.raises(d.AdDoorError) as said:
        d.tempo_image_for_plan(ctx, args)
    assert "--tempo-image f08" in str(said.value) and "named by hand" in str(said.value)
    assert not (ctx.root / d.TEMPO_F08_REL).exists()


def test_a_fetch_that_fails_is_said_with_what_to_pass(tmp_path, monkeypatch):
    ctx, args = _door(tmp_path, monkeypatch)
    (tmp_path / "release" / PACK).unlink()   # the release folder does not hold the pinned file
    with pytest.raises(d.AdDoorError) as said:
        d.tempo_image_for_plan(ctx, args)
    text = str(said.value)
    assert "--tempo-image f08" in text and "was not fetched" in text and PACK in text and "No window ran" in text


def test_a_download_that_is_not_the_pinned_file_is_refused(tmp_path, monkeypatch):
    ctx, args = _door(tmp_path, monkeypatch)
    (tmp_path / "release" / PACK).write_bytes(b"another file")
    with pytest.raises(d.AdDoorError, match="was not fetched"):
        d.tempo_image_for_plan(ctx, args)
    assert not (ctx.root / d.TEMPO_F08_REL).exists()


# ---- the release each 0.7.0 file is fetched from, and a fresh install's fetch of both from an empty cache ----

NINE = "ad-arch-sm90-images-v1.tar.gz"
NEW_RELEASE = "ad-assets-v0.7.0"


def test_the_files_added_in_this_build_name_their_own_release_with_the_staged_bytes():
    """The 9.0 images and the F08 image go up with 0.7.0's asset release; every file published before stays where it
    was. The pins are the bytes staged for that release (sizes and sha256 in full)."""
    pins = assets.load_pins()
    assert pins["release_assets"] == {"repository": "recastsystems/gpuwm-hex", "tag": "ad-assets-v0.6.0"}
    assert (pins["assets"][NINE]["bytes"], pins["assets"][NINE]["sha256"]) == (
        82045996, "aac63d1d68bd3653c0eb4abb188aa33f48861d4eeacc2c963015f18ad7df44af")
    assert (pins["assets"][PACK]["bytes"], pins["assets"][PACK]["sha256"]) == (
        1130640, "4dc311521cd02ff6381c16e4b1fc8d2c11a9aae3443a2663068d3863a7a971e0")
    tagged = sorted(n for n, row in pins["assets"].items() if row.get("release_tag"))
    # 0.7.4 adds the 3 km set with the Grell-Freitas rows, at 0.7.4's own asset release
    later = {"ad-kset-storm-bs5-lean2-astra2-dyn6-gf-v1.tar.gz": "ad-assets-v0.7.4"}
    assert tagged == sorted([NINE, PACK, *later])
    for name in pins["assets"]:
        tag = later.get(name) or (NEW_RELEASE if name in tagged else "ad-assets-v0.6.0")
        assert assets.asset_url(name, pins) == (
            f"https://github.com/recastsystems/gpuwm-hex/releases/download/{tag}/{name}"), name


def test_an_empty_cache_fetches_each_file_from_its_own_release(tmp_path, monkeypatch):
    """A fresh install (empty cache, no offline folder, no mirror) asks each pinned file at its own release: a stand-in
    release host serves the two releases' folders over HTTP, and both files arrive and unpack under the door's root."""
    import functools
    import http.server
    import threading
    import urllib.request

    host = tmp_path / "host"
    old_dir = host / "x" / "y" / "releases" / "download" / "ad-assets-v0.6.0"
    new_dir = host / "x" / "y" / "releases" / "download" / NEW_RELEASE
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    row_sums = _pack(old_dir / "ad-row-test-v1.tar.gz", {"latest/aux/split2.cubin": b"shipped image"})
    nine_sums = _pack(new_dir / NINE, {"sm_90/latest/aux/split2-f08.cubin": b"nine image"})
    f08_sums = _pack(new_dir / PACK, {d.TEMPO_F08_REL: F08})
    pins = {"schema": assets._assets.SCHEMA, "release_assets": {"repository": "x/y", "tag": "ad-assets-v0.6.0"},
            "assets": {"ad-row-test-v1.tar.gz": {**row_sums, "kind": "ad-row", "holds": ["latest/"]},
                       NINE: {**nine_sums, "kind": "ad-arch", "release_tag": NEW_RELEASE,
                              "holds": ["sm_90/latest/aux/split2-f08.cubin"]},
                       PACK: {**f08_sums, "kind": "ad-aux", "release_tag": NEW_RELEASE, "holds": [d.TEMPO_F08_REL]}}}
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(host)))
    server.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    asked = []
    real = urllib.request.urlopen

    def to_stand_in(url, *a, **k):
        asked.append(url)
        return real(url.replace("https://github.com/", f"http://127.0.0.1:{server.server_port}/"), *a, **k)

    monkeypatch.setattr(urllib.request, "urlopen", to_stand_in)
    monkeypatch.setattr(assets, "load_pins", lambda: pins)
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    # The prep cache root comes first in assets.cache_root(): a host that has one (a rehearsal's test home) must
    # not lend its fetched image to this door. THE BREAKAGE (rehearsal HX4, 2 Dec): three tests found the real
    # f08 image there and the door took it.
    monkeypatch.setenv("WOOF_HEX_PREP_CACHE", "off")
    for name in (assets.FROM_ENV, assets.URL_ENV, "WOOF_HEX_AD_ASSETS", d.TEMPO_F08_ENV):
        monkeypatch.delenv(name, raising=False)
    try:
        root = assets.asset_root(want=[d.TEMPO_F08_REL, "sm_90/latest/aux/split2-f08.cubin"])
    finally:
        server.shutdown()
    assert (root / d.TEMPO_F08_REL).read_bytes() == F08
    assert (root / "sm_90" / "latest" / "aux" / "split2-f08.cubin").read_bytes() == b"nine image"
    assert sorted(asked) == sorted([
        f"https://github.com/x/y/releases/download/{NEW_RELEASE}/{NINE}",
        f"https://github.com/x/y/releases/download/{NEW_RELEASE}/{PACK}",
        "https://github.com/x/y/releases/download/ad-assets-v0.6.0/ad-row-test-v1.tar.gz"])
