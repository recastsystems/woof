# SPDX-License-Identifier: Apache-2.0
"""A scheme bundle kept in the door's cache is used only while it is whole; otherwise it is made again.

THE BREAKAGE: the door lays a route's pinned images over a copy of the row's scheme bundle and keeps the copy in its
cache beside a marker file. A cache cleaner removed the copy's files (the images and SHA256SUMS; the marker, the
folder and two small files stayed). The door took marker and folder as "kept" and handed the folder to the runner, so
every door command on that cache stopped at once on "No such file or directory ... SHA256SUMS" until the folder was
removed by hand (the 12 km row's default boundary-layer route, 2026-12-02).
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from woof.hex import ad_doors as d

WORD, NAME = "--boundary-layer", "stand-in"
BASE = {"schemes.json": b"{}", "p8-sm_120.cubin": b"p8", "p3/gen-info.json": b"{}", "p3/rel.0.cubin": b"held-0",
        "p3/rel.1.cubin": b"held-1"}
PINNED = {"p3/rel.0.cubin": b"pinned-0", "p3/rel.1.cubin": b"pinned-1"}


def _setup(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv("WOOF_HEX_AD_ROWS", raising=False)
    root = tmp_path / "assets"
    base = root / "latest/bundle/gen-B9"
    for rel, b in BASE.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(b)
    (base / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(b).hexdigest()}  {rel}\n" for rel, b in sorted(BASE.items())))
    images = {}
    for rel, b in PINNED.items():
        path = f"latest/aux/stand-in/{rel.rsplit('/', 1)[-1]}"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(b)
        images[rel] = {"path": path, "sha256": hashlib.sha256(b).hexdigest()}
    route = {"scheme_bundle": {"name": "gen-B9-stand-in", "over": "bundle", "what": "stand-in images",
                               "pinned_in": "none", "images": images}}
    ctx = SimpleNamespace(root=root, assets={"bundle": base}, row_name="row", row={})
    return ctx, route


def _whole(out):
    for line in (out / "SHA256SUMS").read_text().splitlines():
        want, _, rel = line.partition("  ")
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == want, rel
    for rel, b in PINNED.items():
        assert (out / rel).read_bytes() == b


def test_a_whole_kept_bundle_is_not_made_again(tmp_path, monkeypatch):
    ctx, route = _setup(tmp_path, monkeypatch)
    out = d.route_scheme_bundle(ctx, WORD, NAME, route)
    _whole(out)
    stamp = (out / "p8-sm_120.cubin").stat().st_ino
    assert d.route_scheme_bundle(ctx, WORD, NAME, route) == out
    assert (out / "p8-sm_120.cubin").stat().st_ino == stamp   # the same file: nothing was copied again


@pytest.mark.parametrize("gone", [("p3/rel.0.cubin", "p3/rel.1.cubin", "p8-sm_120.cubin", "SHA256SUMS"),
                                  ("SHA256SUMS",), ("p3/rel.1.cubin",), ("p8-sm_120.cubin",)])
def test_a_kept_bundle_with_files_gone_is_made_again(tmp_path, monkeypatch, gone):
    """What a cache cleaner leaves: the marker and the folder, some files gone. The door hands the runner a whole one."""
    ctx, route = _setup(tmp_path, monkeypatch)
    out = d.route_scheme_bundle(ctx, WORD, NAME, route)
    for rel in gone:
        (out / rel).unlink()
    assert out.with_name(out.name + ".json").is_file() and out.is_dir()
    again = d.route_scheme_bundle(ctx, WORD, NAME, route)
    assert again == out
    _whole(again)
    assert (again / "p3/gen-info.json").read_bytes() == b"{}"


def test_a_kept_bundle_whose_listing_is_not_the_markers_is_made_again(tmp_path, monkeypatch):
    ctx, route = _setup(tmp_path, monkeypatch)
    out = d.route_scheme_bundle(ctx, WORD, NAME, route)
    marker = json.loads(out.with_name(out.name + ".json").read_text())
    (out / "SHA256SUMS").write_text("0" * 64 + "  schemes.json\n")
    again = d.route_scheme_bundle(ctx, WORD, NAME, route)
    _whole(again)
    assert hashlib.sha256((again / "SHA256SUMS").read_bytes()).hexdigest() == marker["sha256sums_sha256"]
