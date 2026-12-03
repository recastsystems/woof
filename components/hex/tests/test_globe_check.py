"""The publish gate of a globe tile folder (woof.hex.globe_check, ``woof hex globe-check``): a blank fill, a missing
hour, a published key that would get new bytes and a file whose checksum differs from the bucket's are each refused
by name; a whole folder passes, and its upload plan sends the manifest last. Real ``.wpk`` files, packed here by the
codec's own rule (rw-wxtiles codec.rs encode_tile), in a folder laid out as the tile writer lays it out; a directory
stands in for the bucket."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest

from woof.hex import globe_check as gc

TILE = 256


def _encode(codes: np.ndarray, delta: str = "word", level: int = 6) -> bytes:
    """rw-wxtiles codec.rs encode_tile: row differences (zigzag 16-bit, or byte by byte), a byte shuffle, deflate."""

    codes = codes.astype(np.uint16).reshape(TILE, TILE)
    if delta == "word":
        prev = np.concatenate([np.zeros((TILE, 1), np.uint16), codes[:, :-1]], axis=1)
        d = (codes.astype(np.int32) - prev.astype(np.int32)).astype(np.int16).astype(np.int32)
        z = ((d << 1) ^ (d >> 15)) & 0xFFFF
        hi, lo = (z >> 8).astype(np.uint8), (z & 0xFF).astype(np.uint8)
    else:
        h, l = (codes >> 8).astype(np.uint8), (codes & 0xFF).astype(np.uint8)
        hi = (h - np.concatenate([np.zeros((TILE, 1), np.uint8), h[:, :-1]], axis=1)).astype(np.uint8)
        lo = (l - np.concatenate([np.zeros((TILE, 1), np.uint8), l[:, :-1]], axis=1)).astype(np.uint8)
    return zlib.compress(hi.tobytes() + lo.tobytes(), level)


def _wpk(tiles: list[np.ndarray], delta: str = "word", level: int = 6) -> bytes:
    """A plane file: the six level-0 faces, then one level-1 tile."""

    blobs, rows, off = [], [], 0
    for k, codes in enumerate(tiles):
        blob = _encode(codes, delta, level)
        lvl, face = (0, k) if k < 6 else (1, 0)
        rows.append([lvl, face, 0, 0, off, len(blob)])
        blobs.append(blob)
        off += len(blob)
    head = json.dumps({"tiles": rows}).encode()
    return b"WPK1" + len(head).to_bytes(4, "little") + head + b"".join(blobs)


def _field(seed: int, kind: str) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if kind == "continuous":
        return [rng.integers(1000, 3000, TILE * TILE, dtype=np.uint16) for _ in range(7)]
    if kind == "thresholded":  # echoes: clear (code 1) nearly everywhere, a storm on one face
        tiles = [np.ones(TILE * TILE, np.uint16) for _ in range(7)]
        tiles[2][:400] = rng.integers(100, 900, 400, dtype=np.uint16)
        return tiles
    return [np.full(TILE * TILE, 1, np.uint16) for _ in range(7)]  # blank


def _folder(root: Path, hours=(0, 1, 2, 3)) -> Path:
    """A tile folder as the writer lays it out: a continuous fill with contours and wind, and a thresholded fill
    (its style masks low values) that starts at F001, as reflectivity does."""

    root.mkdir(parents=True)
    planes: dict = {}
    for plane, delta, kind, style in (("t2", "word", "continuous", {"kind": "fill", "maskBelow": None}),
                                      ("t2~c0", "word", "continuous", {"kind": "contour"}),
                                      ("t2~wind", "bytes", "continuous", {"kind": "wind"}),
                                      ("refl", "word", "thresholded", {"kind": "fill", "maskBelow": 10.0})):
        (root / "style").mkdir(exist_ok=True)
        (root / "style" / f"{plane}.json").write_text(json.dumps(style))
        row = {"kind": style["kind"], "blend": "value", "delta": delta, "style": f"style/{plane}.json",
               "levels": [0, 1], "bgEnd": {}, "bytes": {}, "marks": plane == "t2~c0"}
        for h in hours:
            if plane == "refl" and h == 0:
                continue
            body = _wpk(_field(100 * h + len(plane), kind), delta)
            path = root / "planes" / plane / f"{h:03d}.wpk"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            row["bytes"][str(h)] = len(body)
            if row["marks"]:
                (root / "marks" / plane).mkdir(parents=True, exist_ok=True)
                (root / "marks" / plane / f"{h:03d}.json").write_text("{}")
                (root / "marks" / plane / f"{h:03d}.json.gz").write_bytes(b"\x1f\x8b")
        planes[plane] = row
    (root / "hours").mkdir()
    for h in hours:
        (root / "hours" / f"{h:03d}.json").write_text(json.dumps({"schema": "gpuwm-hex.tiles-hour/v1", "hour": h,
                                                                   "whole": True}))
    (root / "cells.wcc").write_bytes(b"WCC3" + bytes(60))
    products = [{"slug": "t2", "planes": {"fill": "t2", "contours": ["t2~c0"], "wind": "t2~wind"}},
                {"slug": "refl", "planes": {"fill": "refl", "contours": [], "wind": None}}]
    manifest = {"schema": "woof-wxtiles/1", "run": {"id": "hex-test", "cells": "cells.wcc", "defaultLayer": "t2",
                                                    "complete": True, "forecastHours": max(hours)},
                "hours": list(hours), "hoursWhole": list(hours), "planes": planes, "products": products}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text())


def _write_manifest(folder: Path, manifest: dict) -> None:
    (folder / "manifest.json").write_text(json.dumps(manifest))


def _check(folder: Path, **kw) -> list[str]:
    problems, _facts = gc.check_folder(folder, workers=1, **kw)
    return problems


def test_the_decoder_reads_the_codec_as_the_page_does(tmp_path):
    """A word plane and a byte-pair (wind) plane decode to the codes they were packed from: the level-0 counts are
    the codes' own. The known values are codec.rs's round-trip pattern."""

    codes = np.array([((i * 37) % 65536) ^ (i >> 3) for i in range(TILE * TILE)], np.int64).astype(np.uint16)
    for delta in ("word", "bytes"):
        path = tmp_path / f"{delta}.wpk"
        path.write_bytes(_wpk([codes] * 6, delta))
        row = gc.decode_plane(str(path), delta)
        assert row["ok"] and row["faces0"] == [0, 1, 2, 3, 4, 5] and row["tiles"] == 6, row
        assert row["distinct0"] == len(np.unique(codes))
        counts = np.bincount(codes, minlength=65536)
        assert row["other0"] == pytest.approx(1.0 - counts.max() / counts.sum())
        assert row["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    # A file cut short, or a tile that does not inflate to 256 x 256 codes, is a row that names it.
    body = (tmp_path / "word.wpk").read_bytes()
    (tmp_path / "short.wpk").write_bytes(body[:-10])
    assert "past the end" in gc.decode_plane(str(tmp_path / "short.wpk"), "word")["error"]
    head = json.dumps({"tiles": [[0, 0, 0, 0, 0, len(zlib.compress(b"x" * 10))]]}).encode()
    (tmp_path / "small.wpk").write_bytes(b"WPK1" + len(head).to_bytes(4, "little") + head + zlib.compress(b"x" * 10))
    assert "inflates to 10 bytes" in gc.decode_plane(str(tmp_path / "small.wpk"), "word")["error"]


def test_a_whole_folder_passes_and_its_plan_sends_the_manifest_last(tmp_path, capsys):
    folder = _folder(tmp_path / "run")
    problems, facts = gc.check_folder(folder, workers=2)
    assert problems == [] and facts["plane_hours"] == 15 and facts["hours"] == [0, 1, 2, 3]
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    problems, bucket_facts = gc.check_published(folder, gc.read_listing(bucket), stage="before")
    plan = bucket_facts["plan"]
    assert problems == [] and plan["then"] == ["manifest.json"] and "manifest.json" not in plan["send"]
    assert len(plan["send"]) == len(gc.folder_files(folder)) - 1
    # Every tile, mark, style and the cell file before the hour markers that name them.
    first_marker = min(i for i, rel in enumerate(plan["send"]) if rel.startswith("hours/"))
    assert all(rel.startswith("hours/") for rel in plan["send"][first_marker:])
    # Sent in that order, the bucket passes each stage after it: the files, then the manifest.
    for rel in plan["send"]:
        (bucket / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / rel, bucket / rel)
    assert gc.check_published(folder, gc.read_listing(bucket), stage="files")[0] == []
    problems, _ = gc.check_published(folder, gc.read_listing(bucket), stage="after")
    assert problems == ["manifest.json: not in the bucket"]
    shutil.copyfile(folder / "manifest.json", bucket / "manifest.json")
    assert gc.check_published(folder, gc.read_listing(bucket), stage="after")[0] == []
    # The front door: the same answers, one summary line, exit 0, and the plan file written.
    args = _args(folder, published=str(bucket), plan=str(tmp_path / "plan.json"))
    assert gc.run_globe_check(args) == 0
    said = capsys.readouterr().out
    assert '"ok": true' in said and "refused" not in said
    assert json.loads((tmp_path / "plan.json").read_text())["send"] == []


def _args(folder: Path, **kw):
    import argparse

    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    gc.add_globe_check_parser(commands)
    argv = [str(folder), "--workers", "1"]
    for key, value in kw.items():
        argv += [f"--{key.replace('_', '-')}", value]
    return commands.choices["globe-check"].parse_args(argv)


def test_a_blank_fill_is_refused_by_name(tmp_path, capsys):
    """A continuous fill one code everywhere (a plane the renderer wrote with no value) is refused; so is one with too
    little of the globe off its most common code; a thresholded fill (echoes) holding one storm passes, and one with
    no value anywhere (the empty hour-0 reflectivity) is refused."""

    folder = _folder(tmp_path / "run")
    m = _manifest(folder)
    blank = _wpk(_field(0, "blank"))
    (folder / "planes" / "t2" / "002.wpk").write_bytes(blank)
    m["planes"]["t2"]["bytes"]["2"] = len(blank)
    tiles = _field(5, "continuous")
    for t in tiles:
        t[: int(0.6 * t.size)] = 7  # 60 % one code: under half the globe holds a value of its own
    mostly = _wpk(tiles)
    (folder / "planes" / "t2" / "003.wpk").write_bytes(mostly)
    m["planes"]["t2"]["bytes"]["3"] = len(mostly)
    (folder / "planes" / "refl" / "001.wpk").write_bytes(blank)
    m["planes"]["refl"]["bytes"]["1"] = len(blank)
    _write_manifest(folder, m)
    problems = _check(folder)
    assert any(p.startswith("planes/t2/002.wpk: blank") for p in problems), problems
    assert any(p.startswith("planes/t2/003.wpk: blank") and "continuous fill needs 0.5" in p for p in problems)
    assert any(p.startswith("planes/refl/001.wpk: blank") for p in problems)
    assert not any("refl/002" in p or "refl/003" in p for p in problems), problems
    assert len(problems) == 3, problems
    # The front door refuses, names each, and writes no plan.
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    assert gc.run_globe_check(_args(folder, plan=str(plan))) == 1
    said = capsys.readouterr().out
    assert said.count("GLOBE-CHECK refused: ") == 3 and not plan.exists()


def test_a_contour_or_wind_plane_of_one_code_is_refused(tmp_path):
    folder = _folder(tmp_path / "run")
    m = _manifest(folder)
    blank = _wpk(_field(0, "blank"), "bytes")
    (folder / "planes" / "t2~wind" / "001.wpk").write_bytes(blank)
    m["planes"]["t2~wind"]["bytes"]["1"] = len(blank)
    _write_manifest(folder, m)
    assert _check(folder) == ["planes/t2~wind/001.wpk: blank (one code over every level-0 texel)"]


def test_a_missing_hour_is_refused_by_name(tmp_path):
    # An hour the writer lost: not in the manifest, no marker, no plane listed at it.
    folder = _folder(tmp_path / "run", hours=(0, 1, 2, 3, 4))
    m = _manifest(folder)
    m["hours"] = m["hoursWhole"] = [0, 1, 3, 4]
    for row in m["planes"].values():
        row["bytes"].pop("2", None)
    _write_manifest(folder, m)
    (folder / "hours" / "002.json").unlink()
    assert _check(folder) == ["hours missing: F002 (the manifest lists F000-F001, F003-F004)"]
    # An hour asked for that the folder does not hold.
    folder = _folder(tmp_path / "run2")
    assert _check(folder, hours="0-6") == ["hours missing: F004-F006 asked for and not in the manifest "
                                           "(it lists F000-F003)"]
    # A complete run whose manifest ends before the forecast does.
    m = _manifest(folder)
    m["run"]["forecastHours"] = 5
    _write_manifest(folder, m)
    assert _check(folder) == ["hours missing: F004-F005 (the run is complete to F005 and the manifest ends at F003)"]
    # One product's hole in the time bar, and a listed hour with no marker.
    folder = _folder(tmp_path / "run3")
    m = _manifest(folder)
    del m["planes"]["refl"]["bytes"]["2"]
    _write_manifest(folder, m)
    (folder / "hours" / "003.json").unlink()
    problems = _check(folder)
    assert "refl: hours missing: no plane at F002 after its first hour F001" in problems
    assert any(p.startswith("hours/003.json: the hour's marker is missing") for p in problems)
    # A plane the manifest lists at an hour that is not on disk.
    folder = _folder(tmp_path / "run4")
    (folder / "planes" / "t2" / "001.wpk").unlink()
    assert any(p.startswith("planes/t2/001.wpk: missing") for p in _check(folder))
    # A step of three hours is a run's step, not a hole.
    assert _check(_folder(tmp_path / "run5", hours=(0, 3, 6, 9))) == []


def test_a_published_key_never_gets_new_bytes(tmp_path):
    """The same codes packed again (another deflate level, as another packer would) under a key the bucket already
    holds: refused. The manifest and the hour markers may change (a product dropped rewrites only them); a new key
    is sent; an identical one is not."""

    folder = _folder(tmp_path / "run")
    bucket = tmp_path / "bucket"
    shutil.copytree(folder, bucket)
    again = _wpk(_field(100 * 1 + len("t2"), "continuous"), level=1)
    assert again != (folder / "planes" / "t2" / "001.wpk").read_bytes()
    (folder / "planes" / "t2" / "001.wpk").write_bytes(again)
    m = _manifest(folder)
    m["planes"]["t2"]["bytes"]["1"] = len(again)
    m["run"]["name"] = "renamed"
    _write_manifest(folder, m)
    (folder / "hours" / "001.json").write_text(json.dumps({"schema": "gpuwm-hex.tiles-hour/v1", "hour": 1,
                                                           "whole": True, "products": []}))
    (folder / "planes" / "t2" / "004.wpk").write_bytes(again)  # a new key, not in the manifest: sent, harmless
    assert _check(folder) == []
    problems, facts = gc.check_published(folder, gc.read_listing(bucket), stage="before")
    assert len(problems) == 1 and problems[0].startswith("planes/t2/001.wpk: a changed key: published with other "
                                                         "bytes"), problems
    # Without the changed tile, the markers and manifest that changed are sent, the manifest last.
    shutil.copyfile(bucket / "planes" / "t2" / "001.wpk", folder / "planes" / "t2" / "001.wpk")
    problems, facts = gc.check_published(folder, gc.read_listing(bucket), stage="before")
    assert problems == [] and facts["plan"]["send"] == ["planes/t2/004.wpk", "hours/001.json"]
    assert facts["plan"]["changed_mutable"] == ["hours/001.json", "manifest.json"]
    # A style or the cell file is a published key too.
    (folder / "cells.wcc").write_bytes(b"WCC3" + bytes(61))
    problems, _ = gc.check_published(folder, gc.read_listing(bucket), stage="before")
    assert len(problems) == 1 and problems[0].startswith("cells.wcc: a changed key"), problems


def test_the_levels_index_may_be_rewritten_and_its_planes_may_not(tmp_path):
    """A folder with the native levels (store_levels): its index and caption are rewritten as hours arrive and go
    after the tiles; a level plane is written once."""

    folder = _folder(tmp_path / "run")
    (folder / "levels" / "theta" / "000").mkdir(parents=True)
    (folder / "levels" / "theta" / "000" / "l001.wcp").write_bytes(b"WCP1" + bytes(20))
    (folder / "levels" / "index.json").write_text('{"hoursWhole": [0]}')
    (folder / "levels" / "caption.json").write_text("{}")
    m = _manifest(folder)
    m["levels"] = "levels/index.json"
    _write_manifest(folder, m)
    assert _check(folder) == []
    bucket = tmp_path / "bucket"
    shutil.copytree(folder, bucket)
    (folder / "levels" / "index.json").write_text('{"hoursWhole": [0, 1]}')
    problems, facts = gc.check_published(folder, gc.read_listing(bucket), stage="before")
    assert problems == [] and facts["plan"]["send"] == ["levels/index.json"]
    (folder / "levels" / "theta" / "000" / "l001.wcp").write_bytes(b"WCP1" + bytes(21))
    problems, _ = gc.check_published(folder, gc.read_listing(bucket), stage="before")
    assert len(problems) == 1 and problems[0].startswith("levels/theta/000/l001.wcp: a changed key"), problems
    assert gc.upload_order(["levels/index.json", "hours/000.json", "planes/t2/000.wpk", "manifest.json"]) == [
        "planes/t2/000.wpk", "hours/000.json", "levels/index.json"]
    # The index the manifest names must be there, in the folder and in the bucket.
    (folder / "levels" / "index.json").unlink()
    assert _check(folder) == ["levels/index.json: the levels index the manifest names is missing"]
    (bucket / "levels" / "index.json").unlink()
    problems, _ = gc.check_published(bucket, gc.read_listing(bucket), stage="after")
    assert problems == ["levels/index.json: named by the bucket's manifest and not in the bucket"], problems


def test_after_upload_a_checksum_mismatch_or_a_missing_key_is_refused(tmp_path):
    folder = _folder(tmp_path / "run")
    bucket = tmp_path / "bucket"
    shutil.copytree(folder, bucket)
    body = bytearray((bucket / "planes" / "refl" / "002.wpk").read_bytes())
    body[-5] ^= 0xFF  # same size, other bytes: only the checksum sees it
    (bucket / "planes" / "refl" / "002.wpk").write_bytes(bytes(body))
    (bucket / "marks" / "t2~c0" / "001.json.gz").unlink()
    problems, facts = gc.check_published(folder, gc.read_listing(bucket), stage="after")
    assert facts["same"] == len(gc.folder_files(folder)) - 2
    assert any(p.startswith("planes/refl/002.wpk: checksum mismatch: the bucket holds") for p in problems), problems
    assert "marks/t2~c0/001.json.gz: not in the bucket" in problems and len(problems) == 2
    # A multipart ETag is not an MD5: refused, not trusted.
    listing = gc.read_listing(folder)
    listing["planes/t2/000.wpk"] = ("0123abcd-2", listing["planes/t2/000.wpk"][1])
    problems, _ = gc.check_published(folder, listing, stage="files")
    assert problems == ["planes/t2/000.wpk: the bucket's ETag 0123abcd-2 is not an MD5 (a multipart upload); its "
                        "bytes cannot be compared"]
    # The bucket's stages are refused without the bucket.
    with pytest.raises(gc.GlobeCheckError, match="--published"):
        gc.run_globe_check(_args(folder, stage="after"))


def test_a_json_listing_reads_as_the_bucket(tmp_path):
    """S3's own listing rows (Key under the run's prefix, a quoted ETag, Size), as an uploader writes them."""

    folder = _folder(tmp_path / "run")
    prefix = "globe/tiles/2026112512/"
    rows = [{"Key": prefix + rel, "ETag": f'"{etag}"', "Size": size}
            for rel, (etag, size) in gc.read_listing(folder).items()]
    (tmp_path / "listing.json").write_text(json.dumps({"prefix": prefix, "objects": rows}))
    listing = gc.read_listing(tmp_path / "listing.json")
    assert listing == gc.read_listing(folder)
    (tmp_path / "bare.json").write_text(json.dumps(rows))
    assert gc.read_listing(tmp_path / "bare.json", prefix) == listing
    assert gc.check_published(folder, listing, stage="after")[0] == []


def test_the_folder_must_be_the_profiles_set_when_one_is_named(tmp_path, monkeypatch):
    from woof.hex import store_tiles

    table = tmp_path / "profiles.json"
    table.write_text(json.dumps({"schema": store_tiles.GLOBE_PROFILES_SCHEMA, "profiles": {
        "two": {"products": ["t2", "refl"], "default_layer": "t2"},
        "three": {"products": ["t2", "refl", "sbcape"], "default_layer": "refl"}}}))
    monkeypatch.setattr(store_tiles, "GLOBE_PROFILES_TABLE", table)
    folder = _folder(tmp_path / "run")
    assert _check(folder, profile="two") == []
    assert _check(folder, profile="three") == [
        "profile three: the folder lists 2 products, the profile 3; not in the folder: sbcape",
        "profile three: the run opens on t2, the profile on refl"]


def test_a_profile_that_leaves_blank_fills_out_drops_them_from_the_hour_before_it_is_installed(tmp_path):
    """The tile writer's half (store_tiles, a profile with leave_out_blank_fills): a product whose fill is one code
    over the whole Earth at this hour leaves the hour with the planes only it draws; a product sharing a plane keeps
    it; the hour then passes the gate's blank rule."""

    from woof.hex import store_tiles

    lane = _folder(tmp_path / "lane", hours=(0,))
    blank = _wpk(_field(0, "blank"))
    for plane in ("refl", "refl~c0"):
        (lane / "planes" / plane).mkdir(parents=True, exist_ok=True)
        (lane / "planes" / plane / "000.wpk").write_bytes(blank)
    m = _manifest(lane)
    m["planes"]["refl"] = dict(m["planes"]["t2"], bytes={"0": len(blank)}, style="style/refl.json")
    m["planes"]["refl~c0"] = dict(m["planes"]["t2~c0"], bytes={"0": len(blank)}, marks=False)
    m["products"][1]["planes"] = {"fill": "refl", "contours": ["refl~c0", "t2~c0"], "wind": None}
    said = store_tiles.TileJob._leave_out_blank_fills(None, lane, 0, m)
    assert said == ["refl f000: its fill refl is one code over the whole Earth (no value at this hour)"]
    assert [p["slug"] for p in m["products"]] == ["t2"]
    assert "0" not in m["planes"]["refl"]["bytes"] and "0" not in m["planes"]["refl~c0"]["bytes"]
    assert not (lane / "planes" / "refl" / "000.wpk").exists() and not (lane / "planes" / "refl~c0" / "000.wpk").exists()
    # The contour plane t2 draws too stays, with its file.
    assert m["planes"]["t2~c0"]["bytes"]["0"] and (lane / "planes" / "t2~c0" / "000.wpk").is_file()
    # A folder whose fills hold values loses nothing.
    m2 = _manifest(_folder(tmp_path / "lane2", hours=(1,)))
    assert store_tiles.TileJob._leave_out_blank_fills(None, tmp_path / "lane2", 1, m2) == []
    assert [p["slug"] for p in m2["products"]] == ["t2", "refl"]


def test_the_gate_is_a_front_door():
    from woof.hex import cli

    parser = cli.build_parser("globe-check")
    args = parser.parse_args(["globe-check", "FOLDER", "--published", "B", "--stage", "files"])
    assert args.stage == "files" and args.published == "B" and args.handler is not None
    assert parser.parse_args(["globe-check", "F"]).stage == "before"
