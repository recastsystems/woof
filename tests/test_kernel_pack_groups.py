"""Kernel images compressed in groups (woof.kernel_pack, schema v2): the same images, about half the bytes.

The breakage this prevents (3.0.16): the default doors' images, each compressed alone, outgrew the two companion
wheels (PyPI's 100 MB file limit), and what does not fit is compiled by every fresh install at its first run.
A group is one point of failure for many images, so each way one can be wrong is refused by name here, and the
kernels it held compile instead.
"""
from __future__ import annotations

import base64
import hashlib
import json
import lzma
import random

import pytest

from woof import kernel_pack

IDENTITY = {"cupy": "test", "nvrtc": [13, 4]}


def _image(kernel, tier, arch, size=60_000):
    """An image like a cubin: the tiers of one kernel share nearly all their bytes, compress alone, and differ early,
    so their compressed streams have nothing in common."""
    draw = random.Random(kernel + arch)
    words = [draw.randbytes(8) for _ in range(200)]
    body = b"".join(draw.choice(words) for _ in range(size // 8))
    return b"\x7fELF" + f"tier {tier} ".encode() + b".text." + kernel.encode() + b"\0" + body


def _row(kernel, tier, arch):
    blob = _image(kernel, tier, arch)
    source = f"{kernel} {tier}"
    return {"module_key": "cupy.cache." + hashlib.sha256(source.encode()).hexdigest(), "arch": arch,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "options": ["--fmad=false"],
            "cubin_sha256": hashlib.sha256(blob).hexdigest(), "compile_seconds": 1.0 + tier,
            "cubin_xz_base64": base64.b64encode(lzma.compress(blob)).decode("ascii")}


@pytest.fixture
def rows():
    return [_row(kernel, tier, arch) for kernel in ("advect", "sound", "snow") for tier in range(4)
            for arch in ("sm_89", "sm_120")]


@pytest.fixture(autouse=True)
def own_caches(tmp_path, monkeypatch):
    from woof import kernel_aot
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    monkeypatch.delenv("WOOF_AOT", raising=False)
    kernel_pack._GROUPS.clear(), kernel_pack._UNPACKED.clear(), kernel_pack._GROUP_LOCKS.clear()
    monkeypatch.setattr(kernel_aot, "_WARNED", set())
    yield
    kernel_pack._GROUPS.clear(), kernel_pack._UNPACKED.clear(), kernel_pack._GROUP_LOCKS.clear()


def _rewritten(path, change):
    """The pack at ``path`` with its decoded document changed by ``change``, as a damaged file would read."""
    document = json.loads(lzma.decompress(path.read_bytes()))
    change(document)
    path.write_bytes(lzma.compress(json.dumps(document).encode("utf-8")))
    return document


def test_a_grouped_pack_holds_the_same_images_in_about_half_the_bytes(tmp_path, rows):
    alone, grouped = tmp_path / "v1.json.xz", tmp_path / "v2.json.xz"
    kernel_pack.write(alone, IDENTITY, rows)
    kernel_pack.write(grouped, IDENTITY, rows, grouped=True)
    back = kernel_pack.read(grouped, IDENTITY)
    assert [kernel_pack.image(row) for row in back] == [kernel_pack.image(row) for row in rows]
    assert all("cubin_xz_base64" not in row and row["cubin_sha256"] == old["cubin_sha256"]
               for row, old in zip(back, rows))
    assert grouped.stat().st_size < 0.5 * alone.stat().st_size
    # A build that reuses a grouped pack writes v1 rows again, the same ones.
    kernel_pack.write(tmp_path / "again.json.xz", IDENTITY, back)
    assert kernel_pack.read(tmp_path / "again.json.xz", IDENTITY) == rows


def test_reading_one_image_unpacks_its_own_group_and_no_other(tmp_path, rows, monkeypatch):
    monkeypatch.setattr(kernel_pack, "GROUP_RAW_BYTES", 130_000)        # two images a group
    path = tmp_path / "v2.json.xz"
    kernel_pack.write(path, IDENTITY, rows, grouped=True)
    back = kernel_pack.read(path, IDENTITY)
    kernel_pack.image(back[0])
    (held,) = kernel_pack._UNPACKED.values()
    assert len(held) <= 130_000
    for arch in ("sm_89", "sm_120"):                                    # no group mixes two cards' images
        mine = {row["cubin_group"]["sha256"] for row in back if row["arch"] == arch}
        assert mine.isdisjoint(row["cubin_group"]["sha256"] for row in back if row["arch"] != arch)
    monkeypatch.setattr(kernel_pack, "GROUP_CACHE_BYTES", 300_000)      # what is kept for the next image is bounded
    for row in back:
        assert hashlib.sha256(kernel_pack.image(row)).hexdigest() == row["cubin_sha256"]
        assert sum(map(len, kernel_pack._UNPACKED.values())) <= 300_000


def test_the_default_doors_images_share_no_group_with_the_rest(tmp_path, rows):
    path = tmp_path / "v2.json.xz"
    door = {row["module_key"] for row in rows[::5]}
    kernel_pack.write(path, IDENTITY, rows, grouped=True, first=lambda row: row["module_key"] in door)
    back = kernel_pack.read(path, IDENTITY)
    doors = {row["cubin_group"]["sha256"] for row in back if row["module_key"] in door}
    assert doors.isdisjoint(row["cubin_group"]["sha256"] for row in back if row["module_key"] not in door)


def _flip(text):
    middle = len(text) // 2
    return text[:middle] + ("A" if text[middle] != "A" else "B") + text[middle + 1:]


def _short_but_whole(document, name):
    """The group replaced by one that is sound in itself and holds fewer images than its rows say."""
    packed = lzma.compress(lzma.decompress(base64.b64decode(document["groups"].pop(name)))[:1000])
    key = hashlib.sha256(packed).hexdigest()
    document["groups"][key] = base64.b64encode(packed).decode("ascii")
    for entry in document["entries"]:
        if entry["arguments"]["cubin_group"]["sha256"] == name:
            entry["arguments"]["cubin_group"]["sha256"] = key
            entry["sha256"] = kernel_pack.digest(entry["arguments"])


@pytest.mark.parametrize("damage, said", [
    (lambda document, name: document["groups"].update({name: _flip(document["groups"][name])}), "is damaged"),
    (lambda document, name: document["groups"].update({name: document["groups"][name][:-400]}), "is damaged"),
    (lambda document, name: document["groups"].pop(name), "is not in its pack"),
    (_short_but_whole, "is short"),
], ids=["damaged", "truncated", "missing", "short"])
def test_a_bad_group_is_refused_by_name_and_its_kernels_compile(tmp_path, rows, capsys, damage, said):
    from woof.kernel_aot import Pack
    path = tmp_path / "v2.json.xz"
    kernel_pack.write(path, IDENTITY, rows, grouped=True)
    bad = kernel_pack.read(path, IDENTITY)[0]["cubin_group"]["sha256"]
    kernel_pack._GROUPS.clear()
    _rewritten(path, lambda document: damage(document, bad))
    held = Pack(path, identity=IDENTITY)
    assert held.reason is None
    served = {arch: [held.image(row) is not None for row in held.rows if row["arch"] == arch]
              for arch in ("sm_89", "sm_120")}
    if said == "is short":                      # an image that still lies whole in the short group is served
        assert not all(served["sm_89"])
    else:
        assert not any(served["sm_89"])
    assert all(served["sm_120"])                # the other group is untouched
    row = [row for row in held.rows if row["arch"] == "sm_89"][-1]
    # The run's own route answers "no image" with a reason, which is what makes the caller compile.
    assert held.load(None, tmp_path, row["module_key"], _source_of(row, rows), ["--fmad=false"], "sm_89") \
        == (None, "cubin_digest_mismatch", None)
    err = capsys.readouterr().err
    assert said in err and "compile through NVRTC" in err
    assert err.count("kernel image group") == 1         # once, however many images the group held
    if said != "is short":
        assert f"kernel image group {bad[:16]} {said}" in err


def _source_of(row, rows):
    for kernel in ("advect", "sound", "snow"):
        for tier in range(4):
            if hashlib.sha256(f"{kernel} {tier}".encode()).hexdigest() == row["source_sha256"]:
                return f"{kernel} {tier}"
    raise AssertionError("no such row")


def test_an_image_that_is_not_its_rows_own_is_never_served(tmp_path, rows):
    """The group unpacks and the place exists, but the bytes are another image's: the row's own SHA-256 decides."""
    from woof.kernel_aot import Pack
    path = tmp_path / "v2.json.xz"
    kernel_pack.write(path, IDENTITY, rows, grouped=True)

    def swap(document):
        one, two = [entry for entry in document["entries"] if entry["arguments"]["arch"] == "sm_89"][:2]
        one["arguments"]["cubin_group"] = two["arguments"]["cubin_group"]
        one["sha256"] = kernel_pack.digest(one["arguments"])

    _rewritten(path, swap)
    held = Pack(path, identity=IDENTITY)
    mine = [row for row in held.rows if row["arch"] == "sm_89"]
    assert held.image(mine[0]) is None and held.image(mine[1]) is not None


def test_an_engine_before_the_grouped_form_refuses_the_pack_by_its_schema(tmp_path, rows):
    """3.0.15 and older accept ``gpuwm.kernel-pack/v1`` only, so a grouped pack must never carry that name."""
    path = tmp_path / "v2.json.xz"
    kernel_pack.write(path, IDENTITY, rows, grouped=True)
    assert json.loads(lzma.decompress(path.read_bytes()))["schema"] == "gpuwm.kernel-pack/v2"
    kernel_pack.write(path, IDENTITY, rows)
    assert json.loads(lzma.decompress(path.read_bytes()))["schema"] == "gpuwm.kernel-pack/v1"


def test_the_wheel_share_is_cut_to_the_files_own_size_with_the_doors_whole(tmp_path, rows):
    from tools.build_firstrun_pack import fitted, request_key
    path, whole = tmp_path / "share.json.xz", tmp_path / "whole.json.xz"
    kernel_pack.write(whole, IDENTITY, rows, grouped=True)
    doors = {request_key(row) for row in rows if row["module_key"] == rows[0]["module_key"]}
    limit = int(whole.stat().st_size * 0.7)
    kept = fitted(rows, limit, doors, path, IDENTITY)
    assert path.stat().st_size <= limit and 0 < len(kept) < len(rows)
    assert doors <= {request_key(row) for row in kernel_pack.read(path, IDENTITY)}
    with pytest.raises(SystemExit, match="default doors' images alone"):
        fitted(rows, 20_000, doors, path, IDENTITY)
