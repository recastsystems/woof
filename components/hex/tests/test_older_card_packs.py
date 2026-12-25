"""Prebuilt kernels for Turing (7.5), Ampere data-centre (8.0) and Ampere (8.6) cards: one file for each family and compiler.

THE BREAKAGE (0.7.13): the packs held images for sm_89, sm_90, sm_100 and sm_120 only.  A first forecast on any other
card downloaded the 235 MB pack made for those and then compiled every kernel.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from woof.hex import assets
from woof.hex import cards
from woof.hex.cuda_backend import aot, aot_build
from woof.hex.kernel_pack import write
from test_hex_aot import row
from test_on_demand_assets import estate  # noqa: F401 - the fixture

ASKED = ("hexcore.test", "source", ["--fmad=false"])


@pytest.fixture
def card_files(estate, monkeypatch):  # noqa: F811
    """The main pack of ``estate`` with a row, and an sm_86 file beside it, both pinned and served from a folder."""
    source, name, pins, identity = estate
    older = name.replace(".json", "-sm_86.json")
    for file, arch in ((name, "sm_120"), (older, "sm_86")):
        write(source / file, identity, [row(arch)])
        pins["assets"][file] = {"kind": "kernel-pack", "compiler": identity, "bytes": (source / file).stat().st_size,
                                "sha256": hashlib.sha256((source / file).read_bytes()).hexdigest(),
                                "select": {"nvrtc_major": 13, **({"architecture": arch} if file == older else {})}}
    assets.PINS.write_text(json.dumps(pins))
    monkeypatch.setenv(assets.FROM_ENV, str(source))
    return name, older, identity


def _cards(monkeypatch, *architectures):
    monkeypatch.setattr(cards, "installed_architectures", lambda: architectures)


def test_an_older_card_fetches_its_own_file_only(card_files, monkeypatch, capsys):
    name, older, identity = card_files
    _cards(monkeypatch, "sm_86")
    pack = aot.Pack(identity=identity)
    assert pack.select(*ASKED, "sm_86")[1] is None
    assert [p.name for p in (assets.cache_root() / "assets").glob("*/kernel-pack*.json") if p.parent.name != "receipts"] == [older]
    assert f"prebuilt kernels for this card (sm_86): {older}" in capsys.readouterr().err


def test_a_machine_with_both_kinds_of_card_loads_both(card_files, monkeypatch):
    _, _, identity = card_files
    _cards(monkeypatch, "sm_120", "sm_86")
    pack = aot.Pack(identity=identity)
    assert pack.select(*ASKED, "sm_86")[1] is None and pack.select(*ASKED, "sm_120")[1] is None


def test_an_older_card_without_a_file_says_its_kernels_compile(card_files, monkeypatch, capsys):
    name, _, identity = card_files
    _cards(monkeypatch, "sm_75")
    assert aot.Pack(identity=identity).select(*ASKED, "sm_75") == (None, "pack_missing")
    said = capsys.readouterr().err
    assert "no prebuilt kernels for this card (sm_75)" in said and "compile on first use" in said
    assert not list((assets.cache_root() / "assets").glob("*/" + name))


def test_other_cards_read_the_main_pack_and_never_an_older_cards_file(card_files, monkeypatch):
    name, _, identity = card_files
    for held in ((), ("sm_120",), ("sm_130",)):
        _cards(monkeypatch, *held)
        assert aot.Pack(identity=identity)._architectures == {"sm_120"}
    assert assets.compatible_pack(identity)[0] == name


def test_the_builder_makes_the_main_pack_or_one_older_card(tmp_path):
    with pytest.raises(ValueError, match="sm_75, sm_80, sm_86"):
        aot_build.build(tmp_path / "p.json", entries=[], architectures=("sm_89",))
    with pytest.raises(ValueError, match="sm_75, sm_80, sm_86"):
        aot_build.build(tmp_path / "p.json", entries=[], architectures=("sm_75", "sm_86"))


def test_an_older_cards_file_holds_the_kernels_of_default_runs(tmp_path, monkeypatch):
    asked = []

    def rows(package_root=None, *, numerics="strict", **_):
        asked.append(numerics)
        return []
    monkeypatch.setattr(aot_build, "inventory", rows)
    monkeypatch.setattr(aot_build, "compiler_identity", lambda: {"nvrtc": [13, 4]})
    monkeypatch.setattr("woof.hex.kernel_pack.write", lambda *a, **k: {})
    for cards, modes in ((("sm_86",), {"fast"}), (aot.ARCHITECTURES, {"strict", "fast"})):
        asked.clear()
        try:
            aot_build.build(tmp_path / "p.json", architectures=cards)
        except (KeyError, ValueError, TypeError):       # an empty list makes no file; what was asked is the point
            pass
        assert set(asked) == modes


def test_the_older_cards_files_are_pinned_beside_the_main_packs(tmp_path):
    compiler = {"cupy": "14.2.0", "nvrtc": [13, 4], "cupy_package": "c", "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92",
                "nvrtc_library_sha256": "f" * 64, "cache_key": "k", "use_ptx": False, "use_pch": False, "debug": "0"}
    main, older, out = tmp_path / "main", tmp_path / "older", tmp_path / "pins.json"
    write(main / "kernel-pack-cuda13.4.json", compiler, [row("sm_89")])
    write(older / "kernel-pack-cuda13.4-sm_86.json", compiler, [row("sm_86")])
    common = ["--output", str(out), "--tag", "kernel-packs-vT"]
    assert assets.main(["pin", "--from", str(main), *common]) == 0
    first = json.loads(out.read_text())["assets"]["kernel-pack-cuda13.4.json"]
    assert assets.main(["pin", "--from", str(older), "--keep-others", *common]) == 0
    pinned = json.loads(out.read_text())["assets"]
    assert pinned["kernel-pack-cuda13.4.json"] == first
    assert pinned["kernel-pack-cuda13.4-sm_86.json"]["select"] == {"nvrtc_major": 13, "architecture": "sm_86"}
    # A file whose name and images disagree is never pinned.
    (older / "kernel-pack-cuda13.4-sm_86.json").rename(older / "kernel-pack-cuda13.4-sm_75.json")
    with pytest.raises(assets.AssetError, match="not what its name says"):
        assets.main(["pin", "--from", str(older), "--keep-others", *common])


def test_every_pinned_older_card_file_has_its_two_siblings():
    held = {}
    for name, pin in assets.load_pins()["assets"].items():
        card = pin.get("select", {}).get("architecture")
        if card:
            assert name.endswith(f"-{card}.json"), name
            held.setdefault(name.rsplit("-", 1)[0], set()).add(card)
    if not held:
        pytest.skip("the older cards' files are built and pinned after the main packs (build_kernel_packs.py --older-cards)")
    assert all(cards_ == set(aot.OLDER_ARCHITECTURES) for cards_ in held.values()), held
