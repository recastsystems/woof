"""Ready-made kernels for cards of compute capability 7.5, 8.0 and 8.6, and for Windows.

The breakage (3.0.19): the packs held images for sm_89, sm_90, sm_100 and sm_120 only and were bound to the Linux compiler
library.  An Ampere card (8.6) downloaded the whole pack, was told its kernels load from it, and compiled every one; no pack
ever served a Windows install.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from test_kernel_images import IDENTITY, _row, staged  # noqa: F401 - the fixture

ASKED = ("source", ["--fmad=false"])


@pytest.fixture
def card_file(staged, monkeypatch):  # noqa: F811
    """The release folder of ``staged`` with an sm_86 file beside the whole pack, both pinned."""
    from woof import kernel_images
    from woof.kernel_pack import binding_digest, write
    name = "gpuwm-kernel-images-v0-test-sm_86.json.xz"
    write(staged.parent / name, IDENTITY, [{**_row("cupy.cache.whole"), "arch": "sm_86"}])
    data = (staged.parent / name).read_bytes()
    pins = kernel_images.pins_path()
    document = json.loads(pins.read_text())
    document["older_cards"] = [{"identity_sha256": binding_digest(IDENTITY), "architecture": "sm_86", "filename": name,
                                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}]
    pins.write_text(json.dumps(document))
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", str(staged.parent))
    return staged.parent / name


def _cards(monkeypatch, *architectures):
    monkeypatch.setattr("woof.cards.installed_architectures", lambda: architectures)


def test_an_older_card_loads_its_own_file_and_not_the_pack_of_the_other_cards(card_file, staged, monkeypatch, capsys):  # noqa: F811
    from woof.kernel_aot import Pack
    _cards(monkeypatch, "sm_86")
    held = Pack()
    assert held.reason is None
    assert held.select("cupy.cache.whole", *ASKED, "sm_86")[1] is None
    said = capsys.readouterr().err
    assert card_file.name in said and staged.name not in said


def test_a_machine_with_an_older_and_a_newer_card_loads_both(card_file, monkeypatch):
    from woof.kernel_aot import Pack
    _cards(monkeypatch, "sm_120", "sm_86")
    held = Pack()
    for card in ("sm_86", "sm_120"):
        assert held.select("cupy.cache.whole", *ASKED, card)[1] is None, card


def test_an_older_card_without_a_file_says_its_kernels_compile(staged, monkeypatch, capsys):  # noqa: F811
    from woof.kernel_aot import Pack
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", str(staged.parent))
    _cards(monkeypatch, "sm_75")
    assert Pack().select("cupy.cache.whole", *ASKED, "sm_75") == (None, "architecture_mismatch")
    said = capsys.readouterr().err
    assert "no ready-made kernels for this card (sm_75)" in said and "compile at first use" in said
    assert staged.name not in said


def test_the_first_run_line_asks_for_this_card(card_file, monkeypatch):
    from woof import kernel_compile_notice as notice
    def state(capability):
        return notice.KernelCacheState(reason=notice.COLD_CACHE, compute_capability=capability, entries=0,
                                       entries_for_capability=0, undecodable=0, architectures={})
    assert "load from the prebuilt images (" + card_file.name in state("86").notice
    assert "compiling GPU kernels" in state("75").notice and state("75").compiling
    assert "load from the prebuilt images" in state("120").notice


def test_a_windows_compiler_library_is_known_as_the_linux_one_of_its_release():
    from woof.kernel_images import load_pins
    from woof.kernel_pack import SAME_COMPILER, binding_digest
    windows = {"nvrtc": [13, 4], "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92", "cupy_package": "cupy-cuda13x==14.3.0",
               "nvrtc_library_sha256": "c92027e5eae58b6f272cafb438bf59b55deb02bd326b183956e84e0a180dbd14",
               "use_ptx": False, "use_pch": False, "debug": "0"}
    assert binding_digest(windows) in load_pins()["bundles"]
    twelve = {**windows, "nvrtc": [12, 9], "nvrtc_package": "nvidia-cuda-nvrtc-cu12==12.9.86",
              "cupy_package": "cupy-cuda12x==14.3.0",
              "nvrtc_library_sha256": "0cc63349fedffeec1660b30955e8028b6e4e4c26cf1e41c56dc4569fd5eca82c"}
    assert binding_digest(twelve) in load_pins()["bundles"]
    # A library no row names stays its own compiler.
    assert binding_digest({**windows, "nvrtc_library_sha256": "0" * 64}) not in load_pins()["bundles"]
    assert not set(SAME_COMPILER) & set(SAME_COMPILER.values())


def test_windows_include_folders_are_written_as_the_packs_write_them(monkeypatch):
    import os

    from woof.kernel_aot import portable_options
    monkeypatch.setattr(os, "sep", "\\")
    asked = [r"-IC:\env\Lib\site-packages\cupy\_core\include", "--std=c++17"]
    assert portable_options(asked, roots=(r"C:\env\Lib\site-packages",)) == ["-I@SITE@/cupy/_core/include", "--std=c++17"]


def test_header_folders_are_read_in_the_spelling_order_of_linux(tmp_path):
    from woof.compiler_metadata import _digest
    from woof.kernel_dependencies import include_tree_dependencies
    for name in ("beta.h", "Alpha.h", "a/z.h", "Z/a.h"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(name.encode())
    rows = [(name, hashlib.sha256(name.encode()).hexdigest()) for name in ("Alpha.h", "Z/a.h", "a/z.h", "beta.h")]
    assert include_tree_dependencies([f"-I{tmp_path}"], {}) == [{"tree_sha256": _digest(rows)}]


def test_the_builder_takes_recordings_of_its_cuda_major_from_any_environment(tmp_path):
    from woof.kernel_pack import write
    from tools.build_older_card_packs import requests
    folder = "/opt/someone/env/lib/python3.12/site-packages"
    for major in (12, 13):
        write(tmp_path / f"run{major}" / "rec-1.json", {"nvrtc": [major, 4]},
              [{"source": f"text {major}", "options": [f"-I{folder}/cupy/_core/include"]}])
    [entry] = requests([tmp_path], {"nvrtc": [13, 2]})
    assert entry == {"source": "text 13", "options": ["-I@SITE@/cupy/_core/include"]}


def test_every_pinned_older_card_file_belongs_to_a_whole_pack():
    from woof.kernel_aot import OLDER_ARCHITECTURES
    from woof.kernel_images import load_pins
    pins = load_pins()
    if not pins["cards"]:
        pytest.skip("the older cards' files are built and pinned after the whole packs (tools/build_older_card_packs.py)")
    assert {key for key, _card in pins["cards"]} <= set(pins["bundles"])
    for key in {key for key, _card in pins["cards"]}:
        assert {card for held, card in pins["cards"] if held == key} == set(OLDER_ARCHITECTURES)
