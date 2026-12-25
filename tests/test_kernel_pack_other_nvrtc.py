"""An install whose NVRTC is another build than the release's runs the release's kernel images.

THE BREAKAGE (3.0.19): ``pip install recast-woof "cupy-cuda13x[ctk]"``, CuPy's own line, took NVRTC 13.5.79 (PyPI, 7 Dec
2026) where ``recast-woof[gpu-cu13]`` holds 13.4.92.  No pack is built with it, so every kernel compiled at first use.  An
image is finished machine code: the card, the kernel's text and options, CuPy's switches and CuPy's headers decide
whether it is the one asked for (woof.kernel_pack.serving).
"""
from __future__ import annotations

import base64
import hashlib

import pytest

from woof import kernel_aot as aot
from woof.kernel_dependencies import include_tree_dependencies
from woof.kernel_pack import SAME_COMPILER, STANDARD_BUILDS, binding, binding_digest, serving, write

_NEWER = {"cupy": "14.3.0", "cupy_package": "cupy-cuda13x==14.3.0", "nvrtc": [13, 5],
          "nvrtc_package": "nvidia-cuda-nvrtc==13.5.79", "nvrtc_library_sha256": "5" * 64, "cache_key": "k",
          "use_ptx": False, "use_pch": False, "debug": "0"}


def _pinned(major):
    return {**STANDARD_BUILDS[major], "use_ptx": False, "use_pch": False, "debug": "0"}


def test_the_standard_builds_are_the_ones_the_packs_are_named_for():
    from woof.kernel_images import load_pins
    pinned = load_pins()["bundles"]
    for major in STANDARD_BUILDS:
        assert binding_digest(_pinned(major)) in pinned, major


@pytest.mark.parametrize("change, major", [
    ({}, 13),
    ({"cupy_package": "cupy-cuda12x==14.3.0", "nvrtc": [12, 6], "nvrtc_package": "nvidia-cuda-nvrtc-cu12==12.6.85"}, 12),
    # A system toolkit: no pip package names its NVRTC.
    ({"nvrtc_package": None}, 13),
    # A CUDA major later than any pack.
    ({"cupy_package": "cupy-cuda14x==15.0.0", "nvrtc": [14, 0]}, 13),
])
def test_another_build_is_served_by_its_majors_packs(change, major):
    identity = {**_NEWER, **change}
    served = serving(identity)
    assert binding(served) == binding(_pinned(major))
    assert served["served_install"]["nvrtc"] == identity["nvrtc"]


@pytest.mark.parametrize("change", [
    # A pack of its own, on Linux and with the Windows edition of the same library.
    {"nvrtc_library_sha256": STANDARD_BUILDS[13]["nvrtc_library_sha256"]},
    {"nvrtc_library_sha256": next(iter(SAME_COMPILER))},
    # CuPy's wheel and the NVRTC of different CUDA majors: a broken pair, named by pack_status.
    {"cupy_package": "cupy-cuda12x==14.3.0"},
    {"nvrtc": [11, 8], "cupy_package": "cupy-cuda11x==13.0.0"},
])
def test_an_identity_that_keeps_its_own_packs(change):
    identity = {**_NEWER, **change}
    assert serving(identity) == identity


def test_cupys_switches_still_decide():
    assert binding(serving({**_NEWER, "use_ptx": True})) != binding(_pinned(13))


def _install(tmp_path, runtime):
    """The header folders of one install, as CuPy's options name them: CuPy's own and the CUDA wheel's."""
    site = tmp_path / "lib" / "site-packages"
    cupy, cuda = site / "cupy" / "_core" / "include", site / "nvidia" / "cu13" / "include"
    for folder in (cupy, cuda):
        folder.mkdir(parents=True, exist_ok=True)
    (cupy / "carray.cuh").write_text("struct CArray { char* data; };\n")
    (cuda / "cuda_fp16.h").write_text(runtime)
    return cupy, cuda, ["-I" + str(cuda), "-std=c++17", "-I" + str(cupy)]


def test_the_cuda_header_folder_goes_with_the_nvrtc_and_cupys_headers_stay_matched(tmp_path, monkeypatch):
    source, blob = "#include <carray.cuh>\n", b"\x7fELFimage"
    cupy, cuda, options = _install(tmp_path, "// 13.4\n")
    row = {"module_key": "m", "arch": "sm_120", "source": source, "source_sha256": aot.source_hash(source),
           "options": options, "compile_request": None, "include_trees": include_tree_dependencies(options, {}),
           "cubin_sha256": hashlib.sha256(blob).hexdigest(), "cubin_base64": base64.b64encode(blob).decode()}
    write(tmp_path / "pack.json", _pinned(13), [row])
    monkeypatch.setattr(aot, "compiler_identity", lambda: dict(_NEWER))
    monkeypatch.setattr(aot, "portable_options", lambda options, roots=None: [str(option) for option in options])

    def ask(identity=None):
        held = aot.Pack(tmp_path / "pack.json", identity=identity)
        assert held.reason is None, held.detail
        found, reason = held.select("m", source, options, "sm_120", metadata=None)
        return reason if found is None else held.image(found)

    (cuda / "cuda_fp16.h").write_text("// 13.5\n")
    assert ask() == blob
    # The pinned build itself keeps the whole match, and CuPy's headers, which lay out a kernel's arguments, are
    # matched for every install.
    assert ask(_pinned(13)) == "header_tree_mismatch"
    (cupy / "carray.cuh").write_text("struct CArray { long shape; char* data; };\n")
    assert ask() == "header_tree_mismatch"


def test_pack_status_says_the_install_is_served_and_by_what(monkeypatch):
    monkeypatch.setattr(aot, "compiler_identity", lambda: dict(_NEWER))
    status = aot.pack_status()
    assert status["status"] == "matched" and status["served_install"]["nvrtc_package"] == "nvidia-cuda-nvrtc==13.5.79"
    assert status["identity_sha256"] == binding_digest(_pinned(13))
