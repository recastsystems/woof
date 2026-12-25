"""The hex kernel packs name the engine's header folders ``gpuwm/...``; an installed WOOF asks with ``woof/...``.

THE BREAKAGE THIS PREVENTS (1.2.11): 25 kernels for each card family were in the pack and compiled at first use all the same."""
import hashlib
import json
import os
import re
from pathlib import Path

import pytest

import woof
from woof.hex.cuda_backend import aot

ROOT = Path(woof.__file__).resolve().parent
#: The header files those kernels read, as they were when gpuwm-hex 0.8.0's packs were built (gpuwm 3.1.0).
HEADERS = {
    "core/kernels/glibc_flt32.cuh":
        "a8676c8fe5c52073cdb730bb615f71e728ae8e5f1497a74f543476c4aa94e4cb",
    "core/kernels/glibc_flt64.cuh":
        "a14aff39d4acc74d9c782726d17d0bf7ef726c40235ddeb86d6a1a0bd7c4fcb8",
    "core/kernels/tempo325/tempo_cloud_ml.cuh":
        "c75d39049836b1709d178d149b5ff6d60de6f51d9e41f0b1635401598573656a",
    "core/kernels/tempo325/tempo_column.cuh":
        "e0d22b40e43047d98bf7ae3522aaf3c648f5b1ed58ec0e2254a13515a1ed851a",
    "core/kernels/tempo325/tempo_common.cuh":
        "aec028c87632271e2bc78d99157e33b7bc321154ad8c6de06e90f07aee20190a",
    "core/kernels/tempo325/tempo_diags.cuh":
        "d2df215b33c66da59eb47fe04956c6eba2b67099b2addc4cd25e8e709e78eee5",
    "core/kernels/tempo325/tempo_processes.cuh":
        "2659ebd9a4a4d9ee55edbcb157a2441e8a8efc10e3e77682388bfcbc38755a63",
}


def _rows(name):
    rows = json.loads((ROOT / "hex" / "data" / name).read_text(encoding="utf-8"))
    return [row for row in rows if any("@SITE@/gpuwm/" in str(option) for option in row["options"])]


def _read(text, folder, seen):
    for name in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)[">]', text, re.MULTILINE):
        path = Path(os.path.normpath(folder / name))
        if path.is_file() and path not in seen:
            seen.add(path)
            for inside in {folder, path.parent}:
                _read(path.read_text(encoding="utf-8"), inside, seen)
    return seen


@pytest.mark.parametrize("name", ["compiler-recipes.json", "compiler-recipes-cuda12.json"])
def test_a_request_from_this_install_has_the_name_the_pack_holds(name):
    site = "/env/lib/python3.12/site-packages"
    rows = _rows(name)
    assert len(rows) == 25
    for row in rows:
        here = aot.local_options(row["options"], roots=(site,))
        assert not [option for option in here if "/gpuwm/" in option or "@SITE@" in option]
        assert [option for option in here if option.startswith("-I" + site + "/woof/core/kernels")]
        assert aot.portable_options(here, roots=(site,)) == row["options"]


@pytest.mark.parametrize("name", ["compiler-recipes.json", "compiler-recipes-cuda12.json"])
def test_the_headers_are_the_ones_the_packs_were_built_with(name):
    """The pack's image is taken by the kernel's own text and options; what it includes is held here."""
    seen = set()
    for row in _rows(name):
        folder = next(str(option) for option in row["options"] if "@SITE@/gpuwm/" in str(option)).split("@SITE@/gpuwm/")[1]
        _read(row["source"], ROOT / folder, seen)
    found = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in seen}
    assert found == HEADERS


def test_other_folders_keep_their_names():
    site = "/env/lib/python3.12/site-packages"
    asked = [f"-I{site}/cupy/_core/include", f"-I{site}/woof_data/include", "-I/opt/woof/include", "--std=c++17"]
    assert aot.portable_options(asked, roots=(site,)) == [
        "-I@SITE@/cupy/_core/include", "-I@SITE@/woof_data/include", "-I/opt/woof/include", "--std=c++17"]


def _radiation():
    from woof.core import ice_size
    return ice_size.gfs_v17_source((ROOT / "core" / "kernels" / "gfs_rrtmgp_fast.cu").read_text(encoding="utf-8"))


def _tempo_adjoint():
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast
    return tempo325_ad_fast._DRIVERS_CUH


def _wave_drag():
    from woof.hex.mpasphys import ugwp_ngw_v842
    return ugwp_ngw_v842.CUDA_SOURCE


#: Kernel text WOOF puts together in Python, and its sum in gpuwm 3.1.0 and gpuwm-hex 0.8.0, from which the packs were built.
OWN_TEXTS = {
    _radiation: "f40bb7922e8d",
    _tempo_adjoint: "2de4f8304287ff1c27dcdf1d878ae8913e140bec83d54037b54b3559c8e18d31",
    _wave_drag: "5d1fbfbf128fe5d13c189e80fa4015b1182d862031b17bc535e293a2c8f10aff",
}


@pytest.mark.parametrize("text", OWN_TEXTS, ids=lambda text: text.__name__.strip("_"))
def test_kernel_text_put_together_here_is_the_packs_to_the_last_comment(text):
    """A pack is asked by the sum of the whole text: another dash in a comment, and a first start compiled the kernel."""
    assert hashlib.sha256(text().encode()).hexdigest().startswith(OWN_TEXTS[text])


def test_the_fast_tempo_text_is_the_packs():
    from woof.core.tempo_gfs_fast import gfs_fast_fingerprint
    assert gfs_fast_fingerprint() == "034a6d7bc5a9b6e8"
