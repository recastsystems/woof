"""CuPy 14.3: woof names its kernel compiler, binds CuPy's cached-route calls and finds its shipped images.

THE BREAKAGE THIS PREVENTS (17 Dec 2026).  CuPy 14.3.0 reached PyPI with the private
``cupy.cuda.compiler._get_cupy_cache_key`` removed (it keys each kernel by the header groups its source includes,
``cupy._core._header_cache_keys``) and ``extra_source`` gone from ``_compile_with_cache_cuda``.  woof read that
function for its compiler identity, so a fresh install that took 14.3.0 could not name its compiler, used none of
the shipped first-run images and compiled every kernel (a 3 km HRRR ``woof go`` on an RTX 5090: start state 153 s,
222 kernel-cache files); 3.0.17 capped the GPU extras below 14.3 instead.  The shipped packs were also named and
checked by the whole identity, CuPy's release included, so no 14.3 install could read them even with the
identity fixed, and two copies did not fit the companion wheels.

Each test here fails on 3.0.17's code.  These run without a card; tests/test_kernel_cupy143_entries.py checks the
cache-key form against the CuPy that is installed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import lzma
import sys
import types

import pytest

from woof import kernel_aot, kernel_pack

_NVRTC = {"nvrtc": [13, 4], "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92",
          "nvrtc_library_sha256": "d8f82e7019fe990bcd9efe4c5c444c036ddf2d5df95090d3965ae62be2009a2c",
          "use_pch": False, "use_ptx": False, "debug": "0"}
CUPY_142 = dict(_NVRTC, cupy="14.2.0", cupy_package="cupy-cuda13x==14.2.0",
                cache_key="87417f5ddafec4c853dab1863f8bb308dafc152c")
CUPY_143 = dict(_NVRTC, cupy="14.3.0", cupy_package="cupy-cuda13x==14.3.0",
                cache_key="7670aff863821beb082a188f23af156181a3c9ab")


def _cached_142(source, options, arch, extra_source=None, backend="nvrtc", enable_cooperative_groups=False,
                name_expressions=None, log_stream=None, cache_in_memory=False, jitify=False, to_ltoir=False):
    """CuPy 14.2's ``_compile_with_cache_cuda`` signature."""


def _cached_143(source, options, arch, backend="nvrtc", enable_cooperative_groups=False, name_expressions=None,
                log_stream=None, cache_in_memory=False, jitify=False, to_ltoir=False, *,
                use_bundled_headers=False, use_toolkit_headers=False):
    """CuPy 14.3's ``_compile_with_cache_cuda`` signature (copied from its public source)."""


def test_the_header_key_is_read_where_cupy_14_3_keeps_it(monkeypatch):
    """14.3 has no ``_get_cupy_cache_key`` and no ``CUPY_CACHE_KEY``: its ``full`` header-group key names the
    headers, as the single checksum did before."""
    groups = types.ModuleType("cupy._core._header_cache_keys")
    groups.HEADER_CACHE_KEYS = {"keys": {"full": CUPY_143["cache_key"], "common": "c0"}, "headers": {}}
    monkeypatch.setitem(sys.modules, "cupy._core._header_cache_keys", groups)
    core = types.ModuleType("cupy._core")
    core._header_cache_keys = groups
    monkeypatch.setitem(sys.modules, "cupy._core", core)
    assert kernel_aot.cupy_cache_key() == CUPY_143["cache_key"]


def test_the_header_key_of_cupy_14_2_is_unchanged(monkeypatch):
    """Up to 14.2 the key is ``cupy._core.core.CUPY_CACHE_KEY``: the value the removed function returned, so an
    identity measured before this change is the same identity now."""
    core = types.ModuleType("cupy._core.core")
    core.CUPY_CACHE_KEY = CUPY_142["cache_key"]
    package = types.ModuleType("cupy._core")
    package.core = core
    monkeypatch.setitem(sys.modules, "cupy._core", package)
    monkeypatch.setitem(sys.modules, "cupy._core.core", core)
    monkeypatch.setitem(sys.modules, "cupy._core._header_cache_keys", None)
    assert kernel_aot.cupy_cache_key() == CUPY_142["cache_key"]


def test_a_cupy_with_neither_key_is_refused_by_name(monkeypatch):
    """What ``woof doctor`` names (its kernel compiler identity check)."""
    core = types.ModuleType("cupy._core.core")
    package = types.ModuleType("cupy._core")
    package.core = core
    cupy = types.ModuleType("cupy")
    cupy.__version__ = "99.0.0"
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "cupy._core", package)
    monkeypatch.setitem(sys.modules, "cupy._core.core", core)
    monkeypatch.setitem(sys.modules, "cupy._core._header_cache_keys", None)
    with pytest.raises(kernel_aot.CompilerIdentityError, match="CuPy 99.0.0 has neither"):
        kernel_aot.cupy_cache_key()


def test_cupy_14_3_cached_route_arguments_are_bound_by_name():
    """Zipped onto 14.2's positional names, 14.3's backend read as ``extra_source`` and its cooperative-groups flag
    as the backend."""
    args = ("src", ("-std=c++17",), "120", "nvrtc", False, None, None, False, False, False)
    bound = kernel_aot.cached_route_arguments(_cached_143, args, {"use_bundled_headers": True,
                                                                   "use_toolkit_headers": True})
    assert bound["backend"] == "nvrtc" and bound["enable_cooperative_groups"] is False
    assert "extra_source" not in bound and bound["use_bundled_headers"] is True
    old = kernel_aot.cached_route_arguments(_cached_142, ("src", (), "89", "#include headers", "nvrtc"), {})
    assert old["extra_source"] == "#include headers" and old["backend"] == "nvrtc"


def test_a_wrapper_is_bound_by_the_cupy_function_it_wraps():
    """woof's own hooks (numerics, subnormals, exactness) wrap the route with functools.wraps."""
    import functools

    @functools.wraps(_cached_143)
    def hook(source, options, *args, **kwargs):
        return None

    assert kernel_aot.cupy_header_route(hook)
    assert not kernel_aot.cupy_header_route(_cached_142)
    bound = kernel_aot.cached_route_arguments(hook, ("s", (), "89", "nvrtc"), {})
    assert bound["backend"] == "nvrtc"


def test_cupy_14_2_and_14_3_installs_of_one_nvrtc_read_one_pack(tmp_path):
    """The pack is bound to the NVRTC build: its file name and its compiler check are the same for both releases,
    and a pack written under the whole 14.2 identity (3.0.17's files) still reads for 14.3."""
    assert kernel_pack.binding(CUPY_142) == kernel_pack.binding(CUPY_143) == dict(_NVRTC, cupy_wheel="cupy-cuda13x")
    assert kernel_pack.binding(kernel_pack.binding(CUPY_143)) == kernel_pack.binding(CUPY_143)
    assert kernel_aot.unit_pack_path("firstrun", CUPY_142) == kernel_aot.unit_pack_path("firstrun", CUPY_143)
    assert kernel_aot.compiler_pack_path(CUPY_142) == kernel_aot.compiler_pack_path(CUPY_143)
    old = tmp_path / "old.json"
    kernel_pack.write(old, CUPY_142, [{"module_key": "k", "cubin_sha256": "0" * 64, "cubin_base64": "AA=="}])
    assert len(kernel_pack.read(old, CUPY_143)) == 1
    other = dict(CUPY_143, nvrtc_library_sha256="1" * 64)
    with pytest.raises(ValueError, match="built for compiler"):
        kernel_pack.read(old, other)


def test_a_cupy_wheel_of_the_other_cuda_major_is_another_binding():
    """cupy-cuda12x beside the NVRTC a cupy-cuda13x install has (the storm-scale box of 10 Dec 2026) reads no pack
    of the cupy-cuda13x install: its toolkit headers are laid out otherwise, and pack_status must say no pack serves it."""
    other = dict(CUPY_143, cupy_package="cupy-cuda12x==14.3.0")
    assert kernel_pack.binding_digest(other) != kernel_pack.binding_digest(CUPY_143)


def test_an_identity_without_an_nvrtc_library_is_bound_whole():
    """Only a measured NVRTC build lets two CuPy releases share a pack (the ROCm binding, catalogs, tests)."""
    assert kernel_pack.binding({"cupy": "x", "hip": "7.0"}) == {"cupy": "x", "hip": "7.0"}


def _image(tag: bytes) -> bytes:
    return b"\x7fELF" + tag * 64


def _row(key, blob, *, shared=False):
    row = {"module_key": key, "arch": "sm_120", "source_sha256": hashlib.sha256(key.encode()).hexdigest(),
           "options": [], "cubin_sha256": hashlib.sha256(blob).hexdigest()}
    if shared:
        row[kernel_pack.SHARED_IMAGE] = True
    else:
        row["cubin_xz_base64"] = base64.b64encode(lzma.compress(blob)).decode("ascii")
    return row


@pytest.mark.parametrize("grouped", [False, True], ids=["v1", "v2"])
def test_a_row_naming_its_image_by_digest_reads_the_bytes_its_pack_set_holds(tmp_path, monkeypatch, grouped):
    """A CuPy 14.3 request whose image is byte for byte a 14.2 row's (another file loaded beside it) holds no bytes
    of its own; the loader reads the holder's, checked against the row's own digest."""
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    monkeypatch.delenv("WOOF_AOT", raising=False)
    blob = _image(b"k")
    rows = [_row("cupy.cache.a", blob), _row("nvrtc.raw.b", blob, shared=True)]
    path = tmp_path / "pack.json.xz"
    kernel_pack.write(path, CUPY_143, rows, grouped=grouped)
    document = json.loads(lzma.decompress(path.read_bytes()))
    if grouped:
        assert len(document["groups"]) == 1
    stored = [entry["arguments"] for entry in document["entries"]]
    assert not kernel_pack.holds_image(stored[1])
    pack = kernel_aot.Pack(path, identity=CUPY_142)
    assert pack.reason is None
    shared = next(row for row in pack.rows if row["module_key"] == "nvrtc.raw.b")
    assert pack.image(shared) == blob
    # a digest no row of the set holds is a miss (the kernel compiles), never an error
    assert pack.image(dict(shared, cubin_sha256="f" * 64)) is None


def test_doctor_names_an_install_whose_kernel_compiler_cannot_be_named(monkeypatch):
    """``woof doctor`` fails by name where the identity cannot be read (a CuPy woof does not know), instead of the
    one warning deep inside a run that 3.0.16 gave."""
    from woof import doctor
    monkeypatch.setattr(doctor, "_json_probe", lambda script: {
        "error": "CompilerIdentityError: CuPy 99.0.0 has neither ...", "cupy_version": "99.0.0"})
    check = doctor._kernel_compiler_check()
    assert check.name == "kernel compiler identity" and check.status == "missing"
    assert check.blocking and check.severity == doctor.SEVERITY_BROKEN
    assert "CuPy 99.0.0" in check.detail and "every kernel compiles" in check.detail
    monkeypatch.setattr(doctor, "_json_probe", lambda script: {"identity": {
        "cupy_package": "cupy-cuda13x==14.3.0", "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92",
        "cache_key": CUPY_143["cache_key"]}})
    check = doctor._kernel_compiler_check()
    assert check.status == "verified" and "cupy-cuda13x==14.3.0" in check.detail
    monkeypatch.setattr(doctor, "_json_probe", lambda script: {"cupy": "ModuleNotFoundError('cupy')"})
    assert doctor._kernel_compiler_check().status == "info"

