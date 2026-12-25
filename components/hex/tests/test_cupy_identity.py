"""The kernel compiler identity reads on CuPy 14.3, which has no ``_get_cupy_cache_key``; doctor fails when it cannot.

THE BREAKAGE (CuPy 14.3.0, PyPI 17 Dec 2026): CuPy removed the private ``cupy.cuda.compiler._get_cupy_cache_key``.
The kernel prewarm manifest, the prebuilt-pack identity and the kernel plan read it unguarded and raised
AttributeError, and ``woof hex doctor`` showed the error on an INFO line beside "Every check passed".  The same release
dropped ``extra_source`` from ``_compile_with_cache_cuda`` (and added keyword-only ``use_bundled_headers`` and
``use_toolkit_headers``), so the prewarm recorder and the pack recipe capture, binding by 14.2's positional order,
named every argument after ``arch`` wrongly.  Each test here fails on rc/0.7.12 before the fix (069530aee).

No test opens a device or loads CuPy: CuPy is a stand-in module carrying the 14.3.0 shape, read from its source.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

from woof import hip_backend
from woof.certify import compile_platform
import woof.numerics  # noqa: F401  (imported before the stand-in CuPy is in place)

from woof.hex import doctor, kernel_plan, kernel_prewarm, prep_cache
from woof.hex.cuda_backend import aot

#: CuPy 14.3.0's bundled-header checksum, HEADER_CACHE_KEYS["keys"]["full"] (cupy-cuda12x 14.3.0).
FULL_HEADER_KEY_143 = "7670aff863821beb082a188f23af156181a3c9ab"
#: The private cupy.cuda.compiler names hexcore reads that CuPy 14.3.0 still defines (its compiler.py).
NAMES_IN_14_3 = ("_cache_payload_version", "_compile_module_with_cache", "_compile_using_nvrtc_no_warning",
                 "_compile_with_cache_cuda",
                 "_empty_file_preprocess_cache", "_get_arch", "_get_arch_for_options_for_nvrtc",
                 "_get_bool_env_variable", "_get_nvrtc_version", "_hash_hexdigest", "_preprocess",
                 "_set_kernel_cache_backend", "_use_pch", "_use_ptx")


def _compile_with_cache_cuda_143(source, options, arch, backend="nvrtc", enable_cooperative_groups=False,
                                 name_expressions=None, log_stream=None, cache_in_memory=False, jitify=False,
                                 to_ltoir=False, *, use_bundled_headers=False, use_toolkit_headers=False):
    """CuPy 14.3.0's parameters for cupy.cuda.compiler._compile_with_cache_cuda."""
    return ("module", source)


def _compiler_143(tmp_path, *, nvrtc=(12, 9), headers=FULL_HEADER_KEY_143, text="# cupy 14.3.0 compiler\n"):
    """A stand-in ``cupy.cuda.compiler`` with 14.3.0's names: no ``_get_cupy_cache_key``."""
    path = tmp_path / "cupy-cuda-compiler.py"
    path.write_text(text)
    module = types.ModuleType("cupy.cuda.compiler")
    module.__file__ = str(path)
    for name in NAMES_IN_14_3:
        setattr(module, name, None)
    module._use_ptx = False
    module._use_pch = False
    module._get_nvrtc_version = lambda: nvrtc
    module._compile_with_cache_cuda = _compile_with_cache_cuda_143
    module._header_cache_keys = types.SimpleNamespace(HEADER_CACHE_KEYS={"keys": {"full": headers}})
    return module


@pytest.fixture
def stand_in(monkeypatch):
    """Put a stand-in CuPy in sys.modules (restored afterwards); ``stand_in(compiler, version)``."""

    def install(compiler, version="14.3.0"):
        cupy = types.ModuleType("cupy")
        cupy.__version__ = version
        cuda = types.ModuleType("cupy.cuda")
        cuda.compiler = compiler
        cupy.cuda = cuda
        monkeypatch.setitem(sys.modules, "cupy", cupy)
        monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
        monkeypatch.setitem(sys.modules, "cupy.cuda.compiler", compiler)
        return cupy

    monkeypatch.setattr(hip_backend, "active", lambda: False)
    monkeypatch.setattr(compile_platform, "nvrtc_library", lambda: {"status": "resolved", "sha256": "ab" * 32})
    for name in ("CUPY_COMPILE_WITH_PTX", "CUPY_NVRTC_USE_PCH", "CUPY_CUDA_COMPILE_WITH_DEBUG"):
        monkeypatch.delenv(name, raising=False)
    return install


@pytest.fixture
def prewarm(tmp_path, monkeypatch):
    monkeypatch.setenv(prep_cache.ENVIRONMENT, str(tmp_path / "prep"))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "kernels"))
    monkeypatch.delenv("WOOF_HEX_KERNEL_CACHE_ROOT", raising=False)
    monkeypatch.delenv(kernel_prewarm.ENVIRONMENT, raising=False)
    monkeypatch.setenv("WOOF_KERNEL_PLAN", "off")
    monkeypatch.setattr(kernel_prewarm, "_use_device", lambda device: None)
    monkeypatch.setattr(kernel_prewarm, "_context_token", lambda: (0, 101), raising=False)
    monkeypatch.setattr(kernel_prewarm.atexit, "register", lambda function: None)
    monkeypatch.setattr(kernel_prewarm, "_recorded", {})
    monkeypatch.setattr(kernel_prewarm, "_state", {"recording": False, "replay": None})
    monkeypatch.setattr(kernel_prewarm, "_inflight", {})


def test_the_prewarm_identity_reads_without_the_private_key_and_is_stable(tmp_path, stand_in, prewarm, monkeypatch):
    compiler = _compiler_143(tmp_path)
    stand_in(compiler)
    path = kernel_prewarm.manifest_path()
    identity = kernel_prewarm._compiler_identity()
    assert identity["cache_key"] and identity["cache_key"] != "None"
    # Stable within one install: every read in the process, and a member-local CUPY_CACHE_DIR, give the same.
    assert kernel_prewarm.manifest_path() == path and kernel_prewarm._compiler_identity() == identity
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "member-cache"))
    assert kernel_prewarm.manifest_path() == path and kernel_prewarm._compiler_identity() == identity


@pytest.mark.parametrize("change", ["nvrtc", "headers", "compiler module", "cupy version", "debug compile"])
def test_the_identity_changes_when_the_compiler_changes(tmp_path, stand_in, prewarm, monkeypatch, change):
    stand_in(_compiler_143(tmp_path))
    before = (kernel_prewarm.manifest_path(), kernel_prewarm._compiler_identity()["cache_key"])
    if change == "nvrtc":
        stand_in(_compiler_143(tmp_path, nvrtc=(12, 8)))
    elif change == "headers":
        stand_in(_compiler_143(tmp_path, headers="0" * 40))
    elif change == "compiler module":
        stand_in(_compiler_143(tmp_path, text="# cupy 14.3.1 compiler: another cache-key form\n"))
    elif change == "cupy version":
        stand_in(_compiler_143(tmp_path), version="14.4.0")
    else:
        monkeypatch.setenv("CUPY_CUDA_COMPILE_WITH_DEBUG", "1")
    after = (kernel_prewarm.manifest_path(), kernel_prewarm._compiler_identity()["cache_key"])
    assert after[0] != before[0] and after[1] != before[1]


def test_the_pack_and_plan_identities_read_without_the_private_key(tmp_path, stand_in):
    stand_in(_compiler_143(tmp_path))
    first = aot.compiler_identity()
    assert first == aot.compiler_identity()
    assert first["cupy"] == "14.3.0" and first["nvrtc"] == [12, 9] and first["cache_key"]
    assert kernel_plan.compiler_identity()["cache_key"] == first["cache_key"]


def test_cupy_14_2_keeps_its_own_key_byte_for_byte(tmp_path, stand_in, prewarm):
    """Packs, plans and manifests recorded under CuPy 14.2 still match on 14.2."""
    compiler = _compiler_143(tmp_path)
    compiler._get_cupy_cache_key = lambda: "87417f5ddafec4c853dab1863f8bb308dafc152c"
    stand_in(compiler, version="14.2.0")
    assert aot.compiler_identity()["cache_key"] == "87417f5ddafec4c853dab1863f8bb308dafc152c"
    assert kernel_prewarm._compiler_identity()["cache_key"] == "87417f5ddafec4c853dab1863f8bb308dafc152c"
    assert kernel_plan.compiler_identity()["cache_key"] == "87417f5ddafec4c853dab1863f8bb308dafc152c"


class _Compiler143:
    """Records calls to a _compile_with_cache_cuda declared as CuPy 14.3.0 declares it."""

    def __init__(self):
        self.calls = []

    def _compile_with_cache_cuda(self, source, options, arch, backend="nvrtc", enable_cooperative_groups=False,
                                 name_expressions=None, log_stream=None, cache_in_memory=False, jitify=False,
                                 to_ltoir=False, *, use_bundled_headers=False, use_toolkit_headers=False):
        self.calls.append((source, tuple(options), arch, backend, enable_cooperative_groups,
                           None if name_expressions is None else tuple(name_expressions), log_stream,
                           cache_in_memory, jitify, to_ltoir, use_bundled_headers, use_toolkit_headers))
        return object()

    @staticmethod
    def _get_nvrtc_version():
        return (12, 9)


class _Compiler143WithKey(_Compiler143):
    """The argument order alone: a 14.3-shaped entry beside a readable key."""

    @staticmethod
    def _get_cupy_cache_key():
        return "stub-key"


def _wait(record):
    for _ in range(500):
        if record["seconds"] is not None:
            return
        time.sleep(0.01)
    raise AssertionError("replay did not finish")


@pytest.mark.parametrize("stub_type", [_Compiler143, _Compiler143WithKey])
def test_prewarm_records_and_replays_cupy_143_calls_exactly(stand_in, prewarm, monkeypatch, stub_type):
    stub = stub_type()
    stand_in(types.ModuleType("cupy.cuda.compiler"))  # the version reader only; the compiler is the stub
    monkeypatch.setattr(kernel_prewarm, "_compiler", lambda: stub)
    kernel_prewarm.install_recorder()
    recorder = stub._compile_with_cache_cuda
    # As CuPy 14.3.0's _compile_module_with_cache calls it: ten positional arguments and the two header flags.
    recorder('extern "C" __global__ void a(){}', ("--std=c++17",), "120", "nvrtc", False, None, None, False,
             False, False, use_bundled_headers=True, use_toolkit_headers=False)
    recorder('extern "C" __global__ void b(){}', ("--std=c++17",), "120", "nvrtc", False, ["b<float>"], None,
             False, False, False, use_bundled_headers=False, use_toolkit_headers=False)
    first = list(stub.calls)
    kernel_prewarm.save_manifest()
    rows = sorted((row["arguments"] for row in
                   json.loads(kernel_prewarm.manifest_path().read_text())["entries"]),
                  key=lambda row: row["source"])
    assert [row["backend"] for row in rows] == ["nvrtc", "nvrtc"]
    assert [row["name_expressions"] for row in rows] == [None, ["b<float>"]]
    assert [row.get("use_bundled_headers", False) for row in rows] == [True, False]
    assert all("use_toolkit_headers" not in row and row["extra_source"] is None for row in rows)
    stub.calls.clear()
    kernel_prewarm._state["replay"] = None
    record = kernel_prewarm.start_replay(device_id=0)
    _wait(record)
    assert record["entries"] == 2 and record["compiled_or_found"] == 2 and record["failed"] == 0
    assert sorted(stub.calls, key=str) == sorted(first, key=str)


def test_pack_recipe_capture_names_cupy_143_arguments(tmp_path, stand_in):
    compiler = _compiler_143(tmp_path)
    stand_in(compiler)
    with aot.capture_requests() as rows:
        compiler._compile_with_cache_cuda("source", ("--std=c++17",), "120", "nvrtc", False, None, None, False,
                                          False, False, use_bundled_headers=True, use_toolkit_headers=False)
    [row] = rows.values()
    assert row["backend"] == "nvrtc" and row["extra_source"] is None
    assert row["use_bundled_headers"] is True and "use_toolkit_headers" not in row
    assert not row["jitify"] and not row["to_ltoir"] and not row["enable_cooperative_groups"]


UNREADABLE = {"cupy": "14.3.0",
              "error": "AttributeError: module 'cupy.cuda.compiler' has no attribute '_get_cupy_cache_key'",
              "cupy_missing": ["_get_cupy_cache_key"]}


def test_doctor_fails_when_cupy_imports_and_the_identity_cannot_be_read(monkeypatch):
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: UNREADABLE)
    [finding] = doctor.check_kernel_pack()
    assert finding.status == doctor.MISSING and finding.required
    assert doctor.blocking_gaps([finding]) == [finding]
    assert "14.3.0" in finding.detail and "_get_cupy_cache_key" in finding.detail
    report = doctor.render([finding], explain=False)
    assert report.startswith("woof hex doctor: NOT READY") and "\nMISSING " in report


def test_doctor_probe_tells_an_installed_cupy_from_none(tmp_path, monkeypatch):
    """The real probe, in its own process, against a CuPy that imports and whose NVRTC does not load."""
    root = tmp_path / "site"
    (root / "cupy" / "cuda").mkdir(parents=True)
    (root / "cupy" / "__init__.py").write_text('__version__ = "14.3.0"\n')
    (root / "cupy" / "cuda" / "__init__.py").write_text("")
    (root / "cupy" / "cuda" / "compiler.py").write_text(
        "_use_ptx = False\n_use_pch = False\n"
        "def _get_nvrtc_version():\n    raise RuntimeError('CuPy failed to load libnvrtc.so.12')\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])))
    monkeypatch.delenv("WOOF_BACKEND", raising=False)
    probe = doctor._compiler_identity_probe()
    assert probe is not None and probe.get("cupy") == "14.3.0" and probe.get("error")
    [finding] = doctor.check_kernel_pack()
    assert finding.status == doctor.MISSING and finding.required


def test_census_names_what_cupy_14_3_dropped(tmp_path):
    from woof.hex.cuda_backend import cupy_compat

    census = cupy_compat.census(_compiler_143(tmp_path))
    assert census["missing"] == ["_get_cupy_cache_key"]
    assert tuple(census["present"]) == NAMES_IN_14_3


def test_compile_settings_count_and_cache_settings_do_not(tmp_path, stand_in, monkeypatch):
    from woof.hex.cuda_backend import cupy_compat

    compiler = _compiler_143(tmp_path)
    stand_in(compiler)
    key = cupy_compat.cache_key(compiler)
    assert key.startswith(cupy_compat.DERIVED_PREFIX)
    for name, value in (("CUPY_CACHE_DIR", str(tmp_path)), ("CUPY_CACHE_IN_MEMORY", "1"),
                        ("CUPY_CACHE_SAVE_CUDA_SOURCE", "1"), ("CUPY_CUDA_COMPILE_WITH_DEBUG", "0")):
        monkeypatch.setenv(name, value)
        assert cupy_compat.cache_key(compiler) == key, name
    for name in cupy_compat.COMPILE_SETTINGS:
        monkeypatch.setenv(name, "1")
        assert cupy_compat.cache_key(compiler) != key, name
        monkeypatch.delenv(name)


def test_a_wrapper_that_hides_the_signature_is_read_through_the_module_entry():
    from woof.hex.cuda_backend import cupy_compat

    def hidden(*args, **kwargs):
        return None

    def module_143(source, options=(), *, arch=None, backend="nvrtc", use_bundled_headers=False):
        return None

    def module_142(source, options=(), *, arch=None, extra_source=None, backend="nvrtc"):
        return None

    for entry, fields in ((module_143, ("source", "options", "arch", "backend")),
                          (module_142, ("source", "options", "arch", "extra_source", "backend"))):
        compiler = types.SimpleNamespace(_compile_with_cache_cuda=hidden, _compile_module_with_cache=entry)
        assert cupy_compat.cached_compile_fields(compiler=compiler)[:len(fields)] == fields


def test_include_options_come_from_wherever_the_release_adds_them():
    from woof.hex.cuda_backend import cupy_compat

    dirs = ("-I/s/cupy/_core/include/cupy/_cccl/cub", "-I/s/cupy/_core/include")
    runtime = ("-I/s/nvidia/cuda_runtime/include",)
    core_142 = types.SimpleNamespace(assemble_cupy_compiler_options=lambda options: dirs[:1] + ("--std=c++17",)
                                     + dirs[1:] + runtime)
    core_143 = types.SimpleNamespace(assemble_cupy_compiler_options=lambda options: ("--std=c++17",),
                                     add_cupy_include_dirs=lambda options: tuple(options) + dirs,
                                     add_runtime_include_dirs=lambda options: tuple(options) + runtime)
    assert cupy_compat.cupy_include_options(core_142) == dirs + runtime
    assert cupy_compat.cupy_include_options(core_143) == dirs + runtime


#: What woof hex reads on cupy-cuda12x 14.3.0 with nvidia-cuda-nvrtc-cu12 12.9.86 (18 Dec 2026): the NVRTC
#: library is the one kernel-pack-cuda12.json was built with; only CuPy and its key differ.
CUPY_143_IDENTITY = {"cupy": "14.3.0", "nvrtc": [12, 9], "cupy_package": "cupy-cuda12x==14.3.0",
                     "nvrtc_package": "nvidia-cuda-nvrtc-cu12==12.9.86",
                     "nvrtc_library_sha256": "7c67c6b51ea0e0279634cebd676ff7efda1674806444520c84430ad5c35fe625",
                     "cache_key": "derived-v1:2dccaeef82b4617c179b80bb22a842053860f4e4",
                     "use_ptx": False, "use_pch": False, "debug": "0"}


def test_a_pack_serves_another_cupy_release_with_the_same_nvrtc(monkeypatch):
    """THE BREAKAGE (woof hex 0.7.13, 19 Dec 2026): a fresh install took CuPy 14.3.0, whose NVRTC was byte for byte the
    one the pack was built with, and no pack was used: every kernel compiled in the first run."""
    from woof.hex import assets

    name, row, reason = assets.compatible_pack(CUPY_143_IDENTITY)
    assert name == "kernel-pack-cuda12.json" and reason is None and row["compiler"]["cupy"] == "14.2.0"
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"cupy": "14.3.0", "identity": CUPY_143_IDENTITY})
    [finding] = doctor.check_kernel_pack()
    # VERIFIED with the pack in this machine's cache, INFO where the first run fetches it.
    assert finding.status in (doctor.VERIFIED, doctor.INFO) and f"{name} serves this install" in finding.detail
    # Another NVRTC build takes the same pack; one of CuPy's switches that change what NVRTC is asked is still refused.
    for change in ({"nvrtc_library_sha256": "0" * 64}, {"nvrtc": [12, 8]}):
        assert assets.compatible_pack({**CUPY_143_IDENTITY, **change})[0] == name, change
    for change in ({"use_ptx": True}, {"use_pch": True}, {"debug": "1"}):
        assert assets.compatible_pack({**CUPY_143_IDENTITY, **change})[0] is None, change


#: The two folders CuPy's and the toolkit's headers are in, as CuPy 14.3's helpers add them.
def _core_143(site):
    cccl = tuple(f"-I{site}/cupy/_core/include/cupy/_cccl/{name}" for name in ("cub", "thrust", "libcudacxx"))
    return types.SimpleNamespace(
        assemble_cupy_compiler_options=lambda options: (*options, "--std=c++17"),
        add_cupy_include_dirs=lambda options: (*cccl, *options, f"-I{site}/cupy/_core/include"),
        add_runtime_include_dirs=lambda options: (*options, f"-I{site}/nvidia/cuda_runtime/include"))


def test_a_14_3_request_and_its_14_2_form_turn_into_each_other():
    from woof.hex.cuda_backend import cupy_compat

    core = _core_143("/s")
    cub, thrust, cudacxx = (f"-I/s/cupy/_core/include/cupy/_cccl/{name}" for name in ("cub", "thrust", "libcudacxx"))
    own, cupy, kit = ("--std=c++17", "--fmad=true"), "-I/s/cupy/_core/include", "-I/s/nvidia/cuda_runtime/include"
    in_14_2 = (cub, thrust, cudacxx, *own, cupy, kit, "-ftz=true")
    in_14_3 = (cub, thrust, cudacxx, *own, kit, "-ftz=true", cupy)
    assert cupy_compat.recorded_options(in_14_3, core=core) == in_14_2
    assert cupy_compat.final_options(in_14_2, core=core) == in_14_3
    assert cupy_compat.final_options((*own, "-ftz=true"), bundled=True, toolkit=True, core=core) == in_14_3
    assert cupy_compat.recorded_options(own, bundled=True, toolkit=True, core=core) == in_14_2[:-1]
    # A request that names no folder of CuPy's keeps none.
    assert cupy_compat.final_options((*own, "-ftz=true"), core=core) == (*own, "-ftz=true")


def test_cupys_own_kernels_are_written_as_14_3_writes_them():
    from woof.hex.cuda_backend.cupy_compat import source_for_14_3

    head = "#include <cupy/carray.cuh>\n"
    assert (source_for_14_3(head + "void k(const CArray<float, 2, 1, 1> a, CArray<complex<float>, 1, 0, 1> b, CIndexer<2, 1> i)")
            == head + "void k(const CArray<float, 2, 1, 1, 0> a, CArray<complex<float>, 1, 0, 1, 0> b, CIndexer<2, 1> i)")
    for source in (head + "CArray<float, 2, 1, 1, 0> a; CArray<T, n> b;", "CArray<float, 2, 1, 1> a;"):
        assert source_for_14_3(source) == source


def test_a_source_reaches_cupys_headers_by_name_through_another_folder_or_not_at_all(tmp_path):
    from woof.hex.cuda_backend.cupy_compat import reaches_bundled_header

    site = tmp_path / "site"
    for name in ("cupy/_core/include/cupy/complex.cuh", "cupy/_core/include/cupy/_cccl/libcudacxx/cuda/barrier",
                 "nvidia/cuda_runtime/include/cuda_fp16.h", "engine/kernels/plain.cuh", "engine/kernels/deep.cuh"):
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#include <cupy/complex.cuh>\n" if path.name == "deep.cuh" else "\n")
    core, engine = _core_143(site.as_posix()), (f"-I{site.as_posix()}/engine/kernels",)
    reaches = lambda source, options=(): reaches_bundled_header(source, options, core=core)
    assert reaches("#include <cupy/complex.cuh>\n") and reaches("  #  include <cuda/barrier>\n")
    assert not reaches("#include <stdint.h>\n#include <cmath>\n#include <cuda_fp16.h>\nvoid k(){}\n")
    assert not reaches('#include "plain.cuh"\n', engine) and reaches('#include "deep.cuh"\n', engine)
    # What these open is not known from the text, so they are never served across CuPy releases.
    assert reaches("#define H <x.h>\n#include H\n") and reaches("void k(){}", ("--pre-include", "x.h"))


def _pack_built_under_14_2(tmp_path, monkeypatch, rows, proven):
    from woof.hex import kernel_pack

    path = tmp_path / "pack.json"
    built = {**CUPY_143_IDENTITY, "cupy": "14.2.0", "cache_key": "87417f5ddafec4c853dab1863f8bb308dafc152c"}
    kernel_pack.write(path, built, rows)
    monkeypatch.delenv("WOOF_HEX_AOT", raising=False)
    monkeypatch.setattr(aot, "proven_images", lambda headers, compiler=None: proven if headers == FULL_HEADER_KEY_143 else {})
    return aot.Pack(path, identity={**CUPY_143_IDENTITY, "cupy_headers": FULL_HEADER_KEY_143}), path, built


def test_a_row_is_served_under_another_cupy_only_when_its_headers_allow_it(tmp_path, monkeypatch):
    from woof.hex.cuda_backend import cupy_compat

    core = _core_143("/s")
    monkeypatch.setattr(cupy_compat, "reaches_bundled_header", lambda source, options=(): "cupy/" in source)
    monkeypatch.setattr(cupy_compat, "_folders", lambda given=None, original=cupy_compat._folders: original(core))
    head = "#include <cupy/carray.cuh>\n"
    generated, unproven, plain = head + "CArray<float, 1, 1, 1> a;", head + "CArray<int, 1, 1, 1> a;", "void step(){}"
    own = ("--std=c++17",)
    recorded = list(cupy_compat.recorded_options(own, bundled=True, toolkit=True, core=core))

    def row(source):
        entry = aot.recipe({"source": source, "options": recorded, "extra_source": "CuPy 14.2's header text"})
        return {**{key: value for key, value in entry.items() if key != "source"}, "arch": "sm_120"}

    now = cupy_compat.source_for_14_3
    proven = {aot.source_hash(now(generated)): aot.source_hash(generated)}
    pack, path, built = _pack_built_under_14_2(tmp_path, monkeypatch, [row(generated), row(unproven), row(plain)], proven)
    assert pack.reason is None and pack.proven == proven
    asked = aot.request_metadata({"use_bundled_headers": True, "use_toolkit_headers": True})

    def select(source, metadata=asked, options=own):
        return pack.select("cupy.cache." + aot.source_hash(source), source, options, "sm_120", metadata=metadata)

    assert select(now(generated))[0]["source_sha256"] == aot.source_hash(generated)
    assert select(now(unproven)) == (None, "cupy_headers_differ")
    assert select(plain)[0]["source_sha256"] == aot.source_hash(plain)
    # Everything else still has to match: the options, the request, the source.
    assert select(plain, options=("--std=c++17", "--fmad=true"))[1] == "options_mismatch"
    assert select(plain, metadata={**asked, "name_expressions": ["k<int>"]})[1] == "compile_request_mismatch"
    assert select("void other(){}")[1] == "module_missing"
    # Under the CuPy the pack was built with, nothing is translated and nothing is looked up in the table.
    same = aot.Pack(path, identity=built)
    assert same.proven is None
    request = aot.request_metadata({"extra_source": "CuPy 14.2's header text"})
    assert same.select("cupy.cache." + aot.source_hash(unproven), unproven, recorded, "sm_120", metadata=request)[0] is not None


def test_a_pack_under_its_own_cupy_translates_no_request(tmp_path, monkeypatch):
    """The packs are built under CuPy 14.2, which has no add_cupy_include_dirs: a request flagged as CuPy 14.3 makes it
    (gpuwm 3.0.20's) is looked up as it is, never translated, so a build that reuses a bound pack does not stop."""
    from woof.hex.cuda_backend import cupy_compat

    def no_helpers(core=None):
        raise AttributeError("module 'cupy._core.core' has no attribute 'add_cupy_include_dirs'")

    plain = "void step(){}"
    request = aot.request_metadata({"use_bundled_headers": True, "use_toolkit_headers": True})
    entry = aot.recipe({"source": plain, "options": ["--std=c++17"], "compile_request": request})
    row = {**{key: value for key, value in entry.items() if key != "source"}, "arch": "sm_120"}
    pack, path, built = _pack_built_under_14_2(tmp_path, monkeypatch, [row], {})
    same = aot.Pack(path, identity=built)
    assert same.proven is None
    monkeypatch.setattr(cupy_compat, "_folders", no_helpers)
    key = "cupy.cache." + aot.source_hash(plain)
    found, why = same.select(key, plain, ("--std=c++17",), "sm_120", metadata=request)
    assert why is None or found is None
    assert same.select(key, plain, ("--std=c++17", "--fmad=true"), "sm_120", metadata=request)[0] is None


def test_the_pool_knows_what_the_pack_serves_on_14_3(tmp_path, monkeypatch):
    """A kernel the pack serves is not compiled ahead as well, and one it cannot serve is."""
    from woof.hex.cuda_backend import cupy_compat

    core = _core_143("/s")
    monkeypatch.setattr(cupy_compat, "reaches_bundled_header", lambda source, options=(): "cupy/" in source)
    monkeypatch.setattr(cupy_compat, "_folders", lambda given=None, original=cupy_compat._folders: original(core))
    monkeypatch.setattr(cupy_compat, "adds_headers_itself", lambda compiler=None: True)
    monkeypatch.setattr(woof.numerics, "effective_options", tuple)
    own = ("--std=c++17",)
    recorded = list(cupy_compat.recorded_options(own, bundled=True, toolkit=True, core=core))
    entry = aot.recipe({"source": "void step(){}", "options": recorded, "extra_source": "text"})
    pack, _, _ = _pack_built_under_14_2(tmp_path, monkeypatch, [{**entry, "arch": "sm_120"}], {})
    held = kernel_plan._aot_coverage(pack)
    final = cupy_compat.final_options((*own, "-ftz=true"), bundled=True, toolkit=True, core=core)
    arguments = dict(source="void step(){}", options=list(final), arch="device", name_expressions=None, method=None, filename="x.cu")
    assert kernel_plan._aot_cached(arguments, "120", held)
    assert not kernel_plan._aot_cached({**arguments, "source": "#include <cupy/carray.cuh>\n"}, "120", held)


def test_a_kernel_the_table_cannot_name_is_served_from_an_image_made_with_the_loaded_headers(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (CuPy 14.3.0): kernels whose image changed with CuPy's headers compiled in every new
    install's first run.  The pack holds a second image of each, for that CuPy alone."""
    from woof.hex.cuda_backend import aot
    from woof.hex.kernel_pack import write
    monkeypatch.delenv("WOOF_HEX_AOT", raising=False)
    built = {"cupy": "14.2.0", "nvrtc": [12, 9], "nvrtc_library_sha256": "a" * 64, "cache_key": "old", "use_ptx": False,
             "use_pch": False, "debug": "0"}
    text = "#include <cupy/carray.cuh>\n// a kernel of CuPy's own"
    row = lambda image, **more: {"module_key": "k", "arch": "sm_120", "source_sha256": aot.source_hash(text), "options": ["-O3"],
                                 "cubin_sha256": image, **more}
    path = tmp_path / "pack.json"
    write(path, built, [row("old"), row("new", cupy_headers="headers of 14.3")])
    monkeypatch.setattr(aot, "proven_images", lambda headers, compiler=None: {})
    monkeypatch.setattr(aot, "without_toolkit", list)
    from woof.hex.cuda_backend import cupy_compat
    monkeypatch.setattr(cupy_compat, "reaches_bundled_header", lambda source, options=(), core=None: "#include" in source)

    def served(key, headers):
        pack = aot.Pack(path, identity={**built, "cache_key": key, "cupy_headers": headers})
        found, reason = pack.select("k", text, ["-O3"], "sm_120")
        return found["cubin_sha256"] if found else reason
    assert served("old", "old") == "old"
    assert served("derived", "headers of 14.3") == "new"
    assert served("derived", "headers of 14.4") == "cupy_headers_differ"


def test_the_table_of_proven_images_is_for_the_pinned_packs():
    """tools/prove_pack_cupy.py wrote the table from the packs this package pins; a rebuilt pack needs a new table."""
    from importlib import resources
    from woof.hex import assets

    table = json.loads(resources.files("woof.hex.data").joinpath(aot.PROVEN_HEADERS).read_text(encoding="utf-8"))
    pinned = {name: row["sha256"] for name, row in assets.load_pins()["assets"].items() if row.get("kind") == "kernel-pack"}
    assert FULL_HEADER_KEY_143 in table["headers"]
    for headers, row in table["headers"].items():
        held = {name: [known] if isinstance(known, str) else known for name, known in row["packs"].items()}
        assert set(held) == set(pinned) and all(pinned[name] in held[name] for name in pinned), headers
        # A pack that cannot be had leaves the published one before it in use: the table holds for that one too.
        for name, pin in assets.load_pins()["assets"].items():
            if pin.get("earlier"):
                assert pin["earlier"]["sha256"] in held[name], name
        assert row["sources"] and all(len(key) == len(value) == 64 for key, value in row["sources"].items())
    row = table["headers"][FULL_HEADER_KEY_143]
    assert aot.proven_images(FULL_HEADER_KEY_143) == row["sources"]
    # A kernel one compiler's proof refused is named for the other's packs alone, and is in no common row.
    for package, own in row.get("one_compiler", {}).items():
        assert own and not set(own) & set(row["sources"])
        assert aot.proven_images(FULL_HEADER_KEY_143, package) == {**row["sources"], **own}
    assert aot.proven_images("another CuPy") == {}


def test_a_kernel_one_compiler_refuses_is_named_for_the_other(tmp_path):
    """THE BREAKAGE THIS PREVENTS (0.7.15's packs, 21 Dec 2026): the sine and cosine of the cells' coordinates differ under
    CUDA 12's compiler alone, so no table row named them and every CUDA 13 install compiled both in its first run."""
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location("prove_pack_cupy", Path(__file__).resolve().parents[1] / "tools/prove_pack_cupy.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    def proof(name, package, equal, not_equal):
        path = tmp_path / f"{name}.proof.json"
        path.write_text(json.dumps({"schema": tool.SCHEMA, "cupy_headers": "h", "cupy": "14.3.0", "pack": name, "pack_sha256": name,
                                    "nvrtc_package": package, "equal": equal, "not_equal": [{"now": now} for now in not_equal]}))
        return path
    out = tmp_path / "table.json"
    tool.table(argparse.Namespace(output=out, family=[proof("a", "nvrtc==12", {"both": "1", "only12": "2"}, ["cos", "never"]),
                                                      proof("b", "nvrtc==13", {"both": "1", "cos": "3"}, ["never"])]))
    row = json.loads(out.read_text())["headers"]["h"]
    assert row["sources"] == {"both": "1", "only12": "2"}
    assert row["one_compiler"] == {"nvrtc==13": {"cos": "3"}}


def test_the_proof_compares_what_a_card_runs():
    """A newer header's unread constants change an image's file and not its code; a changed constant, table or
    instruction is a difference."""
    import importlib.util
    from pathlib import Path

    pytest.importorskip("cupy")
    from cupy.cuda import compiler

    spec = importlib.util.spec_from_file_location("prove_pack_cupy", Path(__file__).parents[1] / "tools/prove_pack_cupy.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    kernel = """
    __device__ const float table[6] = {1.f, 2.f, 3.f, 4.f, 5.f, %(last)s};
    namespace lib { inline namespace %(release)s { struct pair { double a, b; }; } }
    __device__ __noinline__ double slow(lib::pair p, int n) { while (n-- > 0) p.a = p.a * p.b + 1.0; return p.a; }
    extern "C" __global__ void run(float* out, const int* at, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) out[i] = table[at[i]] * %(factor)s + out[i] + (float)slow(lib::pair{out[i], 2.0}, at[i]);
    }
    %(extra)s"""
    plain = {"release": "THRUST_300102_SM_890_NS", "extra": "", "last": "6.f", "factor": "2.5f"}
    targets = ("89", "90", "100", "120")

    def image(target, unit="kern.cu", **changed):
        options = ("-arch=sm_" + target, "-std=c++17", "-ftz=true")
        program = compiler._NVRTCProgram(kernel % {**plain, **changed}, unit, method="cubin")
        return program.compile(options)[0]

    original = compiler._get_arch_for_options_for_nvrtc
    try:
        compiled = {target: image(target) for target in targets}
    except Exception as error:
        pytest.skip(f"no NVRTC here: {error}")
    finally:
        assert compiler._get_arch_for_options_for_nvrtc is original
    for target, base in compiled.items():
        assert tool.same_code(base, base) == ""
        more = image(target, extra="template <class T> struct trait { static const int value = 3; };"
                                   "template <class T> const int trait<T>::value; template struct trait<int>;")
        assert more != base and tool.same_code(base, more) == "", target
        other = image(target, unit="another.cu", release="_V_300500_SM_890")
        assert b"THRUST_300102" in base and b"THRUST_300102" not in other
        assert tool.same_code(base, other) == "", target
        assert tool.same_code(base, image(target, last="7.f")) != "", target
        assert tool.same_code(base, image(target, factor="2.25f")) != "", target
    assert tool.plain_name("_ZN6thrust23THRUST_300102_SM_890_NS7complexIdEE") == "_ZN6thrust<CCCL>7complexIdEE" \
        == tool.plain_name("_ZN6thrust16_V_300500_SM_8907complexIdEE")
    assert tool.plain_name("_ZN36_INTERNAL_00000000_7_kern_cu_3289a9c17g64_log10__log_dataE") \
        == tool.plain_name("_ZN36_INTERNAL_00000000_10_hex_aot_cu_3289a9c17g64_log10__log_dataE")


def _pack(path, images):
    path.write_text(json.dumps({"entries": [{"arguments": {"source_sha256": source, "options": ["-O"], "arch": "sm_89",
                                                           "cubin_sha256": image}} for source, image in images.items()]}))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_rebuilt_pack_takes_over_a_proof_only_with_the_same_images(tmp_path):
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location("prove_pack_cupy", Path(__file__).resolve().parents[1] / "tools/prove_pack_cupy.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    (tmp_path / "old").mkdir(), (tmp_path / "new").mkdir()
    name = "kernel-pack-cuda12.json"
    old = _pack(tmp_path / "old" / name, {"proven": "1", "other": "2"})
    table = tmp_path / "table.json"
    table.write_text(json.dumps({"headers": {"h": {"packs": {name: old}, "sources": {"now": "proven"}}}}))
    args = argparse.Namespace(source=tmp_path / "old", to=tmp_path / "new", table=table)
    _pack(tmp_path / "new" / name, {"proven": "9", "other": "2"})
    with pytest.raises(SystemExit, match="1 proven images differ"):
        tool.carry(args)
    assert json.loads(table.read_text())["headers"]["h"]["packs"] == {name: old}
    new = _pack(tmp_path / "new" / name, {"proven": "1", "other": "3", "added": "4"})
    tool.carry(args)
    assert json.loads(table.read_text())["headers"]["h"]["packs"] == {name: [old, new]}


def test_the_table_names_an_earlier_pack_only_when_its_proven_images_are_the_pinned_ones(tmp_path):
    """The wheel reads the table by CuPy header key whichever pack it loaded, the earlier one included."""
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location("prove_pack_cupy", Path(__file__).resolve().parents[1] / "tools/prove_pack_cupy.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    (tmp_path / "pinned").mkdir(), (tmp_path / "earlier").mkdir()
    name = "kernel-pack-cuda12.json"
    pinned = _pack(tmp_path / "pinned" / name, {"proven": "1", "late": "5", "other": "2"})
    table = tmp_path / "table.json"
    table.write_text(json.dumps({"headers": {"h": {"packs": {name: pinned}, "sources": {"now": "proven", "now2": "late"}}}}))
    pins = tmp_path / "pins.json"
    args = argparse.Namespace(packs=tmp_path / "pinned", earlier=tmp_path / "earlier", pins=pins, table=table)

    def falls_back_to(images):
        sha = _pack(tmp_path / "earlier" / name, images)
        pins.write_text(json.dumps({"assets": {name: {"kind": "kernel-pack", "sha256": pinned, "earlier": {"sha256": sha}}}}))
        return sha
    falls_back_to({"proven": "9"})
    with pytest.raises(SystemExit, match="1 proven images of the earlier pack differ"):
        tool.earlier(args)
    assert json.loads(table.read_text())["headers"]["h"]["packs"] == {name: pinned}
    old = falls_back_to({"proven": "1", "other": "7"})          # lacks "late": a miss, which compiles
    tool.earlier(args)
    assert json.loads(table.read_text())["headers"]["h"]["packs"] == {name: [old, pinned]}


def test_the_proof_replaces_its_workers_and_a_killed_one_is_an_error():
    """With ``max_tasks_per_child`` the pool lost its last worker during one family of six and waited for ever."""
    import importlib.util
    from concurrent.futures.process import BrokenProcessPool

    spec = importlib.util.spec_from_file_location("prove_pack_cupy", Path(__file__).resolve().parents[1] / "tools/prove_pack_cupy.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert sorted(tool.in_fresh_workers(abs, range(-40, 0), 3, per_worker=4)) == list(range(1, 41))
    with pytest.raises(BrokenProcessPool):
        list(tool.in_fresh_workers(os._exit, [3], 1))
