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

import json
import os
import sys
import time
import types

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
    assert "Every check passed" not in doctor.summarise([finding])
    assert "Every required check passed" not in doctor.summarise([finding])
    assert doctor.render([finding], explain=False).startswith("MISSING ")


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


def test_a_pack_refused_for_cupy_alone_names_cupy_and_not_the_loaded_nvrtc(monkeypatch):
    from woof.hex import assets

    name, row, reason = assets.compatible_pack(CUPY_143_IDENTITY)
    assert name is None and "CuPy 14.2.0" in reason and "CuPy 14.3.0" in reason
    assert "matches no NVRTC" not in reason and 'pip install "cupy-cuda12x==14.2.0"' in reason
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"cupy": "14.3.0", "identity": CUPY_143_IDENTITY})
    [finding] = doctor.check_kernel_pack()
    assert finding.status == doctor.WARN and not finding.required
    assert finding.remedy.startswith('pip install "cupy-cuda12x==14.2.0"')
    assert "nvidia-cuda-nvrtc" not in finding.remedy.splitlines()[0]
