"""Architecture rounding diagnostics retain local differences and coverage."""
from pathlib import Path
import hashlib
import os
import json
import shutil
import subprocess
import sys

import pytest

from tools.cuda_rounding_check import (floating_signatures, inventory,
                                       signature_differences,
                                       capture_compiler_sources, compare_unit,
                                       audit_inventory, inventory_changes,
                                       audit_record, source_units, composed_units,
                                       operation_units, raw_module_request,
                                       updated_baseline, RAW_MODULE_ROUTE_OPTIONS)
from tools.literal_division_census import Unit
from tools.cuda_rounding_dataflow import ptx_dataflow_signatures, dataflow_differences
from tools.cuda_rounding_native import sass_floating_signatures, sass_dataflow_signatures

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools/cuda_rounding_baseline.json"


def test_replay_rejects_different_compiler_options_and_missing_variants():
    from tools.cuda_cross_target_replay import compiler_options, validate_artifact_variants

    assert compiler_options(100) == (
        "-std=c++17", "-ftz=true", "-arch=compute_100",
        "--device-as-default-execution-space")
    variants = {name: {"options": compiler_options(100)}
                for name in ("production", "direct_w")}
    validate_artifact_variants(variants, 100, variants)
    variants["production"]["options"] += ("--fmad=false",)
    with pytest.raises(AssertionError, match="options differ from production"):
        validate_artifact_variants(variants, 100, variants)
    with pytest.raises(AssertionError, match="variants are incomplete"):
        validate_artifact_variants({}, 120, ("production", "direct_w"))


def test_replay_uses_wheel_linker_before_older_cuda_path(tmp_path, monkeypatch):
    from tools.cuda_cross_target_replay import find_nvjitlink

    wheel = tmp_path / "venv/lib/python3.13/site-packages/nvidia/cu13/lib/libnvJitLink.so.13"
    system = tmp_path / "cuda/lib64/libnvJitLink.so.12"
    for library in (wheel, system):
        library.parent.mkdir(parents=True)
        library.touch()
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda"))
    assert find_nvjitlink() == str(wheel)


def _ptx(first, second):
    return f"""
.visible .entry example() {{
 .loc 1 10 1
 {first}
 .loc 1 20 1
 {second}
}}
"""


def test_equal_total_fmas_cannot_hide_a_contraction_at_another_site():
    fma = "fma.rn.f32 %f1, %f2, %f3, %f4;"
    mul_add = "mul.rn.f32 %f1, %f2, %f3;\nadd.rn.f32 %f1, %f1, %f4;"
    left = floating_signatures(_ptx(fma, mul_add))
    right = floating_signatures(_ptx(mul_add, fma))
    assert sum(count["fma.rn.f32"] for count in left.values()) == 1
    assert sum(count["fma.rn.f32"] for count in right.values()) == 1
    differences = signature_differences(left, right)
    assert [row["assembled_line"] for row in differences] == [10, 20]
    assert all(row["contraction_changed"] for row in differences)


def test_equal_counts_at_the_same_site_cannot_hide_the_opposite_rounded_product():
    loads = """
.visible .entry example() {
 .loc 1 10 1
 ld.param.f32 %f1, [a];
 ld.param.f32 %f2, [b];
 ld.param.f32 %f3, [c];
 ld.param.f32 %f4, [d];
"""
    left = loads + "mul.rn.f32 %f5, %f3, %f4;\nfma.rn.f32 %f6, %f1, %f2, %f5;\n}"
    right = loads + "mul.rn.f32 %f5, %f1, %f2;\nfma.rn.f32 %f6, %f3, %f4, %f5;\n}"
    assert signature_differences(floating_signatures(left), floating_signatures(right)) == []
    assert dataflow_differences(ptx_dataflow_signatures(left), ptx_dataflow_signatures(right))
    renamed = left.replace("%f", "%r")
    assert dataflow_differences(ptx_dataflow_signatures(left), ptx_dataflow_signatures(renamed)) == []


def test_native_equal_ffma_counts_cannot_hide_the_opposite_rounded_product():
    prefix = '''
.section .text.example,"ax",@progbits
//## File "unit.cu", line 10
/*0000*/ LDC R1, c[0x0][0x160];
/*0010*/ LDC R2, c[0x0][0x164];
/*0020*/ LDC R3, c[0x0][0x168];
/*0030*/ LDC R4, c[0x0][0x16c];
'''
    left = prefix + "/*0040*/ FMUL R5, R3, R4;\n/*0050*/ FFMA R6, R1, R2, R5;\n"
    right = prefix + "/*0040*/ FMUL R5, R1, R2;\n/*0050*/ FFMA R6, R3, R4, R5;\n"
    assert sass_floating_signatures(left) == sass_floating_signatures(right)
    assert dataflow_differences(sass_dataflow_signatures(left), sass_dataflow_signatures(right))


def test_native_inline_info_retains_the_helper_and_the_call_site():
    source = '''
.section .text.example,"ax",@progbits
//## File "unit.cu", line 10 inlined at "unit.cu", line 20
//## File "unit.cu", line 20
/*0000*/ FFMA R1, R2, R3, R4;
'''
    site, = sass_floating_signatures(source)
    assert site[2] == 10
    assert site[4] == ((1, 20, 0),)


def test_native_negative_zero_ffma_is_a_multiply_and_positive_zero_is_distinct():
    prefix = '''
.section .text.example,"ax",@progbits
//## File "unit.cu", line 10
/*0000*/ LDC R1, c[0x0][0x160];
/*0010*/ LDC R2, c[0x0][0x164];
'''
    multiply = prefix + "/*0020*/ FMUL.FTZ R3, R1, R2;\n"
    negative_zero = prefix + "/*0020*/ FFMA.FTZ R3, R1, R2, -RZ;\n"
    positive_zero = prefix + "/*0020*/ FFMA.FTZ R3, R1, R2, RZ;\n"
    assert sass_floating_signatures(multiply) == sass_floating_signatures(negative_zero)
    assert sass_floating_signatures(multiply) != sass_floating_signatures(positive_zero)
    assert not dataflow_differences(sass_dataflow_signatures(multiply), sass_dataflow_signatures(negative_zero))


def test_register_renaming_and_scheduling_do_not_create_differences():
    left = floating_signatures(_ptx("fma.rn.f32 %f1, %f2, %f3, %f4;", ""))
    right = floating_signatures(_ptx("fma.rn.f32 %f10, %f20, %f30, %f40;", ""))
    assert signature_differences(left, right) == []


@pytest.mark.parametrize("changed", ["fma.rn.f64", "fma.rz.f32", "fma.rn.ftz.f32"])
def test_precision_rounding_and_flush_mode_remain_part_of_the_signature(changed):
    left = floating_signatures(_ptx("fma.rn.f32 %f1, %f2, %f3, %f4;", ""))
    right = floating_signatures(_ptx(f"{changed} %f1, %f2, %f3, %f4;", ""))
    assert signature_differences(left, right)


def test_no_line_information_cannot_silently_pass():
    left = floating_signatures(".visible .entry a() {\nmul.rn.f32 %f1, %f2, %f3;\n}")
    right = floating_signatures(".visible .entry a() {\nfma.rn.f32 %f1, %f2, %f3, %f4;\n}")
    assert signature_differences(left, right)[0]["assembled_line"] == 0


def test_debug_line_movement_inside_one_statement_is_not_arithmetic_drift():
    source = "float scaled =\n    value * 16.0f;\nfloat out = scaled + other;\n"
    left = ".visible .entry a() {\n.loc 1 1 3\nmul.rn.f32 %f1, %f2, 16;\n}"
    right = ".visible .entry a() {\n.loc 1 2 12\nmul.rn.f32 %f3, %f4, 16;\n}"
    assert signature_differences(floating_signatures(left, source),
                                 floating_signatures(right, source)) == []


@pytest.fixture(scope="module")
def _root_inventory():
    return inventory(ROOT)


def test_inventory_names_every_cuda_file_and_dynamic_compiler_site(_root_inventory):
    found = _root_inventory
    # Recast WOOF: woof/hex is the folded gpuwm-hex, outside the engine's audit (tools.cuda_rounding_check)
    assert {row["file"] for row in found["cuda_files"]} == {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "woof").rglob("*")
        if path.suffix in (".cu", ".cuh") and path.relative_to(ROOT / "woof").parts[:1] != ("hex",)}
    assert any(row["file"] == "woof/core/kernels/mynn_surface.cu"
               for row in found["cuda_files"])
    assert any(row["file"] == "woof/ensemble/batch_kernel.py"
               and row["status"] == "unresolved" for row in found["compile_sites"])
    assert any(row["file"] == "woof/ensemble/batch_perturbation.py"
               and row["status"] == "resolved_literal" for row in found["compile_sites"])


def test_new_cuda_literals_and_unresolved_templates_are_inventoried(tmp_path):
    package = tmp_path / "woof"
    package.mkdir()
    (package / "new.py").write_text('''
SOURCE = 'extern "C" __global__ void added(float *out) { out[0] = 2.0f; }'
module = cp.RawModule(code=SOURCE, options=("-std=c++17",))
dynamic = cp.RawKernel(make_source(), "added")
''', encoding="utf-8")
    found = inventory(tmp_path)
    assert found["counts"]["python_cuda_literals"] == 1
    assert found["counts"]["compile_sites"] == 2
    assert found["counts"]["resolved_literal_sites"] == 1
    assert [row["status"] for row in found["compile_sites"]] == ["resolved_literal", "unresolved"]


def test_local_literal_factory_is_resolved_and_changed_generated_math_invalidates_audit(tmp_path):
    package = tmp_path / "woof"
    package.mkdir()
    target = package / "new.py"
    target.write_text('''
def build():
    source = 'extern "C" __global__ void f(float *a) { a[0] = a[0]*2.0f + 1.0f; }'
    return cp.RawModule(code=source, options=("-std=c++17",))
''', encoding="utf-8")
    before = inventory(tmp_path)
    assert before["compile_sites"][0]["status"] == "resolved_literal"
    target.write_text(target.read_text().replace("*2.0f", "*3.0f"), encoding="utf-8")
    changed = inventory_changes(audit_inventory(inventory(tmp_path)), audit_inventory(before))
    assert any(row.startswith("compile_sites:") for row in changed)
    assert any(row.startswith("python_compiler_files:") for row in changed)


def test_compile_site_hashes_are_the_same_on_every_python(tmp_path):
    """The baseline's site hashes, and the unit keys cut from them, are recorded once and read on whichever
    interpreter runs the check.  ``ast.dump`` drops empty fields from Python 3.13 on, so the old hash of
    this factory differed between 3.12 and 3.14 and the binding below failed on 232 unchanged sites.  The
    values here are the 3.12 ones."""
    package = tmp_path / "woof"
    package.mkdir()
    (package / "new.py").write_text('''
def build():
    source = 'extern "C" __global__ void f(float *a) { a[0] = a[0]*2.0f + 1.0f; }'
    return cp.RawModule(code=source, options=("-std=c++17",))
''', encoding="utf-8")
    site = inventory(tmp_path)["compile_sites"][0]
    assert site["call_sha256"] == "7e6663240264943090f42aef0eb7742eaef1401e2b700415ceabe01a3e1d32ab"
    assert site["factory_sha256"] == "8f647e8f93899167824e8c30c37d26df54735a72c5c266a97495f88886502f13"


def test_every_cuda_source_and_compiler_factory_is_bound_to_the_rounding_audit(_root_inventory):
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    changes = inventory_changes(audit_inventory(_root_inventory), baseline["inventory"])
    assert not changes, (
        "CUDA source or compiler factory changed without a target-rounding audit. "
        "A new implicit multiply-add choice can change weather words on sm_100 versus sm_120. "
        "Compile both targets, review actual arithmetic, and record unresolved diagnostics explicitly.\n"
        + "\n".join(changes[:20]))


def test_gfs_v17_units_are_compiled_as_their_factories_request_them(monkeypatch):
    """The GFS v17 radiation-input and start kernels compile only as their factories assemble them (no shared
    preamble, their own REAL defines, the strict header), so the stand-alone sweep names them fragments.
    Each precision is a composed unit whose source and options are the factory's own RawModule request,
    seen here independently through CuPy and the kernel manifest the factory records into."""
    import types
    import importlib
    manifest = importlib.import_module("woof.certify.kernel_manifest")  # the package exports a same-named function
    from woof import gfs_v17_start as start
    from woof.core import gfs_radiation_inputs as radiation

    units = {unit.key: unit for unit in composed_units(ROOT)}
    requests, recorded = [], []
    fake = types.SimpleNamespace(RawModule=lambda code=None, options=(), **_: requests.append((code, tuple(options))))
    monkeypatch.setattr(radiation, "cp", fake)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(manifest, "record_module",
                        lambda key, *, source, options, module=None: recorded.append((source, tuple(options))))
    expected = {}
    for label, fast in (("fast", True), ("strict", False)):
        radiation._module(fast)
        expected[f"composed:gfs_radiation_inputs[{label}]"] = requests[-1]
    for precision in ("double", "float"):
        start._module(precision)
        expected[f"composed:gfs_v17_start[{precision}]"] = requests[-1]
    assert recorded == requests  # the manifest names the compile that is made
    kernels = ROOT / "woof/core/kernels"
    for key, (source, options) in expected.items():
        unit = units[key]
        assert unit.source == source
        assert unit.options == options + RAW_MODULE_ROUTE_OPTIONS
        name = key.split(":")[1].split("[")[0]
        assert (kernels / f"{name}.cu").read_text(encoding="utf-8") in unit.source
    assert "#define GPUWM_STRICT 1" in units["composed:gfs_radiation_inputs[strict]"].source
    assert "GPUWM_STRICT" not in units["composed:gfs_radiation_inputs[fast]"].source.split("#ifdef GPUWM_STRICT")[0]
    assert "-DREAL=double" in units["composed:gfs_radiation_inputs[strict]"].options
    assert "-DREAL=float" in units["composed:gfs_radiation_inputs[fast]"].options
    assert "-DGFS_V17_START_REAL=double" in units["composed:gfs_v17_start[double]"].options
    assert "-DGFS_V17_START_REAL=float" in units["composed:gfs_v17_start[float]"].options


def test_factory_request_restores_cupy_and_the_manifest_when_the_factory_raises():
    import types
    import importlib
    manifest = importlib.import_module("woof.certify.kernel_manifest")  # the package exports a same-named function

    holder = types.SimpleNamespace(cp="the module's own")
    before_import, before_record = sys.modules.get("cupy"), manifest.record_module

    # A factory's own ``import cupy`` reads sys.modules; spelled out here so this CPU module carries
    # no cupy import for the conftest's device guard.
    def factory():
        sys.modules["cupy"].RawModule(code='extern "C" __global__ void f() {}', options=("-std=c++17",))
        raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"):
        raw_module_request(factory, cupy_holder=holder)
    assert holder.cp == "the module's own"
    assert sys.modules.get("cupy") is before_import
    assert manifest.record_module is before_record

    def two():
        sys.modules["cupy"].RawModule(code='extern "C" __global__ void f() {}')
        sys.modules["cupy"].RawModule(code='extern "C" __global__ void g() {}')

    with pytest.raises(RuntimeError, match="2 RawModule requests"):
        raw_module_request(two)


def _row(source, native_sites):
    native = {"sha256": "n" + source, "sites": native_sites}
    return {"source_sha256": source, "errors": {}, "native_errors": {}, "assessment": "static_diagnostic_only",
            "differences": {"sha256": "p" + source, "sites": {"100": 0}},
            "dataflow_differences": {"sha256": "d" + source, "sites": {"100": 0}},
            "native_differences": native, "native_dataflow_differences": native,
            "options": {"120": ["-arch=compute_120"], "100": ["-arch=compute_100"]}, "coverage": "compiled"}


def test_updated_baseline_keeps_unrun_rows_and_the_native_half_only_of_unchanged_sources(monkeypatch):
    import tools.cuda_rounding_check as check

    previous = {"schema": 1, "architectures": [120, 100], "inventory": {"cuda_files": []},
                "units": {"kept": _row("k", {"100": 3}), "same": _row("s", {"100": 5}),
                          "moved": _row("m-old", {"100": 7}), "gone": _row("g", {"100": 1}),
                          "captured:x": _row("c", {"100": 2})}}
    run = {"same": _row("s", {}), "moved": _row("m-new", {}), "new": _row("n", {})}
    monkeypatch.setattr(check, "baseline_manifest", lambda data: {"inventory": {"cuda_files": ["now"]},
                                                                  "units": {k: dict(v) for k, v in run.items()}})
    partial = updated_baseline(previous, {"architectures": [120, 100]}, native=False, complete=False)
    assert partial["inventory"] == {"cuda_files": ["now"]}
    assert partial["units"]["kept"] == previous["units"]["kept"]
    assert partial["units"]["same"]["native_differences"] == previous["units"]["same"]["native_differences"]
    empty = audit_record({"source_sha256": "", "errors": {}, "native_errors": {}, "compiled": {}})["native_differences"]
    assert partial["units"]["moved"]["source_sha256"] == "m-new"
    assert partial["units"]["moved"]["native_differences"] == empty
    assert partial["units"]["new"]["native_dataflow_differences"] == empty
    assert "gone" in partial["units"]
    complete = updated_baseline(previous, {"architectures": [120, 100]}, native=False, complete=True)
    assert set(complete["units"]) == {"same", "moved", "new", "captured:x"}
    native = updated_baseline(previous, {"architectures": [120, 100]}, native=True, complete=False)
    assert native["units"]["same"]["native_differences"] == {"sha256": "ns", "sites": {}}
    with pytest.raises(ValueError, match="target sequence"):
        updated_baseline(previous, {"architectures": [120, 90]}, native=True, complete=False)
    recorded = dict(previous, nvrtc_version=[13, 4])
    other = {"architectures": [120, 100], "nvrtc_version": [12, 9]}
    with pytest.raises(ValueError, match="recorded with NVRTC 13.4"):
        updated_baseline(recorded, other, native=True, complete=False)
    assert updated_baseline(recorded, other, native=True, complete=True)["nvrtc_version"] == [12, 9]
    assert updated_baseline(recorded, {"architectures": [120, 100]}, native=True,
                            complete=False)["nvrtc_version"] == [13, 4]


def test_actual_source_capture_keeps_options_and_restores_hooks_on_error(tmp_path):
    import json

    class Program:
        src = 'extern "C" __global__ void captured(float *x) { x[0] += 1.0f; }'

        def compile(self, options, log_stream=None):
            assert options == ("-arch=compute_120", "--ftz=false")
            return "compiled"

    class Compiler:
        _NVRTCProgram = Program

        @staticmethod
        def _compile_with_cache_cuda(source, options):
            assert options == ("-std=c++17",)
            return "cache_hit"

    original_cache = Compiler._compile_with_cache_cuda
    original_compile = Program.compile
    target = tmp_path / "nested" / "capture.json"
    with pytest.raises(ValueError, match="stop"):
        with capture_compiler_sources(target, Compiler):
            assert Compiler._compile_with_cache_cuda(Program.src, ("-std=c++17",)) == "cache_hit"
            assert Program().compile(("-arch=compute_120", "--ftz=false")) == "compiled"
            raise ValueError("stop")
    assert Compiler._compile_with_cache_cuda is original_cache
    assert Program.compile is original_compile
    units = json.loads(target.read_text())["units"]
    assert len(units) == 2
    assert units[0]["options"] == ["-std=c++17", "-ftz=true", "--device-as-default-execution-space"]
    assert units[1]["options"] == ["-arch=compute_120", "--ftz=false"]


def _rounding_workers() -> int:
    """Bounded CPU worker count for NVRTC rounding compilation."""
    default = min(16, max(4, (os.cpu_count() or 8) // 2))
    raw = os.environ.get("WOOF_CUDA_ROUNDING_WORKERS")
    if raw is not None and raw.strip():
        workers = int(raw)
    elif os.environ.get("WOOF_TEST_SERIAL", "").strip().lower() in ("1", "true", "yes"):
        workers = 1
    else:
        workers = default
    if workers < 1:
        raise ValueError("WOOF_CUDA_ROUNDING_WORKERS must be >= 1")
    return workers


def _rounding_unit_cache_key(source_sha256: str, options, nvrtc_version) -> str:
    """Deterministic memoization digest over (source_sha256, options, nvrtc_version)."""
    payload = {
        "source_sha256": source_sha256,
        "options": options,
        "nvrtc_version": list(nvrtc_version) if nvrtc_version is not None else None,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


#: The checker's own code: a change to how a unit is compiled or how its
#: signatures are read must miss the cache, even when no unit source moved.
_ROUNDING_CHECKER_FILES = (
    "tools/cuda_rounding_check.py",
    "tools/cuda_rounding_dataflow.py",
    "tools/cuda_rounding_native.py",
    "tools/literal_division_census.py",
    "woof/nvrtc_cache_key.py",
    "woof/cuda_subnormals.py",
)


def _file_identity(path) -> str | None:
    """Name, size and modification time of a compiler file, or None when absent."""
    if not path:
        return None
    candidate = Path(path)
    try:
        stat = candidate.stat()
    except OSError:
        return f"missing:{candidate}"
    return f"{candidate.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def _rounding_compiler_identity(*, nvrtc_version, arches, native: bool,
                                nvrtc_library: str | None = None,
                                nvdisasm: str | None = None) -> dict:
    """Everything outside the unit rows that can change a compiled signature.

    The tool's own per-unit reuse test keys each row on the unit source
    SHA-256 and the per-target options; this identity adds what that test
    cannot see: the checker's code, the CuPy build that hosts NVRTC, every
    NVRTC library under the toolkit (its patch level is not in
    ``nvrtc.getVersion()``), the native compiler pair and the toolkit path
    whose headers the kernels include.
    """
    from importlib import metadata

    checker = hashlib.sha256()
    for relative in _ROUNDING_CHECKER_FILES:
        path = ROOT / relative
        checker.update(relative.encode("utf-8") + b"\0")
        checker.update(path.read_bytes() if path.is_file() else b"<absent>")
        checker.update(b"\0")
    cupy_builds = sorted(f"{dist.metadata['Name']}=={dist.version}"
                         for dist in metadata.distributions()
                         if (dist.metadata["Name"] or "").lower().startswith("cupy"))
    toolkit = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME") or ""
    toolkit_nvrtc = []
    if toolkit:
        for folder in ("lib", "lib64", "bin"):
            base = Path(toolkit) / folder
            if base.is_dir():
                toolkit_nvrtc += [_file_identity(path) for path in sorted(base.glob("*nvrtc*"))]
    return {
        "checker_sha256": checker.hexdigest(),
        "cupy": cupy_builds,
        "nvrtc_version": list(nvrtc_version) if nvrtc_version is not None else None,
        "architectures": list(arches),
        "native": bool(native),
        "nvrtc_library": _file_identity(nvrtc_library),
        "nvdisasm": _file_identity(nvdisasm),
        "toolkit": toolkit,
        "toolkit_nvrtc": toolkit_nvrtc,
    }


def _identity_digest(identity: dict | None) -> str:
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _rounding_cache_path(
    cache_dir: Path,
    *,
    nvrtc_version,
    arches: tuple[int, ...],
    native: bool,
    nvrtc_library: str | None = None,
    identity: dict | None = None,
) -> Path:
    ver = ".".join(str(x) for x in nvrtc_version) if nvrtc_version else "unknown"
    arch_tag = "-".join(str(a) for a in arches)
    mode = "native" if native else "ptx"
    lib_tag = ""
    if native and nvrtc_library:
        lib_path = Path(nvrtc_library)
        try:
            stat = lib_path.stat()
            lib_digest = hashlib.sha256(
                f"{lib_path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8")
            ).hexdigest()[:12]
        except OSError:
            lib_digest = hashlib.sha256(str(nvrtc_library).encode("utf-8")).hexdigest()[:12]
        lib_tag = f"-{lib_digest}"
    id_tag = f"-{_identity_digest(identity)[:16]}" if identity is not None else ""
    return Path(cache_dir) / f"rounding-audit-nvrtc-{ver}-sm-{arch_tag}-{mode}{lib_tag}{id_tag}.json"


def _usable_reuse_audit(
    path: Path,
    *,
    nvrtc_version,
    arches: list[int],
    native: bool,
    identity: dict | None = None,
) -> bool:
    """Return True iff ``path`` is a valid prior audit from the same compiler and checker.

    An audit with no recorded NVRTC version, or (when ``identity`` is given)
    a different or absent compiler identity, is never reused.
    """
    if not path.is_file():
        return False
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cached, dict):
        return False
    if cached.get("architectures") != list(arches):
        return False
    cached_nvrtc = cached.get("nvrtc_version")
    if nvrtc_version is not None and (cached_nvrtc is None or list(cached_nvrtc) != list(nvrtc_version)):
        return False
    if native and cached.get("native") is not True:
        return False
    if identity is not None and cached.get("compiler_identity") != identity:
        return False
    return isinstance(cached.get("units"), list)


def _write_rounding_cache(
    cache_path: Path,
    compiled: dict,
    *,
    nvrtc_version,
    native: bool,
    identity: dict | None = None,
) -> None:
    """Atomically store a completed rounding audit for future unchanged-unit reuse."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    stamped = dict(compiled, nvrtc_version=list(nvrtc_version), native=bool(native))
    if identity is not None:
        stamped["compiler_identity"] = identity
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(stamped, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, cache_path)


def test_rounding_cache_misses_when_the_checker_or_compiler_changes(tmp_path, monkeypatch):
    fake_root = tmp_path / "root"
    (fake_root / "tools").mkdir(parents=True)
    checker = fake_root / "tools" / "cuda_rounding_check.py"
    checker.write_text("A = 1\n", encoding="utf-8")
    monkeypatch.setitem(globals(), "ROOT", fake_root)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    arguments = dict(nvrtc_version=[13, 0], arches=[120, 100], native=False)
    identity = _rounding_compiler_identity(**arguments)
    cache_dir = tmp_path / "cache"
    path = _rounding_cache_path(cache_dir, nvrtc_version=[13, 0], arches=(120, 100), native=False,
                                identity=identity)
    _write_rounding_cache(path, {"architectures": [120, 100], "units": []},
                          nvrtc_version=[13, 0], native=False, identity=identity)
    assert _usable_reuse_audit(path, **arguments, identity=identity)

    checker.write_text("A = 2\n", encoding="utf-8")
    changed = _rounding_compiler_identity(**arguments)
    assert changed["checker_sha256"] != identity["checker_sha256"]
    assert not _usable_reuse_audit(path, **arguments, identity=changed)
    assert _rounding_cache_path(cache_dir, nvrtc_version=[13, 0], arches=(120, 100), native=False,
                                identity=changed) != path

    native_tool = tmp_path / "nvdisasm"
    native_tool.write_bytes(b"x")
    assert _rounding_compiler_identity(**arguments, nvdisasm=str(native_tool)) != changed

    unstamped = tmp_path / "unstamped.json"
    unstamped.write_text(json.dumps({"architectures": [120, 100], "units": [], "nvrtc_version": [13, 0]}),
                         encoding="utf-8")
    assert not _usable_reuse_audit(unstamped, **arguments, identity=changed)
    no_version = tmp_path / "no-version.json"
    no_version.write_text(json.dumps({"architectures": [120, 100], "units": []}), encoding="utf-8")
    assert not _usable_reuse_audit(no_version, **arguments)


@pytest.fixture(scope="module")
def compiled_rounding_audit(tmp_path_factory):
    # Compilation is CPU-only and is enabled whenever a capable toolkit is
    # installed. It never requires an opt-in variable or a GPU owner hold.
    temporary = tmp_path_factory.mktemp("rounding-native")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", GPUWM_NO_LOCAL_GPU="1",
                       TMPDIR=str(temporary), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    probe = subprocess.run([sys.executable, "-m", "tools.cuda_rounding_check", "--compiler-info"],
                           cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
    assert probe.returncode == 0, probe.stderr[-4000:]
    information = json.loads(probe.stdout)
    if "unavailable" in information:
        pytest.skip(f"NVRTC compiler is unavailable: {information['unavailable']}")
    if not {100, 120}.issubset(information["supported_architectures"]):
        pytest.skip("installed NVRTC cannot target both sm_100 and sm_120")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    library = os.environ.get("WOOF_NVRTC_LIBRARY")
    native_tool = os.environ.get("WOOF_NVDISASM") or shutil.which("nvdisasm")
    if not library and os.environ.get("CUDA_PATH"):
        candidate = Path(os.environ["CUDA_PATH"]) / "lib" / "libnvrtc.so.13"
        if candidate.exists():
            library = str(candidate)
    if native_tool and not library:
        pytest.fail("nvdisasm is installed, but the matching NVRTC library was not found")
    result_file = temporary / "audit.json"
    arches = [120, 100]
    workers = str(_rounding_workers())
    command = [sys.executable, "-m", "tools.cuda_rounding_check", "--root", str(ROOT),
               "--arch", "120", "--arch", "100", "--operations", "--workers", workers,
               "--json", str(result_file),
               "--report-only"]
    if native_tool:
        command += ["--nvrtc-library", library, "--nvdisasm", native_tool]
    reuse_env = os.environ.get("WOOF_CUDA_ROUNDING_REUSE_AUDIT", "").strip()
    cache_dir_env = os.environ.get("WOOF_CUDA_ROUNDING_CACHE_DIR", "").strip()
    cache_path = None
    identity = None
    if reuse_env or cache_dir_env:
        identity = _rounding_compiler_identity(
            nvrtc_version=information["version"], arches=arches, native=bool(native_tool),
            nvrtc_library=library if native_tool else None,
            nvdisasm=native_tool or None)
    if reuse_env:
        reuse_path = Path(reuse_env)
        if _usable_reuse_audit(reuse_path, nvrtc_version=information["version"],
                               arches=arches, native=bool(native_tool), identity=identity):
            command += ["--reuse-audit", str(reuse_path)]
    elif cache_dir_env:
        cache_path = _rounding_cache_path(
            Path(cache_dir_env),
            nvrtc_version=information["version"],
            arches=tuple(arches),
            native=bool(native_tool),
            nvrtc_library=library,
            identity=identity,
        )
        if _usable_reuse_audit(cache_path, nvrtc_version=information["version"],
                               arches=arches, native=bool(native_tool), identity=identity):
            command += ["--reuse-audit", str(cache_path)]
    process = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True,
                             timeout=3600)
    assert process.returncode == 0, process.stderr[-4000:]
    compiled = json.loads(result_file.read_text(encoding="utf-8"))
    if cache_path is not None:
        _write_rounding_cache(cache_path, compiled,
                              nvrtc_version=information["version"],
                              native=bool(native_tool), identity=identity)
    results = [(row["unit"], audit_record(row)) for row in compiled["units"]]
    return baseline, results, bool(native_tool), information["version"]


@pytest.mark.timeout(3700)  # Let the fixture's bounded 3600 s audit finish.
def test_every_compiled_source_keeps_its_sm100_sm120_rounding_diagnostics(compiled_rounding_audit):
    baseline, results, native, version = compiled_rounding_audit
    # The signatures are one compiler's.  With another NVRTC (CuPy's CUDA 12 wheel ships 12.9) every unit
    # still has to compile for both targets from the audited source with the audited options.
    same_compiler = list(version) == list(baseline["nvrtc_version"])
    changes = []
    for key, record in results:
        expected = baseline["units"].get(key)
        if record["coverage"] != "compiled":
            changes.append(f"{key}: compile failed {record['errors']} {record['native_errors']}")
        elif expected is None:
            changes.append(f"{key}: new compiled source has no target-rounding audit")
        else:
            checked = ("source_sha256", "options")
            if same_compiler:
                checked += ("differences", "dataflow_differences")
            if same_compiler and native:
                checked += ("native_differences", "native_dataflow_differences")
            for field in checked:
                if record[field] != expected[field]:
                    changes.append(f"{key}: {field} changed")
    expected_keys = {key for key in baseline["units"] if not key.startswith("captured:")}
    actual_keys = {key for key, _ in results}
    changes.extend(f"{key}: audited source is no longer compiled" for key in sorted(expected_keys - actual_keys))
    assert not changes, (
        "Target rounding diagnostics changed. Equal FFMA totals do not establish identity; "
        "review the operand DAG and replay changed weather kernels before refreshing the audit.\n"
        + "\n".join(changes[:30]))
    if not same_compiler:
        pytest.skip(f"all {len(results)} units compile from their audited source and options; their signatures were "
                    f"recorded with NVRTC {'.'.join(map(str, baseline['nvrtc_version']))} and this is "
                    f"{'.'.join(map(str, version))}")


def test_every_unit_filter_names_a_unit():
    from tools.cuda_rounding_check import select_units
    zero_out = "operation:woof/core/microphysics.py:_mp_zero_out_kernel[8448b705c1]"
    units = [Unit("kernels:acoustic", "", ()), Unit(zero_out, "", ())]
    assert [unit.key for unit in select_units(units, ["acoustic", "_mp_zero_out"], operations=True)] == [
        "kernels:acoustic", zero_out]
    # Without --operations the operation units are not in the list. The other pattern matching
    # must not let this one drop out: that run would leave the row's native half unrecorded.
    with pytest.raises(ValueError, match=r"_mp_zero_out_kernel.*--operations"):
        select_units(units[:1], ["acoustic", zero_out], operations=False)
    with pytest.raises(ValueError, match="matched no source: nothing$"):
        select_units(units, ["nothing"], operations=True)
