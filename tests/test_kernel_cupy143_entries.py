"""The kernel plan names the disk entry the installed CuPy stores a kernel under, 14.2 and 14.3 alike; a process
without the plan asks for a shipped image under the program name the plan gives.

THE BREAKAGE THIS PREVENTS (17 Dec 2026): CuPy 14.3.0 keys its kernel cache by the header groups a source includes
(``cupy._core._header_cache_keys``), adds its header folders after keying and joins the key's parts with NUL, and
removed the ``_get_cupy_cache_key`` woof formed 14.2's key with (woof/kernel_plan.py ``_cupy_entry``).  The plan
uses the entry to skip a recorded kernel whose image is already on disk, and the pack builder names CuPy's program
after it; with 14.3 installed it raised for every request.

Real CuPy and NVRTC, no card: each request is CuPy's own (``cupy._core.core.compile_with_cache``), stopped at its
final NVRTC call, where CuPy has named its entry; the architecture selector CuPy memoizes per device is given its
explicit form.  Runs with whichever CuPy is installed (the GPU shard's venv resolves the extras fresh).
"""
from __future__ import annotations

import pytest

cupy = pytest.importorskip("cupy")

from woof import kernel_aot, kernel_pack  # noqa: E402


class _Stop(Exception):
    pass


CASES = [
    ("raw module", 'extern "C" __global__ void k(float* x){ x[0] = 1.0f; }', ("-std=c++17",), False, None),
    ("no fma", 'extern "C" __global__ void k2(double* x){ x[0] = 2.0; }', ("-std=c++17", "--fmad=false"), False, None),
    ("CuPy headers", 'extern "C" __global__ void k3(complex<float>* x){ x[0] = complex<float>(1, 2); }', (), True,
     None),
    ("templates", "template<typename T> __global__ void k4(T* x){ x[0] = T(3); }", ("-std=c++17",), False,
     ["k4<float>", "k4<double>"]),
]


@pytest.mark.parametrize("arch", ["89", "120"])
@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_the_plan_names_the_entry_the_installed_cupy_stores(monkeypatch, case, arch):
    from cupy._core import core
    from cupy.cuda import compiler

    from woof import kernel_plan

    _, source, options, headers, names = case
    seen = {}

    def final(source, options=(), arch=None, filename="kern.cu", name_expressions=None, *args, **kwargs):
        seen.update(source=source, options=list(options), filename=filename)
        raise _Stop

    monkeypatch.setattr(compiler, "_compile_using_nvrtc_no_warning", final)
    monkeypatch.setattr(compiler, "_get_arch_for_options_for_nvrtc",
                        lambda arch=None: (f"-arch=sm_{arch}", "cubin"))
    monkeypatch.setattr(kernel_plan, "_compiler", lambda: compiler)
    try:
        core.compile_with_cache(source, options, arch, prepend_cupy_headers=headers, name_expressions=names)
    except _Stop:
        pass
    if not seen.get("filename"):
        pytest.skip(f"CuPy {cupy.__version__} could not prepare the request here (no CUDA headers)")
    entry = seen["filename"][:-len(".cu")]
    named = {kernel_plan._cupy_entry({"source": seen["source"], "options": seen["options"],
                                      "name_expressions": names}, arch, extra)
             for extra in kernel_plan._cupy_extra_sources()}
    assert entry in named, (cupy.__version__, entry, named)


def _raw_row(key, blob):
    import base64
    import hashlib
    import lzma
    return {"module_key": key, "arch": "sm_120", "cubin_sha256": hashlib.sha256(blob).hexdigest(),
            "cubin_xz_base64": base64.b64encode(lzma.compress(blob)).decode("ascii")}


def test_a_process_without_the_plan_asks_for_its_image_under_the_source_name(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (3.0.18 first-run check, CuPy 14.3): the preparation's process has the image bridge
    but not the kernel plan's funnel, so CuPy's CUB any and count_nonzero reached NVRTC under CuPy's own program name,
    a hash that holds the install's folders.  No shipped row can hold that name, and every fresh install compiled the
    four reductions.  The raw bridge names the program from its source, as the funnel does, and serves the row."""
    from cupy.cuda import compiler
    from woof.kernel_warm_pack import program_name
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    monkeypatch.delenv("WOOF_AOT", raising=False)
    source = 'extern "C" __global__ void cupy_cub_any_pass1() {}'
    cupy_name = "0123456789abcdef0123456789abcdef01234567.cubin.cu"
    options = list(kernel_aot.effective_options(("--std=c++17",)))
    blob = b"\x7fELF" + b"r" * 64
    row = dict(_raw_row("nvrtc.raw." + kernel_aot.source_hash(source), blob), options=options,
               source_sha256=kernel_aot.source_hash(source), compiler_route=kernel_aot.RAW_ROUTE,
               compile_request=kernel_aot.raw_metadata({"filename": program_name(source, cupy_name),
                                                        "name_expressions": None, "cache_in_memory": False,
                                                        "method": None}))
    identity = {"nvrtc": [13, 4], "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92", "nvrtc_library_sha256": "d" * 64,
                "cupy_package": "cupy-cuda13x==14.3.0"}
    path = tmp_path / "pack.json"
    kernel_pack.write(path, identity, [row])
    pack = kernel_aot.Pack(path, identity=identity)
    calls = []
    monkeypatch.setattr(compiler, "_compile_using_nvrtc_no_warning",
                        lambda *args, **kwargs: calls.append(args) or (b"compiled", None))
    monkeypatch.setattr(compiler, "_get_arch_for_options_for_nvrtc", lambda arch=None: (f"-arch=sm_{arch}", "cubin"))
    kernel_aot._raw_bridge(None, pack)
    image, _mapping = compiler._compile_using_nvrtc_no_warning(source, tuple(options), "120", cupy_name)
    assert image == blob and calls == []
