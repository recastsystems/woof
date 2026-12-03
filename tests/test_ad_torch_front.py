# SPDX-License-Identifier: Apache-2.0
"""The PyTorch front's engine table and import rules (no card, no PyTorch needed)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from woof.ad.torch import registry


def _fake(name="fake-engine"):
    noop = lambda *a, **k: None
    return registry.EngineAdapter(name=name, fields=("a",), prepare=noop, check=noop, copy_state=lambda s: s,
                                  get_field=noop, put_field=noop, advance=lambda s, c, n: s,
                                  gradient=lambda *a, **k: {})


def test_regional_engine_is_built_in():
    assert "arwen-regional" in registry.names()


def test_register_and_get_by_object_callable_and_string(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTERED", {})
    monkeypatch.setattr(registry, "_RESOLVED", {})
    registry.register("fake-engine", _fake())
    assert registry.get("fake-engine").fields == ("a",)
    registry.register("fake-callable", lambda: _fake("other-name"))
    assert registry.get("fake-callable").name == "fake-callable"
    monkeypatch.setitem(sys.modules, "fake_adapter_mod", type(sys)("fake_adapter_mod"))
    sys.modules["fake_adapter_mod"].adapter = _fake
    registry.register("fake-string", "fake_adapter_mod:adapter")
    assert registry.get("fake-string").name == "fake-string"
    assert {"fake-engine", "fake-callable", "fake-string"} <= set(registry.names())


def test_refusals(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTERED", {})
    monkeypatch.setattr(registry, "_RESOLVED", {})
    with pytest.raises(registry.UnknownEngine, match="no engine 'nowhere'"):
        registry.get("nowhere")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("arwen-regional", _fake())
    registry.register("bad", "no-colon")
    with pytest.raises(ValueError, match="module:attribute"):
        registry.get("bad")
    registry.register("not-an-adapter", lambda: 42)
    with pytest.raises(TypeError, match="not an EngineAdapter"):
        registry.get("not-an-adapter")


def test_importing_the_front_and_its_table_loads_no_torch_and_no_engine():
    code = ("import sys, woof.ad, woof.ad.torch, woof.ad.torch.registry as r; r.names(); "
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith('torch.') or m == 'cupy' "
            "or m.startswith('woof.ad.regional') or m.startswith('woof.core')]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_gpuwm_ad_does_not_import_the_front():
    code = "import sys, woof.ad; print([m for m in sys.modules if m.startswith('woof.ad.torch')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


# -- PyTorch and CuPy for different CUDA majors: refused by name (woof.nvrtc_pairing) ------------------------
# 2026-11-25: `pip install "recast-woof[gpu-cu13,regional-torch]"` resolved torch 2.10.0+cu128 beside cupy-cuda13x; once torch
# was imported CuPy bound torch's NVRTC 12.8 and every kernel failed to compile against the CUDA 13 headers.

from woof import nvrtc_pairing as NP


def test_a_torch_of_another_cuda_major_is_named_with_the_install_line():
    text = NP.pairing_problem("2.10.0+cu128", "12.8", 13, "cupy-cuda13x 14.2.0", platform="linux")
    assert "PyTorch 2.10.0+cu128 is a CUDA 12.8 build" in text
    assert "cupy-cuda13x 14.2.0" in text and "CUDA 13" in text
    assert 'pip install "recast-woof[gpu-cu13,regional-torch]"' in text
    text12 = NP.pairing_problem("2.15.0", "13.2", 12, "cupy-cuda12x 14.2.0", platform="linux")
    assert 'pip install "recast-woof[gpu-cu12,regional-torch-cu12]" "torch<2.11"' in text12
    win = NP.pairing_problem("2.10.0+cu128", "12.8", 13, "cupy-cuda13x 14.2.0", platform="win32")
    assert "https://download.pytorch.org/whl/cu130" in win
    assert NP.pairing_problem("2.15.0", "13.0", 13, "cupy-cuda13x 14.2.0") is None      # a matching pair
    assert NP.pairing_problem("2.15.0+cpu", None, 13, "cupy-cuda13x 14.2.0") is None    # CPU build: the bridge says
    assert NP.pairing_problem("2.15.0", "12.8", None, "cupy 14.2.0") is None            # unknown CuPy major


def test_a_bound_nvrtc_of_another_major_is_named_with_its_path():
    text = NP.nvrtc_problem((12, 8), "/env/nvidia/cuda_nvrtc/lib/libnvrtc.so.12", 13, "cupy-cuda13x 14.2.0",
                            "2.10.0+cu128", "12.8", platform="linux")
    assert "the NVRTC this process has loaded is 12.8 (/env/nvidia/cuda_nvrtc/lib/libnvrtc.so.12)" in text
    assert "PyTorch 2.10.0+cu128 (a CUDA 12.8 build) is loaded" in text
    assert 'pip install "recast-woof[gpu-cu13,regional-torch]"' in text
    assert NP.nvrtc_problem((13, 2), "", 13, "cupy-cuda13x 14.2.0") is None


def _fake_torch(tmp_path, cuda):
    pkg = tmp_path / "torch"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise RuntimeError('the fake torch was imported')\n")
    (pkg / "version.py").write_text(f"from typing import Optional\n__version__ = '2.10.0+cu128'\n"
                                    f"cuda: Optional[str] = {cuda!r}\n")
    return tmp_path


def _import_front(tmp_path, cuda):
    code = ("import sys, woof.nvrtc_pairing as p\n"
            "p.cupy_cuda_major = lambda: (13, 'cupy-cuda13x 14.2.0')\n"
            "try:\n    import woof.ad.torch\nexcept p.CudaPairingError as e:\n    print('REFUSED', e)\n"
            "else:\n    print('IMPORTED')\n"
            "print('torch imported:', 'torch' in sys.modules)\n")
    import os
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_fake_torch(tmp_path, cuda)),
                                                        os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)


def test_import_refuses_a_torch_for_another_cuda_major_without_importing_it(tmp_path):
    out = _import_front(tmp_path, "12.8")
    assert "REFUSED import woof.ad.torch: PyTorch 2.10.0+cu128 is a CUDA 12.8 build" in out.stdout, out.stdout + out.stderr
    assert 'recast-woof[gpu-cu13,regional-torch]' in out.stdout
    assert "torch imported: False" in out.stdout


def test_import_takes_a_torch_for_the_same_cuda_major(tmp_path):
    out = _import_front(tmp_path, "13.0")
    assert "IMPORTED" in out.stdout and "torch imported: False" in out.stdout, out.stdout + out.stderr


def test_the_nvrtc_check_runs_only_with_torch_loaded_and_refuses_by_name(monkeypatch):
    monkeypatch.setattr(NP, "_CHECKED", False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    def never():
        raise AssertionError("the check ran without PyTorch loaded")

    monkeypatch.setattr(NP, "_loaded_nvrtc", never)
    NP.refuse_mismatched_nvrtc()                                       # no PyTorch: nothing runs
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    monkeypatch.setattr(NP, "_loaded_nvrtc", lambda: ((12, 8), "/env/libnvrtc.so.12"))
    monkeypatch.setattr(NP, "_cupy_runtime_major", lambda: (13, "cupy-cuda13x 14.2.0"))
    monkeypatch.setattr(NP, "torch_build", lambda import_torch=False: ("2.10.0+cu128", "12.8"))
    with pytest.raises(NP.CudaPairingError, match=r"woof kernel compiler: the NVRTC this process has loaded is 12\.8"):
        NP.refuse_mismatched_nvrtc(where="woof kernel compiler")
    monkeypatch.setattr(NP, "_loaded_nvrtc", lambda: ((13, 2), "/env/libnvrtc.so.13"))
    NP.refuse_mismatched_nvrtc()                                       # a matching NVRTC passes, once
    assert NP._CHECKED


def test_the_kernel_compiler_identity_runs_the_nvrtc_check_when_torch_is_loaded(monkeypatch):
    pytest.importorskip("cupy")
    from woof import kernel_aot

    def refuse(**_k):
        raise NP.CudaPairingError("named")

    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    monkeypatch.setattr(NP, "refuse_mismatched_nvrtc", refuse)
    with pytest.raises(NP.CudaPairingError, match="named"):
        kernel_aot.compiler_identity()


def test_the_compile_hook_runs_the_nvrtc_check_before_cupys_own_kernels(monkeypatch):
    """A CuPy reduction can be a process's first compile, ahead of woof's compiler identity."""
    from woof import numerics

    calls = []

    class _Program:
        def compile(self, options=(), log_stream=None):
            return tuple(options)

    class _Compiler:
        _NVRTCProgram = _Program

        @staticmethod
        def _compile_with_cache_cuda(source, options, *args, **kwargs):
            return tuple(options)

    def refuse(**_k):
        calls.append(1)
        raise NP.CudaPairingError("named")

    monkeypatch.setattr(NP, "refuse_mismatched_nvrtc", refuse)
    monkeypatch.setattr(numerics, "_STATE", {})
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setattr("woof.hip_backend.install", lambda compiler: None)
    monkeypatch.setattr("woof.hip_backend.active", lambda: False)
    comp = _Compiler()
    numerics.install(comp)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert comp._compile_with_cache_cuda("src", ("-std=c++17",)) is not None    # no PyTorch: no check
    assert not calls
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    with pytest.raises(NP.CudaPairingError, match="named"):
        comp._compile_with_cache_cuda("src", ("-std=c++17",))
    with pytest.raises(NP.CudaPairingError, match="named"):
        comp._NVRTCProgram().compile(("-std=c++17",))


def test_the_check_module_loads_no_torch_and_no_cupy_at_import():
    code = ("import sys, woof.ad.torch.check as c; "
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith('torch.') or m == 'cupy']; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_the_front_finite_difference_uses_three_sizes_and_a_large_scale_unit_direction():
    import numpy as np
    from woof.ad.torch import check
    assert len(check.FD_SIZES) == 3 and list(check.FD_SIZES) == sorted(check.FD_SIZES, reverse=True)
    d = check._smooth(np.random.default_rng(0), (5, 24, 32))
    assert d.shape == (5, 24, 32) and abs(float(np.std(d)) - 1.0) < 1e-12
    spec = np.abs(np.fft.rfft2(d))
    assert float(spec[..., 8:-8, 8:].max()) < 1e-9 * float(spec.max())   # no small-scale modes


def test_engines_from_other_packages_join_by_entry_point(monkeypatch):
    class EP:
        group = registry.ENTRY_POINT_GROUP

        def __init__(self, name):
            self.name = name

        def load(self):
            return lambda: _fake("x")

    monkeypatch.setattr(registry, "_REGISTERED", {})
    monkeypatch.setattr(registry, "_RESOLVED", {})
    monkeypatch.setattr(registry, "_entry_points", lambda: {n: EP(n) for n in ("arwen-global", "hex", "woof-nam")})
    assert set(registry.names()) == {"arwen-regional", "arwen-global", "hex", "woof-nam"}
    assert registry.get("hex").name == "hex" and registry.get("arwen-global").fields == ("a",)
