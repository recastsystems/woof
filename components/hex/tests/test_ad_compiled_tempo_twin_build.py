# SPDX-License-Identifier: Apache-2.0
"""--compiled-tempo zero-tape builds its twin module by the engine's rule for the card and the compiler.

THE BREAKAGE (8 Dec 2026, RTX 5090, compute capability 12.0, cupy-cuda12x NVRTC 12.9.86): NVRTC 12 builds the TEMPO
twin's reverse wrong for a compute capability 12.x card; tests/test_ad_compiled_tempo_fast_gpu.py failed 9 of 24 there
(the reverse up to 4.0e-3 from its own tangent) and passed 24 of 24 with the twin built as compute_89 PTX; NVRTC 13.2
and 13.5 build it wrong too (1 of 24 failed, z_interface 1.13e-4), and pass with the same PTX build.  The rule
is the engine's (gpuwm 3.0.14, ``tempo325_ad_fast.twin_compile_target``); an engine without it builds as before.
No card needed: CuPy's compiler entry points are stood in for.
"""
from __future__ import annotations

import sys
import types

import pytest


@pytest.fixture
def fakes(monkeypatch):
    cp = pytest.importorskip("cupy")
    built = []
    monkeypatch.setattr(cp, "RawModule", lambda **kw: built.append(("cubin", kw)) or "cubin-module")
    monkeypatch.setattr(cp.cuda.nvrtc, "getVersion", lambda: (12, 9))
    monkeypatch.setattr(cp.cuda, "Device", lambda *a: types.SimpleNamespace(compute_capability="120"))
    return built


def _engine(monkeypatch, target):
    mod = types.ModuleType("woof.ad.gfs_v17.analytical.tempo325_ad_fast")
    calls = []
    mod.twin_compile_target = lambda ver, cc: (calls.append((tuple(ver), cc)), target)[1]
    mod.load_twin_module = lambda source, opts, tgt: (calls.append(("ptx", tgt, opts)), "ptx-module")[1]
    monkeypatch.setitem(sys.modules, "woof.ad.gfs_v17.analytical.tempo325_ad_fast", mod)
    return calls


def test_an_nvrtc_12_build_on_a_cc_12_card_takes_the_engines_ptx_route(monkeypatch, fakes):
    from woof.hex.ad.compiled import tempo_fast as T
    calls = _engine(monkeypatch, "compute_89")
    assert T._module("src", 59) == "ptx-module"
    assert calls[0] == ((12, 9), "120")
    assert calls[1][0] == "ptx" and calls[1][1] == "compute_89" and "-DTEMPO_NZ_MAX=59" in calls[1][2]
    assert fakes == []


def test_every_other_pair_keeps_the_nvrtc_cubin_build(monkeypatch, fakes):
    from woof.hex.ad.compiled import tempo_fast as T
    _engine(monkeypatch, None)
    assert T._module("src", 59) == "cubin-module"
    assert fakes[0][1]["code"] == "src" and fakes[0][1]["backend"] == "nvrtc"


@pytest.mark.parametrize("ver", [(12, 9), (13, 2), (13, 4), (13, 5)])
def test_the_installed_engines_rule_builds_every_nvrtc_on_a_cc_12_card_as_ptx(ver):
    """THE BREAKAGE (8 Dec 2026, RTX 5070 Ti and RTX 5090, cupy-cuda13x NVRTC 13.2 and 13.5): the card build of the
    generated TEMPO reverse misses its own tangent in one column of the 3 km start, and
    tests/test_ad_compiled_tempo_fast_gpu.py failed 1 of 24 (z_interface 1.13e-4); compute_89 PTX passes.  The engine
    rule of gpuwm 3.0.14 before that fix returned None under NVRTC 13.  An engine with no rule is skipped."""
    F = pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")
    if not hasattr(F, "twin_compile_target"):
        pytest.skip("the installed engine has no twin compile rule (before woof 3.0.14)")
    assert F.twin_compile_target(ver, "120") == "compute_89"
    assert F.twin_compile_target(ver, "89") is None


def test_an_engine_without_the_rule_builds_as_before(monkeypatch, fakes):
    from woof.hex.ad.compiled import tempo_fast as T
    monkeypatch.setitem(sys.modules, "woof.ad.gfs_v17.analytical.tempo325_ad_fast",
                        types.ModuleType("woof.ad.gfs_v17.analytical.tempo325_ad_fast"))
    assert T._module("src", 59) == "cubin-module"
