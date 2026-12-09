"""GPUWM_SMAG_W_STRESS_CACHE (opt-in, experimental): the W face-deformation
route of the diff_opt=2 horizontal stress divergence.

The breakage this prevents: the opt-in route (smag2d_wfaces.cu
``wrf_smag_w_deformation`` + ``wrf_smag_hd_w_faces``) drifting from the
reference ``wrf_smag_hd_w`` words, reading its borrowed face workspaces
before writing them, being selected by default or while a launch stream
is recorded for the adjoint, or its unit no longer being smag2d's module
source with the route appended.

Scope: the 16 synthetic cases below are word for word; a real 3 km state under
default numerics is not (smag2d_wfaces.cu header), so this test does not
stand for that case.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu

SWITCH = "GPUWM_SMAG_W_STRESS_CACHE"


@pytest.mark.parametrize("value,selected", [
    (None, False), ("0", False), ("false", False), ("off", False), ("", False),
    ("1", True)])
def test_the_switch_is_off_unless_set(monkeypatch, value, selected):
    from woof.core import ad_seams, dycore, launch_observer

    # The switch alone decides here: a recorded launch stream (an attached seam handler or launch observer,
    # which another test in the same process can leave behind) keeps the reference kernel by design.
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert dycore._smag_w_stress_cache_selected() is selected


@pytest.mark.parametrize("recorder", ["seam_handler", "launch_observer"])
def test_a_recorded_launch_stream_keeps_the_reference_kernel(monkeypatch, recorder):
    from woof.core import ad_seams, dycore, launch_observer

    monkeypatch.setenv(SWITCH, "1")
    if recorder == "seam_handler":
        monkeypatch.setattr(ad_seams, "HANDLER", lambda *args, **kwargs: None)
    else:
        monkeypatch.setattr(launch_observer, "OBSERVER", lambda *args: None)
    assert dycore._smag_w_stress_cache_selected() is False


def test_the_unit_is_smag2d_with_the_route_appended():
    from woof.core import kernels

    smag2d = kernels.module_source("smag2d")
    unit = kernels.module_source("smag2d_wfaces")
    assert unit.startswith(smag2d)
    tail = unit[len(smag2d):]
    assert "void wrf_smag_w_deformation(" in tail and "void wrf_smag_hd_w_faces(" in tail
    assert "smag2d_wfaces" in kernels._DIFFUSION_MODULES
    assert kernels.module_options("smag2d_wfaces") == kernels.module_options("smag2d")
    # smag2d.cu #undefs its grid macros; the unit restates them verbatim.
    smag = (kernels._KDIR / "smag2d.cu").read_text(encoding="utf-8")
    start = smag.index("#define WRF_SMAG_GRID_ARGS")
    macros = smag[start:smag.index('extern "C" __global__', start)]
    assert macros.count("#define") == 2 and macros in tail


def _launch(dycore, state, cfg, km, initial, monkeypatch, enabled):
    if enabled:
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.delenv(SWITCH, raising=False)
    seen = []
    lookup = dycore.get_kernel

    def spy(module, name, *args):
        seen.append((module, name))
        return lookup(module, name, *args)

    monkeypatch.setattr(dycore, "get_kernel", spy)
    out = initial.copy()
    dycore.launch_wrf_smag2d_hd(state, cfg, state.w, km, out, stagger="z",
                                time_t=False)
    monkeypatch.setattr(dycore, "get_kernel", lookup)
    return out, seen


@requires_gpu
@pytest.mark.parametrize("shape", [(8, 7, 11), (12, 1, 13), (9, 5, 1), (36, 97, 125)],
                         ids=["8x7x11", "12x1x13", "9x5x1", "36x97x125"])
@pytest.mark.parametrize("mode", ["periodic", "open_x", "open_y", "specified"])
def test_the_face_route_writes_the_reference_words(monkeypatch, shape, mode):
    import cupy as cp

    from woof.core import dycore
    from woof.verify.npref import random_acoustic_state

    nz, ny, nx = shape
    flat = ny == 1
    state, cfg = random_acoustic_state(
        seed=708, nz=nz, ny=ny, nx=nx, hill_height=0.0 if flat else 80.0,
        hybrid_opt=2, moist=nx != 1, msf_amp=0.0 if flat else 0.1)
    if mode != "periodic":
        cfg = replace(cfg, **{mode: True})
    z, y, x = np.indices((nz, ny, nx))
    km = cp.asarray((5.0 + (0.1 * z + 1.2 * y + 2.3 * x) % 83.0).astype(np.float32))
    # A nonzero incoming tendency exposes any change in the final +=.
    rng = np.random.default_rng(607)
    initial = cp.asarray(rng.normal(0.0, 1e-3, state.w.shape).astype(np.float32))
    # Poison the borrowed face workspaces: the route must write before it reads.
    for slot, face in (("diff6_x", (nz, ny, nx + 1)), ("diff6_y", (nz, ny + 1, nx))):
        state.scratch(face, slot)[...] = cp.float32(np.nan)

    reference, seen_off = _launch(dycore, state, cfg, km, initial, monkeypatch, False)
    candidate, seen_on = _launch(dycore, state, cfg, km, initial, monkeypatch, True)
    assert seen_off == [("smag2d", "wrf_smag_hd_w")]
    assert seen_on == [("smag2d_wfaces", "wrf_smag_w_deformation"),
                       ("smag2d_wfaces", "wrf_smag_hd_w_faces")]
    want = cp.asnumpy(reference).view(np.uint32)
    got = cp.asnumpy(candidate).view(np.uint32)
    assert np.count_nonzero(cp.asnumpy(reference) != cp.asnumpy(initial)) > 0
    assert np.count_nonzero(want != got) == 0
