# SPDX-License-Identifier: Apache-2.0
"""LT1 (woof.hex.limited_rings): the limited step of water, cloud and rain writes the nudged rings of a region's edge.

The breakage: native MPAS-A copies the limited step back to ring 2 only (the width of the specified zone taken for its border), so
rings 3 to 5 kept a half step without a limiter: half of what a source gave them, and water made between ring 2 and ring 3."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import limited_rings, numerics


@pytest.fixture()
def strip(monkeypatch, tmp_path):
    import shutil
    if shutil.which("g++") is None:
        pytest.skip("needs g++")
    from region_transport_host import Strip, install
    monkeypatch.delenv(limited_rings.ENV, raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    install(monkeypatch, tmp_path)
    return Strip()


def _by_ring(strip, values, ring):
    return values[..., :strip.cells][..., strip.rings[:strip.cells] == ring]


def test_an_even_source_arrives_whole_in_every_nudged_ring(strip):
    old = np.zeros((2, strip.levels, strip.cells + 1), "f4")
    out = strip.step(old, *strip.flow(.3), source=np.ones_like(old))
    for ring in range(6):
        np.testing.assert_allclose(_by_ring(strip, out, ring), 1., rtol=1e-6, err_msg=f"ring {ring}")


def test_no_water_is_made_between_the_rings(strip):
    """A cloud over rings 1 to 5 in an even wind: what the rings and the inside hold is what they held."""
    old = np.zeros((2, strip.levels, strip.cells + 1), "f4")
    old[..., 3:6] = [1., 2., 1.]                       # rings 4, 3 and 2 of the upwind side
    out = strip.step(old, *strip.flow(.3))
    np.testing.assert_allclose(out[..., :strip.cells].sum(-1), old[..., :strip.cells].sum(-1), rtol=1e-6)
    assert out.min() >= 0.


def test_an_exact_run_keeps_the_native_rings(strip, monkeypatch):
    old = np.zeros((2, strip.levels, strip.cells + 1), "f4")
    assert limited_rings.follow_native_exact()
    try:
        out = strip.step(old, *strip.flow(.3), source=np.ones_like(old))
    finally:
        monkeypatch.delenv(limited_rings.ENV)
    for ring, share in ((0, 1.), (1, 1.), (2, 1.), (3, .5), (4, .5), (5, .5)):
        assert _by_ring(strip, out, ring).mean() == pytest.approx(share, rel=1e-6), ring


def test_who_gets_which_rings(monkeypatch):
    monkeypatch.delenv(limited_rings.ENV, raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    assert limited_rings.last_ring() == 5 and limited_rings.receipt()["applied"]
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert limited_rings.last_ring() == 2 and limited_rings.receipt()["off"] == "strict numerics"
    monkeypatch.setenv(limited_rings.ENV, "1")
    assert limited_rings.last_ring() == 5 and not limited_rings.follow_native_exact()
    monkeypatch.setenv(limited_rings.ENV, "0")
    monkeypatch.setattr(numerics, "_mode", "fast")
    assert limited_rings.last_ring() == 2 and not limited_rings.receipt()["applied"]
    monkeypatch.setenv(limited_rings.ENV, "maybe")
    with pytest.raises(ValueError, match=limited_rings.ENV):
        limited_rings.last_ring()


def test_every_form_of_the_copy_back_takes_the_ring_as_a_number():
    """The kernels of one card, of ranks and of the RRFS suites hold no ring of their own."""
    import woof.hex.cuda_monotonic_rrfs as fork
    import woof.hex.cuda_transport_fast_v841 as fast
    import woof.hex.cuda_transport_v841 as base
    for text, count in ((fast._FAST_TRANSPORT_FCT_SOURCE, 1), (fast._FAST_TRANSPORT_FCT_SPLIT_SOURCE, 1)):
        assert text.count("if (bmc > regional)") == count and "bmc > 2" not in text
    assert "if (bmc > regional)" in fast._FAST_TRANSPORT_FCT_SPLITUH_W5_BODY
    assert "bdy_mask_cell[index % ncells] > regional" in base._CUDA_SOURCE
    assert "mask[c]<=lastring" in fork._CUDA_SOURCE and "mask[c]<=2" not in fork._CUDA_SOURCE


def test_the_strict_step_writes_the_same_rings(monkeypatch, tmp_path):
    import shutil
    if shutil.which("g++") is None:
        pytest.skip("needs g++")
    from woof.hex import cuda_transport_v841 as t
    from transport_host_launch import HostLaunch
    launch = HostLaunch(tmp_path, t._CUDA_SOURCE)
    rings, stage = np.arange(8, dtype="i4"), np.full(8, 5., "f4")
    seen = {}
    for word in ("0", "1"):
        monkeypatch.setenv(limited_rings.ENV, word)
        out = np.array([1, 1, 1, 1, 1, -1, 1, 1], "f4")
        launch("fct_copy_back_v841", 8, (np.int32(1), np.int32(1), np.int32(8), np.int32(limited_rings.last_ring()), rings, stage, out))
        seen[word] = out.tolist()
    assert seen == {"0": [1, 1, 1, 5, 5, 5, 5, 5], "1": [1, 1, 1, 1, 1, 0, 5, 5]}


def test_the_recording_for_the_derivative_keeps_the_rings_its_kernel_is_of():
    from woof.hex.ad.record import route
    assert all(route.words(name)[limited_rings.ENV] == "0" for name in ("derivative", "hrrrv5-rules"))


def _pull(tmp_path, name, scalars, driving, dt=20., dt_rk=20.):
    """One pull of ``name`` on the strip's rings; edges as wide as the cells are apart times .577, as on a hexagonal mesh."""
    import shutil
    if shutil.which("g++") is None:
        pytest.skip("needs g++")
    from woof.hex import cuda_regional_v841 as r
    from region_transport_host import Strip
    from transport_host_launch import HostLaunch
    strip = Strip(levels=scalars.shape[1]); m, n = strip.mesh, strip.cells
    launch, rings, updates = HostLaunch(tmp_path, r.CUDA_REGIONAL_SOURCE), strip.rings[:n], np.zeros_like(scalars)
    relax, spec = (np.ascontiguousarray(np.flatnonzero(where), "i4") for where in ((rings > 1) & (rings < 6), rings > 5))
    dv, near = np.full(strip.edges + 1, 3 * .577, "f4"), np.ones(strip.edges + 1, "f4")      # six edges' worth in two
    launch(name, scalars.shape[0] * scalars.shape[1] * (relax.size + spec.size),
           (*map(np.int32, (*scalars.shape, strip.edges + 1, 2, relax.size, spec.size)), np.float32(10 * dt), np.float32(dt_rk),
            np.float32(5), relax, spec, strip.rings, np.ones(n + 1, "f4"), m.n_edges_on_cell, m.edges_on_cell, m.cells_on_edge,
            m.edge_sign_on_cell, dv, near, scalars, driving, updates))
    return strip, updates, np.concatenate([relax, spec])


def test_the_pull_takes_from_a_cell_no_more_than_it_holds(tmp_path):
    """A cloud in the boundary file over ring 4 that the model does not have, and a trace of cloud beside it."""
    cells = 24
    scalars, driving = np.zeros((1, 1, cells), "f4"), np.zeros((1, 1, cells), "f4")
    driving[0, 0, 3], scalars[0, 0, 4] = 1e-3, 1e-5                       # rings 4 and 3 of the left side
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
    strip, native, _ = _pull(tmp_path / "a", "regional_bdy_adjust_scalars_compute_v841", scalars, driving)
    assert strip.cells + 1 == cells and native.min() < -1e-5              # what the breakage was
    strip, held, _ = _pull(tmp_path / "b", "regional_bdy_adjust_scalars_held_v841", scalars, driving)
    assert held.min() >= -1e-12
    # What ring 4 is meant to get from the file (a fifth of .06 of what it lacks) and ring 3's own trace, at ring 4's strength.
    assert held.sum() - scalars.sum() == pytest.approx(.012 * 1e-3 + (.06 / .04 - 1) * 1e-5, rel=.05)
    assert np.maximum(native, 0).sum() - scalars.sum() > 6 * (held.sum() - scalars.sum())


def test_a_pull_with_water_enough_gives_the_native_words(tmp_path):
    draw = np.random.default_rng(3)
    scalars, driving = (draw.uniform(.8e-3, 1e-3, (3, 2, 24)).astype("f4") for _ in range(2))
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
    out = [_pull(tmp_path / f, f"regional_bdy_adjust_scalars_{name}_v841", scalars, driving)[1] for f, name in (("a", "compute"), ("b", "held"))]
    assert out[0].min() >= 0 and out[0].tobytes() == out[1].tobytes()


def test_the_processor_form_of_the_held_pull_gives_the_kernels_words(tmp_path):
    from types import SimpleNamespace
    from woof.hex.regional_v841 import bdy_adjust_scalars
    draw = np.random.default_rng(11)
    scalars, driving = (np.maximum(draw.normal(0, 1e-3, (3, 2, 24)), 0).astype("f4") for _ in range(2))
    strip, held, cells = _pull(tmp_path, "regional_bdy_adjust_scalars_held_v841", scalars, driving)
    m, out, rings = strip.mesh, scalars.copy(), strip.rings
    mesh = SimpleNamespace(nEdgesOnCell=m.n_edges_on_cell, edgesOnCell=m.edges_on_cell, cellsOnEdge=m.cells_on_edge,
                           dvEdge=np.full(strip.edges + 1, 3 * .577, "f4"), dcEdge=np.ones(strip.edges + 1, "f4"))
    relax, spec = (np.flatnonzero(where[:strip.cells]) for where in ((rings > 1) & (rings < 6), rings > 5))
    bdy_adjust_scalars(mesh, masks=SimpleNamespace(bdy_mask_cell=rings, relax_cells=relax, spec_cells=spec, nudged_cells=np.r_[relax, spec]),
                       mesh_scaling_regional_cell=np.ones(24, "f4"), scalars_new=out, scalars_driving=driving, dt=20., dt_rk=np.float32(20), held=True)
    assert out[:, :, cells].tobytes() == held[:, :, cells].tobytes() and held[:, :, relax].min() > -1e-9


def test_who_gets_which_pull(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    for word, name in ((None, "held"), ("0", "compute"), ("1", "held")):
        monkeypatch.delenv(limited_rings.ENV, raising=False) if word is None else monkeypatch.setenv(limited_rings.ENV, word)
        assert limited_rings.pull_kernel() == f"regional_bdy_adjust_scalars_{name}_v841"
