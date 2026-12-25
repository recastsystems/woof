# SPDX-License-Identifier: Apache-2.0
"""The recorded route's derivative of the limiter's last step in clear air, and how it reaches a published kernel set.

THE BREAKAGE: every published operator-row kernel set held a ``fct_finish_v841`` derivative that gave cloud and rain none
where there is none (the forward's ``max(0, value)`` on its tie), so an analysis could never add any. The tangent and the
reverse lost it alike, so the dot tests passed. The repaired images ship in the package (``data/ad-kset-repairs``) and
``woof.hex.ad.kset_repair`` lays them over a set that holds a listed image."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from woof.hex.ad import kset_repair as K
from test_ad_compiled_clear_air import MAX_EDGES, NCELLS, NEDGES, NLEV, NTR, _launch_arguments

F = "fct_finish_v841"
TREE = Path(__file__).resolve().parent.parent


def test_the_shipped_images_are_the_listed_ones():
    assert set(K.table()) == {F, "fct_copy_back_v841"}
    for images in K.table().values():
        for entry in images.values():
            assert hashlib.sha256((K.DATA / entry["file"]).read_bytes()).hexdigest() == entry["sha256"], entry["file"]
            if (TREE / "ad" / "kset" / "int7f").is_dir():      # (WOOF) the generated sources stay in the gpuwm-hex repository
                assert (TREE.parent / entry["source"]).is_file()


def test_a_listed_image_is_replaced_and_every_other_file_kept(tmp_path, monkeypatch):
    base = tmp_path / "kset"
    (base / "cubins").mkdir(parents=True)
    (base / "derived").mkdir()
    (base / "derived" / "topology.bin").write_bytes(b"mesh")
    (base / "cubins" / f"{F}.fatbin").write_bytes(b"published")
    (base / "cubins" / "other.fatbin").write_bytes(b"other")
    assert K.ensure(base / "cubins", tmp_path / "cache") == {}
    entry = next(iter(K.table()[F].values()))
    monkeypatch.setattr(K, "table", lambda: {F: {hashlib.sha256(b"published").hexdigest(): entry}})
    got = K.ensure(base / "cubins", tmp_path / "cache")["cubins"]
    assert hashlib.sha256((got / f"{F}.fatbin").read_bytes()).hexdigest() == entry["sha256"]
    assert (got / "other.fatbin").read_bytes() == b"other"
    assert (got.parent / "derived" / "topology.bin").read_bytes() == b"mesh"
    assert (base / "cubins" / f"{F}.fatbin").read_bytes() == b"published"
    assert K.ensure(base / "cubins", tmp_path / "cache")["cubins"] == got


@pytest.mark.skipif(not (TREE / "ad" / "kset" / "int7f").is_dir(), reason="(WOOF) the generated sources stay in the gpuwm-hex repository")
def test_the_recipe_builds_the_shipped_image():
    recipe = json.loads((TREE / "ad" / "kset" / "int7f" / "recipe.json").read_text(encoding="utf-8"))
    row = next(r for r in recipe["rows"] if r["function"] == F)
    assert row["fatbin_sha256"] in {e["sha256"] for e in K.table()[F].values()}
    for name, want in row["source_sha256"].items():
        assert hashlib.sha256((TREE.parent / name).read_bytes()).hexdigest() == want, name


def _launch(cp, module, entry, blocks, block, args):
    failure = cp.zeros(40, cp.int32)
    module.get_function(f"{F}__{entry}")((blocks,), (block,), (*args, failure) if entry != "tl" else
                                         (*args, failure, cp.zeros(64, cp.uint32)))
    assert not cp.asnumpy(failure).any(), (entry, np.flatnonzero(cp.asnumpy(failure)))


@pytest.mark.gpu
@pytest.mark.parametrize("two_launch", [False, True])
def test_the_recorded_tangent_and_reverse_carry_what_is_added_to_clear_air(two_launch):
    cp = pytest.importorskip("cupy")
    try:
        arch = "sm_" + cp.cuda.Device().compute_capability
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs a CUDA card")
    name = f"{F}.two-launch.{arch}.fatbin" if two_launch else f"{F}.{arch}.fatbin"
    if not (K.DATA / name).is_file():
        pytest.skip(f"no shipped image for {arch}")
    from woof.hex import cuda_transport_v841 as transport
    module = cp.cuda.Module()
    module.load_file(str(K.DATA / name))
    args, _cells = _launch_arguments(cp)
    ints, (counts, edges, signs, area, rdzw, hres, vres, density, mass, out) = args[:5], args[5:]
    primal = [counts, edges, signs, area, rdzw, hres, vres, density, mass]
    rng = np.random.default_rng(3)
    host = [cp.asnumpy(a) for a in (hres, vres, density, mass)]
    step = [0.05 * rng.standard_normal(host[0].shape), np.zeros(host[1].shape), 0.1 * rng.standard_normal(host[2].shape),
            np.where(host[3] == 0, 0.3 + rng.random(host[3].shape), rng.standard_normal(host[3].shape))]
    step[1][:, 1:NLEV] = 0.05 * rng.standard_normal((NTR, NLEV - 1, NCELLS))

    def forward(h):
        moved = [cp.asarray(a.astype(np.float64) + h * d, dtype=cp.float32) for a, d in zip(host, step)]
        y = cp.zeros_like(out)
        transport._kernel(F)((1,), (128,), (*ints, *primal[:5], *moved, y))
        return cp.asnumpy(y).astype(np.float64)

    h = 2.0 ** -7
    slope = (forward(h) - forward(0.0)) / h
    assert slope[0].min() > 0.0                                                   # species 0: clear air everywhere
    tangent = cp.zeros_like(out)
    _launch(cp, module, "tl", 1, 128, (*ints, *primal, out, *(cp.zeros_like(a) for a in (signs, area, rdzw)),
                                       *(cp.asarray(d, dtype=cp.float32) for d in step), tangent))
    tangent = cp.asnumpy(tangent).astype(np.float64)
    np.testing.assert_allclose(tangent, slope, rtol=0, atol=2e-2 * np.abs(slope).max())

    seed = rng.standard_normal(tangent.shape).astype(np.float32)
    b_out, b = cp.asarray(seed), [cp.zeros_like(a) for a in (hres, vres, density, mass)]
    slots = [[c * MAX_EDGES + s for c in range(NCELLS) for s in range(MAX_EDGES) if int(edges[c, s]) == e]
             for e in range(NEDGES)]
    offsets = cp.asarray(np.cumsum([0] + [len(s) for s in slots]), dtype=cp.int32)
    owners = cp.asarray(sum(slots, []), dtype=cp.int32)
    if two_launch:
        w, gate = cp.zeros_like(out), cp.zeros(out.size, cp.uint8)
        _launch(cp, module, "ad", 1, 256, (*ints, *primal, b_out, b[2], b[3], w, gate))
        _launch(cp, module, "ad_gather", 1, 256, (*ints, signs, area, rdzw, b_out, b[0], b[1], offsets, owners, w, gate))
        assert not cp.asnumpy(b_out).any()
    else:
        _launch(cp, module, "ad", 1, 128, (*ints, *primal, b_out, *(cp.zeros_like(a) for a in (signs, area, rdzw)), *b))
        _launch(cp, module, "ad_edges", 1, 128, (*ints, *primal, b_out, b[0], offsets, owners))
    got = sum(float((cp.asnumpy(g).astype(np.float64) * d).sum()) for g, d in zip(b, step))
    assert got == pytest.approx(float((tangent * seed).sum()), rel=1e-5)
    assert np.all(cp.asnumpy(b[3])[0] != 0.0)


@pytest.mark.gpu
def test_the_regions_second_floor_keeps_what_the_limiter_let_through():
    # Breakage it prevents: a region floors the new value at zero once more (fct_copy_back_v841), and the published
    # derivative took the constant on that tie: 0.3 g/kg of cloud water in clear air, 15 one-minute steps of the packed
    # 12 km example, read -0.0098 K for the forecast's -0.172 with the limiter repaired and this left as it was.
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.Device().compute_capability
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs a CUDA card")
    from woof.hex import cuda_transport_v841 as transport
    name = "fct_copy_back_v841"
    module = cp.cuda.Module()
    module.load_file(str(K.DATA / next(iter(K.table()[name].values()))["file"]))
    nt, nl, nc = 2, 5, 40
    n, rng = nt * nl * nc, np.random.default_rng(5)
    ints = tuple(np.int32(v) for v in (nt, nl, nc, 2))        # 2: the last ring a recording's limited step writes (LT1)
    mask = np.array([0, 1, 2, 3, 7] * 8, np.int32)
    ring = np.broadcast_to(mask > 2, (nt, nl, nc)).ravel()
    stage = rng.random(n).astype(np.float32)
    value = np.where(rng.random(n) < 0.5, 0.0, rng.random(n)).astype(np.float32)
    d_stage = rng.random(n).astype(np.float32)
    d_value = np.where(value == 0, rng.random(n), rng.standard_normal(n)).astype(np.float32)      # an empty cell only gains

    def forward(h):
        out = cp.asarray(value + np.float32(h) * d_value)
        transport._kernel(name)((4,), (128,), (*ints, cp.asarray(mask), cp.asarray(stage + np.float32(h) * d_stage), out))
        return cp.asnumpy(out).astype(np.float64)

    h = 2.0 ** -9
    slope = (forward(h) - forward(0.0)) / h
    fail, seen = cp.zeros(4, cp.int32), cp.zeros(8, cp.uint32)
    tangent = cp.asarray(d_value)
    module.get_function(name + "__tl")((4,), (128,), (*ints, cp.asarray(mask), cp.asarray(stage), cp.asarray(value),
                                                     cp.asarray(d_stage), tangent, seen, fail))
    tangent = cp.asnumpy(tangent).astype(np.float64)
    np.testing.assert_allclose(tangent, slope, rtol=0, atol=1e-3)
    assert np.array_equal(tangent[~ring & (value == 0)], d_value[~ring & (value == 0)].astype(np.float64))
    seed = rng.standard_normal(n).astype(np.float32)
    b_stage, b_out, b_pre = cp.zeros(n, cp.float32), cp.asarray(seed), cp.zeros(n, cp.float32)
    module.get_function(name + "__ad")((4,), (128,), (*ints, cp.asarray(mask), cp.asarray(stage), cp.asarray(value),
                                                     b_stage, b_out, b_pre, seen, fail))
    got = float(cp.asnumpy(b_stage).astype(np.float64) @ d_stage + cp.asnumpy(b_pre).astype(np.float64) @ d_value)
    assert got == pytest.approx(float(tangent @ seed), rel=1e-6)
    assert not cp.asnumpy(b_out).any() and not cp.asnumpy(fail).any()
