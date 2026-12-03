"""The default global start runs the indexed nearest-point search on the card.

The CPU tests check a CPU copy of that search. This file runs the two CUDA
kernels that actually run, the frozen ``remap_gauss_masked`` and the indexed
``remap_gauss_masked_indexed`` with its start rings built on the card, on the
same inputs, and requires the same bits in every output and in ``how``.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = pytest.mark.gpu

SEA, LAND, ICE = 1, 2, 4


def _case(seed, ny, nx, n, land_frac, ice_frac):
    rng = np.random.default_rng(seed)
    u = rng.random((ny, nx))
    stype = np.where(u < land_frac, LAND, np.where(u < land_frac + ice_frac, ICE, SEA)).astype(np.uint8)
    # holes: some source points are invalid for every class (type 0)
    stype[rng.random((ny, nx)) < 0.05] = 0
    slat = np.linspace(89.0, -89.0, ny) if seed % 2 else np.linspace(-89.0, 89.0, ny)
    lat = np.deg2rad(rng.uniform(-90.0, 90.0, n))
    lon = np.deg2rad(rng.uniform(-180.0, 360.0, n))
    nf = 3
    src = rng.standard_normal((nf, ny * nx))
    return stype, slat, lat, lon, src


@requires_gpu
@pytest.mark.parametrize("seed,ny,nx,land,ice", [
    (1, 24, 48, 0.3, 0.1), (2, 37, 73, 0.02, 0.0), (3, 16, 31, 0.0, 0.01), (4, 61, 120, 0.6, 0.2)])
@pytest.mark.parametrize("cls", ["land", "water", "own", "categorical"])
def test_indexed_kernel_gives_the_frozen_kernels_bits(seed, ny, nx, land, ice, cls):
    import cupy as cp
    from woof import gfs_v17_start as gs

    stype, slat, lat, lon, src = _case(seed, ny, nx, 4096, land, ice)
    n = lat.size
    rng = np.random.default_rng(seed + 99)
    if cls == "land" or cls == "categorical":
        want, masks = np.full(n, LAND, np.uint8), (LAND,)
    elif cls == "water":
        want, masks = np.full(n, SEA | ICE, np.uint8), (SEA | ICE,)
    else:
        want, masks = rng.choice(np.array([SEA, LAND, ICE], np.uint8), n), (SEA, LAND, ICE)
    categorical = 1 if cls == "categorical" else 0
    nf = src.shape[0]
    dlon = 360.0 / nx
    maxr = max(nx, ny)
    block = 256
    grid = ((n + block - 1) // block,)
    g = dict(lat=cp.asarray(lat), lon=cp.asarray(lon), want=cp.asarray(want), slat=cp.asarray(slat),
             stype=cp.asarray(stype.ravel()), src=cp.asarray(src))

    old_out = cp.empty((nf, n), cp.float64)
    old_how = cp.empty(n, cp.int32)
    gs._module("double").get_function("remap_gauss_masked")(grid, (block,), (
        np.int32(n), g["lat"], g["lon"], g["want"], np.int32(nx), np.int32(ny), g["slat"], np.float64(0.0),
        np.float64(dlon), g["stype"], np.int32(nf), g["src"], np.int32(categorical), np.int32(maxr),
        old_out, old_how))

    imod = gs._indexed_module()
    ring = gs._gpu_start_ring(cp, imod, g["stype"], stype, nx, ny, masks, maxr)
    new_out = cp.empty((nf, n), cp.float64)
    new_how = cp.empty(n, cp.int32)
    imod.get_function("remap_gauss_masked_indexed")(grid, (block,), (
        np.int32(n), g["lat"], g["lon"], g["want"], np.int32(nx), np.int32(ny), g["slat"], np.float64(0.0),
        np.float64(dlon), g["stype"], np.int32(nf), g["src"], np.int32(categorical), np.int32(maxr),
        ring, np.int32(1 if len(masks) > 1 else 0), new_out, new_how))

    a, b = cp.asnumpy(old_out), cp.asnumpy(new_out)
    assert np.array_equal(cp.asnumpy(old_how), cp.asnumpy(new_how))
    assert np.array_equal(a.view(np.uint64), b.view(np.uint64))


@requires_gpu
def test_the_cases_reach_the_ring_search():
    # Sparse land: most cells find no land corner and take the ring search, so
    # the comparison above covers that path, not only the bilinear one.
    stype, slat, lat, lon, src = _case(2, 37, 73, 4096, 0.02, 0.0)
    eligible = (stype & LAND) != 0
    assert 0 < int(eligible.sum()) < stype.size // 10
