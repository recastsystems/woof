"""Cold-start CPU unit tests: bit-exact indexed gfs_v17_start remapping, module memo, ozone decode, and AOT pack digest."""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import distance_transform_cdt

from woof import gfs_v17_start as gs
from woof import kernel_aot


def _assert_bit_exact(a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert np.array_equal(a.view(np.uint64), b.view(np.uint64))


@pytest.mark.parametrize(
    "shape,kind",
    [
        ((16, 32), "empty"),
        ((16, 32), "full"),
        ((16, 32), "single_seam"),
        ((32, 64), "ice_cap"),
        ((37, 73), "sparse_random"),
        ((12, 1), "nx1"),
        ((12, 2), "nx2"),
        ((1, 25), "ny1"),
    ],
)
def test_compute_start_ring_exact_vs_scipy_cdt(shape, kind):
    ny, nx = shape
    rng = np.random.default_rng(100 + ny * 7 + nx)
    if kind == "empty":
        mask = np.zeros((ny, nx), dtype=bool)
    elif kind == "full":
        mask = np.ones((ny, nx), dtype=bool)
    elif kind == "single_seam":
        mask = np.zeros((ny, nx), dtype=bool)
        mask[ny // 2, 0] = True
    elif kind == "ice_cap":
        lat = np.linspace(90.0, -90.0, ny)[:, None]
        mask = (np.abs(lat) > 75.0) & np.ones((ny, nx), dtype=bool)
    elif kind == "sparse_random":
        mask = rng.random((ny, nx)) < 0.015
        mask[0, nx - 1] = True
    else:
        mask = rng.random((ny, nx)) < 0.2
        if not mask.any():
            mask[0, 0] = True

    got = gs.compute_start_ring(mask)
    assert got.dtype == np.int32 and got.shape == (ny, nx)
    if not mask.any():
        assert np.all(got == max(nx, ny) + 1)
    else:
        tripled = np.concatenate((mask, mask, mask), axis=1)
        ref = distance_transform_cdt(~tripled, metric="chessboard")[:, nx : 2 * nx].astype(np.int32)
        assert np.array_equal(got, ref)


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("categorical", [False, True])
def test_remap_gauss_masked_cpu_indexed_bit_exact(descending, categorical):
    ny, nx = 36, 72
    slat = np.linspace(87.5, -87.5, ny) if descending else np.linspace(-87.5, 87.5, ny)
    lon0, dlon = 0.0, 360.0 / nx
    rng = np.random.default_rng(2026 + int(descending) * 10 + int(categorical))

    # Build mixed SEA / LAND / ICE mask with poles, seam islands, and sparse ice caps
    stype = np.full((ny, nx), gs.SEA, dtype=np.uint8)
    for j in range(ny):
        if abs(slat[j]) > 75.0:
            stype[j, :] = gs.ICE
    # Add sparse land islands including near seam i=0, nx-1 and isolated points
    stype[18, 0] = gs.LAND
    stype[18, nx - 1] = gs.LAND
    stype[10, 35] = gs.LAND
    stype[26, 50] = gs.LAND
    stype[12, 12] = 0  # invalid point

    nf = 3
    src = rng.uniform(-50.0, 320.0, size=(nf, ny * nx)).astype(np.float64)

    # Destinations: poles, seam, equidistant midpoints, islands, mid-ocean
    lat_deg = np.concatenate([
        np.array([90.0, -90.0, 89.9, -89.9, 0.0, 0.0, slat[18], slat[10]]),
        rng.uniform(-89.5, 89.5, size=240),
    ])
    lon_deg = np.concatenate([
        np.array([0.0, 359.99, 180.0, 360.0, 0.0, 2.5, 357.5, 175.0]),
        rng.uniform(0.0, 360.0, size=240),
    ])
    clat = np.radians(lat_deg)
    clon = np.radians(lon_deg)

    for want_arr in [
        np.full(clat.size, gs.ICE, dtype=np.uint8),
        np.full(clat.size, gs.LAND, dtype=np.uint8),
        rng.choice([gs.SEA, gs.LAND, gs.ICE], size=clat.size).astype(np.uint8),
    ]:
        out_ref, how_ref = gs.remap_gauss_masked_cpu(
            clat, clon, want_arr, slat, lon0, dlon, stype, src, categorical=categorical, indexed=False
        )
        out_idx, how_idx = gs.remap_gauss_masked_cpu(
            clat, clon, want_arr, slat, lon0, dlon, stype, src, categorical=categorical, indexed=True
        )
        _assert_bit_exact(out_idx, out_ref)
        assert np.array_equal(how_idx, how_ref)


def test_remap_gauss_masked_cpu_empty_and_maxr_cutoff():
    ny, nx = 18, 36
    slat = np.linspace(85.0, -85.0, ny)
    lon0, dlon = 0.0, 360.0 / nx
    stype = np.full((ny, nx), gs.SEA, dtype=np.uint8)
    src = np.ones((2, ny * nx), dtype=np.float64) * 42.0
    clat = np.radians(np.array([0.0, 45.0, -60.0]))
    clon = np.radians(np.array([10.0, 120.0, 355.0]))
    want = np.full(3, gs.ICE, dtype=np.uint8)

    # Empty donor mask -> NaN and how==2
    out_ref, how_ref = gs.remap_gauss_masked_cpu(clat, clon, want, slat, lon0, dlon, stype, src, maxr=4, indexed=False)
    out_idx, how_idx = gs.remap_gauss_masked_cpu(clat, clon, want, slat, lon0, dlon, stype, src, maxr=4, indexed=True)
    assert np.all(np.isnan(out_idx)) and np.all(how_idx == 2)
    assert np.array_equal(how_idx, how_ref)

    # Single donor outside maxr for some cells, inside for others
    stype[0, 0] = gs.ICE
    out_ref, how_ref = gs.remap_gauss_masked_cpu(clat, clon, want, slat, lon0, dlon, stype, src, maxr=5, indexed=False)
    out_idx, how_idx = gs.remap_gauss_masked_cpu(clat, clon, want, slat, lon0, dlon, stype, src, maxr=5, indexed=True)
    assert np.array_equal(how_idx, how_ref)
    fin = np.isfinite(out_ref)
    assert np.array_equal(fin, np.isfinite(out_idx))
    _assert_bit_exact(out_idx[fin], out_ref[fin])


def test_remap_gauss_masked_cpu_first_hit_plus_one_ring_closer():
    """Verify ring r+1 is still scanned when a corner donor on ring r is farther in chord distance than an edge donor on r+1."""
    ny, nx = 24, 48
    slat = np.linspace(85.0, -85.0, ny)
    lon0, dlon = 0.0, 360.0 / nx
    stype = np.full((ny, nx), gs.SEA, dtype=np.uint8)
    # Place donor at corner (dj=+2, di=+2) -> ring 2, and donor at (dj=+3, di=0) -> ring 3
    jc, ic = 12, 24
    stype[jc + 2, ic + 2] = gs.LAND
    stype[jc + 3, ic] = gs.LAND
    src = np.arange(ny * nx, dtype=np.float64).reshape(1, -1)
    clat = np.radians(np.array([slat[jc]]))
    clon = np.radians(np.array([lon0 + ic * dlon]))
    want = np.array([gs.LAND], dtype=np.uint8)

    out_ref, how_ref = gs.remap_gauss_masked_cpu(clat, clon, want, slat, lon0, dlon, stype, src, indexed=False)
    out_idx, how_idx = gs.remap_gauss_masked_cpu(clat, clon, want, slat, lon0, dlon, stype, src, indexed=True)
    _assert_bit_exact(out_idx, out_ref)
    assert np.array_equal(how_idx, how_ref)


def test_module_memoization_reuses_same_rawmodule_and_respects_monkeypatch(monkeypatch):
    gs._MODULE_CACHE.clear()
    calls = []

    class FakeRawModule:
        def __init__(self, code, options):
            calls.append((len(code), options))

    fake_cp = types.ModuleType("cupy")
    fake_cp.RawModule = FakeRawModule
    fake_cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(getDevice=lambda: 0))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    import importlib
    km = importlib.import_module("woof.certify.kernel_manifest")
    monkeypatch.setattr(km, "record_module", lambda *a, **k: None)

    m1 = gs._module("double")
    m2 = gs._module("double")
    m3 = gs._module("float")
    assert m1 is m2 and m1 is not m3 and len(calls) == 2

    # Replacing RawModule invalidates memo cleanly for tests
    class FakeRawModule2(FakeRawModule):
        pass
    fake_cp.RawModule = FakeRawModule2
    m4 = gs._module("double")
    assert m4 is not m1 and len(calls) == 3


def test_decode_ozone_atomic_publish_preserves_existing_on_failure(tmp_path, monkeypatch):
    existing = tmp_path / "O3:2024-05-21_00"
    existing.write_bytes(b"ORIGINAL-VALID-OZONE")

    def failing_run(*args, **kwargs):
        raise gs.subprocess.CalledProcessError(1, args[0], stderr="boom")

    monkeypatch.setattr(gs.subprocess, "run", failing_run)
    with pytest.raises(gs.subprocess.CalledProcessError):
        gs.decode_ozone(tmp_path / "pgrb", tmp_path, "/bin/false", "2024-05-21_00:00:00")
    assert existing.read_bytes() == b"ORIGINAL-VALID-OZONE"
    assert not list(tmp_path.glob("*.part"))
    assert not list(tmp_path.glob("Vtable.GFS-O3MR.*"))


def test_engine_kernel_aot_pack_digest_memo_and_invalidation(tmp_path, monkeypatch):
    kernel_aot._PACK_DIGESTS.clear()
    pack = tmp_path / "pack.json"
    pack.write_bytes(b'{"schema":"test","v":1}')
    old_t = time.time() - 60.0
    os.utime(pack, (old_t, old_t))

    reads = []
    orig_file_digest = kernel_aot.hashlib.file_digest

    def counting_digest(stream, alg):
        reads.append(1)
        return orig_file_digest(stream, alg)

    monkeypatch.setattr(kernel_aot.hashlib, "file_digest", counting_digest)
    # Within RACY_SECONDS of creation/utime (ctime == now), memo must NOT cache yet
    d0 = kernel_aot._pack_digest(pack, pack.stat())
    d0b = kernel_aot._pack_digest(pack, pack.stat())
    assert d0 == d0b and len(reads) == 2

    # Once past RACY_SECONDS, unchanged file hits memo without re-hashing
    reads.clear()
    future_ns = time.time_ns() + int(10 * 1e9)
    monkeypatch.setattr(kernel_aot.time, "time_ns", lambda: future_ns)
    d1 = kernel_aot._pack_digest(pack, pack.stat())
    d2 = kernel_aot._pack_digest(pack, pack.stat())
    assert d1 == d2 == d0
    assert len(reads) == 1  # memo hit on unchanged old file

    # Mutate file -> must re-hash and return new digest
    pack.write_bytes(b'{"schema":"test","v":222}')
    d3 = kernel_aot._pack_digest(pack, pack.stat())
    assert d3 != d1
    assert len(reads) == 2


def test_module_memo_hit_still_records_manifest_and_skips_unknown_device(monkeypatch):
    import importlib
    gs._MODULE_CACHE.clear()
    recorded = []

    class FakeRawModule:
        def __init__(self, code, options):
            self.code, self.options = code, options

    fake_cp = types.ModuleType("cupy")
    fake_cp.RawModule = FakeRawModule
    fake_cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(getDevice=lambda: 0))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    km = importlib.import_module("woof.certify.kernel_manifest")
    monkeypatch.setattr(km, "record_module", lambda key, **kw: recorded.append(key))

    m1 = gs._module("double")
    recorded.clear()
    m2 = gs._module("double")
    assert m1 is m2
    assert recorded == ["gfs_v17:gfs_v17_start:_module"]

    # Unknown device (-1) must NOT memoize
    def fail_dev():
        raise RuntimeError("no device")
    fake_cp.cuda.runtime.getDevice = fail_dev
    m3 = gs._module("double")
    m4 = gs._module("double")
    assert m3 is not m4


def test_build_start_rejects_out_of_range_month():
    for bad_month in (0, 13, -1, True):
        with pytest.raises(ValueError, match="month"):
            gs.build_start("init.nc", "sfc.nc", "o3.met", "out.nc", bad_month)


def test_host_float32_cast_preserves_subnormals():
    # Regression test for P0 #1: half of smallest normal float32 (0x00800000) is 0x00400000;
    # quarter is 0x00200000 (subnormal), which host NumPy cast preserves bit-for-bit.
    smallest_normal = np.float64(np.finfo(np.float32).tiny)
    val = np.array([smallest_normal * 0.25], dtype=np.float64)
    cast = val.astype(np.float32)
    assert int(cast.view(np.uint32)[0]) == 0x00200000
