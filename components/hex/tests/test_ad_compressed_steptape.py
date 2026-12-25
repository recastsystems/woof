# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU verification tests for opt-in compressed StepTape (HEX_AD_TAPE_COMPRESSION)."""
from __future__ import annotations

import gc
import math

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

from woof.hex.ad.compiled import engine as E  # noqa: E402
from woof.hex.ad.compiled import tape_codec  # noqa: E402
from woof.hex.ad.compiled.tape import StepTape  # noqa: E402


def test_default_compression_is_none_and_invalid_mode_raises(monkeypatch):
    monkeypatch.delenv("HEX_AD_TAPE_COMPRESSION", raising=False)
    t = StepTape(max_vram_bytes=1 << 20)
    assert t.compression == "none"
    t.close()

    monkeypatch.setenv("HEX_AD_TAPE_COMPRESSION", "  ")
    t2 = StepTape(max_vram_bytes=1 << 20)
    assert t2.compression == "none"
    t2.close()

    with pytest.raises(ValueError, match="Unsupported HEX_AD_TAPE_COMPRESSION"):
        StepTape(max_vram_bytes=1 << 20, compression="invalid_codec")


def test_none_mode_is_bit_identical():
    rng = np.random.default_rng(101)
    orig = rng.standard_normal(4099).astype(np.float32)
    x = cp.asarray(orig)
    t = StepTape(max_vram_bytes=1 << 20, compression="none")
    sid = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype)
    assert t.raw_bytes_captured == x.nbytes
    assert t.stored_bytes_captured == x.nbytes
    assert t.n_snapshots_compressed == 0
    assert t.n_snapshots_lossless == 1
    x[...] = -999.0
    t.restore_snapshot(sid)
    cp.cuda.Stream.null.synchronize()
    restored = cp.asnumpy(x)
    assert np.array_equal(restored.view(np.uint32), orig.view(np.uint32))
    t.close()


@pytest.mark.parametrize("mode", ["fp16_scaled", "int8_block"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 7, 255, 256, 257, 4099])
def test_codec_roundtrip_sizes_and_dtypes(mode, dtype, n):
    rng = np.random.default_rng(2026 + n)
    # Atmospheric-like base state plus wave perturbation
    orig = (300.0 + 5.0 * rng.standard_normal(n)).astype(dtype)
    x = cp.asarray(orig)
    t = StepTape(max_vram_bytes=1 << 24, compression=mode)
    sid = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype)
    assert t.n_snapshots_compressed == 1
    assert t.n_snapshots_vram == 1
    expected_stored, _, _ = tape_codec.packed_layout(mode, n)
    assert t.stored_bytes_captured == expected_stored
    assert t.current_vram_bytes == expected_stored

    x[...] = 0.0
    t.restore_snapshot(sid)
    cp.cuda.Stream.null.synchronize()
    got = cp.asnumpy(x)
    assert got.dtype == dtype
    assert np.all(np.isfinite(got))

    rel_l2 = np.linalg.norm(got.astype(np.float64) - orig.astype(np.float64)) / max(
        np.linalg.norm(orig.astype(np.float64)), 1e-30
    )
    tol = 1e-3 if mode == "fp16_scaled" else 5e-3
    assert rel_l2 < tol, (mode, dtype, n, rel_l2)
    t.close()


@pytest.mark.parametrize("mode", ["fp16_scaled", "int8_block"])
def test_codec_extreme_scales_zeros_constants_and_nonfinite(mode):
    cases = [
        ("all_zeros", np.zeros(512, dtype=np.float32), 0.0),
        ("constant_300", np.full(512, 300.0, dtype=np.float32), 1e-3 if mode == "fp16_scaled" else 1e-6),
        ("tiny_1e_30", np.linspace(-2e-30, 3e-30, 512, dtype=np.float32), 2e-2),
        ("tiny_1e_35", np.linspace(-2e-35, 3e-35, 512, dtype=np.float32), 2e-2),
        ("large_1e_25", np.linspace(-2e25, 3e25, 512, dtype=np.float32), 2e-2),
        ("mixed_moisture", np.where(np.arange(512) % 3 == 0, 0.0, 1.5e-3).astype(np.float32), 2e-2),
    ]
    t = StepTape(max_vram_bytes=1 << 24, compression=mode)
    for name, orig, rel_tol in cases:
        x = cp.asarray(orig)
        sid = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype)
        x[...] = 123.0
        t.restore_snapshot(sid)
        cp.cuda.Stream.null.synchronize()
        got = cp.asnumpy(x)
        assert np.all(np.isfinite(got)), name
        if name == "all_zeros":
            assert np.array_equal(got, orig)
        else:
            rel = np.linalg.norm(got.astype(np.float64) - orig.astype(np.float64)) / max(np.linalg.norm(orig.astype(np.float64)), 1e-38)
            assert rel <= rel_tol, (mode, name, rel)

    # Non-finite values must not crash or hang reduction
    bad = np.array([0.0, np.nan, np.inf, -np.inf, 1.0, -2.0], dtype=np.float32)
    xb = cp.asarray(bad)
    sid_b = t.snapshot_before_write(int(xb.data.ptr), xb.nbytes, dtype=xb.dtype)
    xb[...] = 0.0
    t.restore_snapshot(sid_b)
    cp.cuda.Stream.null.synchronize()
    got_b = cp.asnumpy(xb)
    assert math.isfinite(float(got_b[4])) and abs(float(got_b[4]) - 1.0) < 0.1
    t.close()


@pytest.mark.parametrize("mode", ["fp16_scaled", "int8_block"])
def test_non_float_and_unregistered_buffers_stay_lossless(mode):
    t = StepTape(max_vram_bytes=1 << 24, compression=mode)
    # Explicit int32 buffer stays lossless
    idx = cp.arange(1024, dtype=cp.int32) * 13 - 7
    orig_idx = cp.asnumpy(idx).copy()
    s_int = t.snapshot_before_write(int(idx.data.ptr), idx.nbytes, dtype=idx.dtype)
    idx[...] = 0
    t.restore_snapshot(s_int)
    cp.cuda.Stream.null.synchronize()
    assert np.array_equal(cp.asnumpy(idx), orig_idx)
    assert t.n_snapshots_lossless == 1 and t.n_snapshots_compressed == 0

    # Unregistered raw pointer without dtype stays lossless
    raw = cp.arange(1024, dtype=cp.float32)
    orig_raw = cp.asnumpy(raw).copy()
    s_raw = t.snapshot_before_write(int(raw.data.ptr), raw.nbytes)
    raw[...] = 0.0
    t.restore_snapshot(s_raw)
    cp.cuda.Stream.null.synchronize()
    assert np.array_equal(cp.asnumpy(raw), orig_raw)
    assert t.n_snapshots_lossless == 2 and t.n_snapshots_compressed == 0

    # Registered float buffer + sub-slice compresses even via legacy 2-arg call
    root = cp.linspace(100.0, 200.0, 2048, dtype=cp.float32)
    sub = root[512:1536]
    orig_sub = cp.asnumpy(sub).copy()
    t.register_buffer(int(root.data.ptr), root.nbytes, root.dtype.itemsize, "root", dtype=root.dtype)
    s_sub = t.snapshot_before_write(int(sub.data.ptr), sub.nbytes)
    sub[...] = 0.0
    t.restore_snapshot(s_sub)
    cp.cuda.Stream.null.synchronize()
    assert t.n_snapshots_compressed == 1
    rel = np.linalg.norm(cp.asnumpy(sub) - orig_sub) / np.linalg.norm(orig_sub)
    assert rel < 5e-3
    t.close()


@pytest.mark.parametrize("mode,min_ratio", [("fp16_scaled", 1.90), ("int8_block", 3.80)])
def test_compression_ratio_host_spill_and_cross_stream_safety(mode, min_ratio):
    n = 1 << 18  # 262,144 float32 = 1 MiB raw
    rng = np.random.default_rng(77)
    a0 = (280.0 + 10.0 * rng.standard_normal(n)).astype(np.float32)
    a1 = (a0 * 1.05 + 1.5).astype(np.float32)
    x, busy = cp.asarray(a0), cp.ones(1 << 26, cp.float32)
    busy *= 1.0000001                       # its kernel is compiled before the race is set up
    cp.cuda.Stream.null.synchronize()       # the copy to the card is on this stream, the snapshot on another

    # Force host spill with max_vram_bytes=0
    t = StepTape(max_vram_bytes=0, compression=mode)
    s_nondefault = cp.cuda.Stream(non_blocking=True)
    seen = []

    with s_nondefault:
        s0 = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype)
        x[...] = cp.asarray(a1)
    t.record_op("op0", lambda: seen.append(("op0", cp.asnumpy(x).copy())), snapshot_ids=(s0,))

    with s_nondefault:
        s1 = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype)
        for _ in range(100):                # the forward write is still queued when the restore is asked for
            busy *= 1.0000001
        x[...] = -42.0

    def op1():
        s_nondefault.synchronize()          # every forward write has landed: the restored state is still there
        seen.append(("op1", cp.asnumpy(x).copy()))
    t.record_op("op1", op1, snapshot_ids=(s1,))

    assert t.n_snapshots_vram == 0 and t.n_snapshots_host == 2
    assert t.compression_ratio >= min_ratio, (mode, t.compression_ratio)
    assert t.peak_host_bytes == t.stored_bytes_captured

    # Restore on default stream (cross-stream wait_event exercised)
    t.reverse_all()
    cp.cuda.Stream.null.synchronize()
    assert [tag for tag, _ in seen] == ["op1", "op0"]
    rel1 = np.linalg.norm(seen[0][1] - a1) / np.linalg.norm(a1)
    rel0 = np.linalg.norm(seen[1][1] - a0) / np.linalg.norm(a0)
    assert rel1 < 5e-3 and rel0 < 5e-3
    assert t.current_host_bytes == 0
    t.close()


@pytest.mark.parametrize("mode", ["fp16_scaled", "int8_block"])
def test_reverse_many_and_exception_cleanup(mode):
    x = cp.linspace(1.0, 10.0, 2048, dtype=cp.float32)
    orig = cp.asnumpy(x).copy()
    t = StepTape(max_vram_bytes=1 << 20, compression=mode)
    s0 = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype)
    x[...] = 0.0
    lanes_seen = []
    cur_lane = [-1]
    t.record_op("multi", lambda: lanes_seen.append((cur_lane[0], float(x.mean()))), snapshot_ids=(s0,))
    t.reverse_many(3, lambda l: cur_lane.__setitem__(0, l))
    assert [l for l, _ in lanes_seen] == [0, 1, 2]
    for _, m in lanes_seen:
        assert abs(m - float(orig.mean())) < 0.05
    t.close()

    # Exception mid-backward releases GPU memory cleanly
    pool = cp.get_default_memory_pool()
    big = cp.ones(1 << 20, dtype=cp.float32)
    cp.cuda.Stream.null.synchronize()
    gc.collect()
    before = pool.used_bytes()
    with pytest.raises(RuntimeError, match="boom"):
        with E.NativeCompiledAdjointEngine(tape_compression=mode) as eng:
            eng.add_grad(big, cp.ones_like(big))
            sid = eng.tape.snapshot_before_write(int(big.data.ptr), big.nbytes, dtype=big.dtype)
            eng.tape.record_op("fail", lambda: (_ for _ in ()).throw(KeyError("boom")), snapshot_ids=(sid,))
            assert pool.used_bytes() > before
            eng.reverse_all()
    gc.collect()
    cp.cuda.Stream.null.synchronize()
    assert pool.used_bytes() <= before
    assert not tape_codec._MOD_CACHE


def test_multistep_nonlinear_engine_adjoint_fidelity(monkeypatch):
    """Multi-step nonlinear recurrence y <- x + 0.05 * x^2 through NativeCompiledAdjointEngine."""
    n = 16384
    n_steps = 8
    rng = np.random.default_rng(1234)
    x0_np = (1.5 + 0.3 * rng.standard_normal(n)).astype(np.float32)
    cot_np = rng.standard_normal(n).astype(np.float32)
    dx_np = rng.standard_normal(n).astype(np.float32)

    class QuadEntry:
        active_in_indices = (0,)
        active_out_indices = (0,)
        inout_indices = (0,)

        def bwd(self, inputs_dev, cots, meta, precision="f32"):
            x_in = inputs_dev[0].astype(cp.float64)
            return {0: cots[0] * (1.0 + 0.1 * x_in)}

    def quad_kernel(grid, block, args, **kw):
        arr = args[0]
        arr[...] = arr + np.float32(0.05) * (arr * arr)

    # Central finite difference reference
    eps = 1e-4

    def forward_loss(x_init_np):
        x = x_init_np.astype(np.float64).copy()
        for _ in range(n_steps):
            x = x + 0.05 * (x * x)
        return float(np.sum(x * cot_np.astype(np.float64)))

    fd_dir = (forward_loss(x0_np + eps * dx_np) - forward_loss(x0_np - eps * dx_np)) / (2.0 * eps)

    grads = {}
    ratios = {}
    for mode in ("unset", "none", "fp16_scaled", "int8_block"):
        if mode == "unset":
            monkeypatch.delenv("HEX_AD_TAPE_COMPRESSION", raising=False)
        else:
            monkeypatch.setenv("HEX_AD_TAPE_COMPRESSION", mode)
        x = cp.asarray(x0_np.copy())
        with E.NativeCompiledAdjointEngine(
            registry={"quad_step": QuadEntry()}, use_fast_gather=False, precision="f32", grad_precision="f64"
        ) as eng:
            eng.protect_state({"x": x})
            eng.active = True
            for _ in range(n_steps):
                eng.record_cuda_launch(quad_kernel, "quad_step", (1,), (1,), (x,), {})
            eng.active = False
            eng.add_grad(x, cp.asarray(cot_np, dtype=cp.float64))
            eng.reverse_all()
            grads[mode] = cp.asnumpy(eng.grad_view(x, create=False)).astype(np.float64)
            ratios[mode] = eng.tape.compression_ratio

    assert ratios["none"] == pytest.approx(1.0)
    assert ratios["fp16_scaled"] > 1.95
    assert ratios["int8_block"] > 3.85

    g_ref = grads["unset"]
    # "none" is the default tape: the same gradient bytes as with the setting unset (a cosine of a vector with itself
    # reads 0.9999999999999999 in binary64, so the bytes are compared, which is the stronger check)
    assert ratios["unset"] == pytest.approx(1.0)
    assert grads["none"].tobytes() == g_ref.tobytes()
    for mode, cos_min, rel_max in (("unset", None, 1e-4), ("fp16_scaled", 0.99999, 5e-4), ("int8_block", 0.9999, 5e-3)):
        g = grads[mode]
        ad_dir = float(np.sum(g * dx_np.astype(np.float64)))
        fd_rel = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-30)
        cos = float(np.dot(g, g_ref) / (np.linalg.norm(g) * np.linalg.norm(g_ref)))
        assert fd_rel < rel_max, (mode, fd_rel)
        assert cos_min is None or cos >= cos_min, (mode, cos)


@pytest.mark.parametrize("mode", ["fp16_scaled", "int8_block"])
def test_compress_false_override_is_bit_exact(mode):
    rng = np.random.default_rng(4242)
    orig = rng.standard_normal(1024).astype(np.float32)
    x = cp.asarray(orig)
    t = StepTape(max_vram_bytes=1 << 20, compression=mode)
    sid = t.snapshot_before_write(int(x.data.ptr), x.nbytes, dtype=x.dtype, compress=False)
    assert t.n_snapshots_lossless == 1 and t.n_snapshots_compressed == 0
    assert t.stored_bytes_captured == x.nbytes
    x[...] = 0.0
    t.restore_snapshot(sid)
    cp.cuda.Stream.null.synchronize()
    assert np.array_equal(cp.asnumpy(x).view(np.uint32), orig.view(np.uint32))
    t.close()
