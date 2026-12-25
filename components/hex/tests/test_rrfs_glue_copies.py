"""Word preservation for the large CopyPlan transpose and mixed fallback rows."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_large_transpose_tail_tiles_and_mixed_rows():
    cp = pytest.importorskip('cupy')
    from woof.hex.mpasphys.rrfs.glue_plan import CopyPlan
    # Exercise incomplete tiles in both dimensions and preserve NaN payloads,
    # signed zero and arbitrary words without floating-point interpretation.
    host = np.arange(32769 * 33, dtype=np.uint32).reshape(32769, 33)
    host.flat[:4] = [0x80000000, 0x7fc01234, 0x7f800001, 0xffffffff]
    source = cp.array(host, order='F')
    backing = cp.full((32769, 35), 0x12345678, dtype=cp.uint32)
    target = backing[:, 1:34]
    broadcast = cp.empty((3, 7), cp.uint32)
    values = cp.arange(7, dtype=cp.uint32)
    filled = cp.empty((5, 9), cp.uint32)
    plan = CopyPlan('large transpose, padded destination, mixed fallback')
    plan.copy(target, source)
    plan.copy(broadcast, values)
    plan.fill(filled, np.uint32(0x87654321))
    plan.build()
    assert plan._tiled
    plan()
    np.testing.assert_array_equal(cp.asnumpy(target), host)
    np.testing.assert_array_equal(cp.asnumpy(backing[:, [0, 34]]), 0x12345678)
    np.testing.assert_array_equal(cp.asnumpy(broadcast), np.broadcast_to(np.arange(7), (3, 7)))
    np.testing.assert_array_equal(cp.asnumpy(filled), 0x87654321)


def test_small_transpose_uses_untiled_kernel():
    cp = pytest.importorskip('cupy')
    from woof.hex.mpasphys.rrfs.glue_plan import CopyPlan
    source = cp.arange(59 * 2562, dtype=cp.uint32).reshape(59, 2562).T
    target = cp.empty(source.shape, cp.uint32)
    plan = CopyPlan('x1.2562')
    plan.copy(target, source)
    plan.build()
    assert not plan._tiled
    plan()
    np.testing.assert_array_equal(cp.asnumpy(target), cp.asnumpy(source))


def test_switch_off_uses_stock_copy_plan(monkeypatch):
    from woof.hex.mpasphys.rrfs import glue_plan

    monkeypatch.delenv('GPUWM_FWD_SPEED', raising=False)
    sources = []
    launches = []

    def raw_module(*, code, options):
        sources.append(code)
        return SimpleNamespace(get_function=lambda name: lambda *args: launches.append((name, args)))

    cp = SimpleNamespace(asarray=np.asarray, uint8=np.uint8, RawModule=raw_module,
                         cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)))
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    monkeypatch.setattr(glue_plan, '_KERNELS', {})
    plan = glue_plan.CopyPlan('stock copy')
    strides = [0, 0, 5, 1]
    plan._add(16, 128, strides, strides, [1, 1, 3, 5], fill=0, mode=0)
    plan()

    row = plan._device.view(glue_plan._OP)[0]
    assert tuple(row['shape']) == (1, 1, 3, 5)
    assert tuple(row['src_stride']) == tuple(row['dst_stride']) == tuple(strides)
    assert sources == [glue_plan._SOURCE]
    assert [name for name, _ in launches] == ['rrfs_glue_copy_plan']


def test_opt_in_build_flattens_dense_copy_descriptors(monkeypatch):
    from woof.hex import numerics
    from woof.hex.mpasphys.rrfs.glue_plan import CopyPlan, _OP

    monkeypatch.setattr(numerics, 'is_strict', lambda: False)
    monkeypatch.setenv('GPUWM_FWD_SPEED', '1')
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace(asarray=np.asarray, uint8=np.uint8))
    plan = CopyPlan('dense copy')
    strides = [0, 0, 5, 1]
    plan._add(16, 128, strides, strides, [1, 1, 3, 5], fill=0, mode=0)
    plan.build()
    row = plan._device.view(_OP)[0]
    assert tuple(row['shape']) == (1, 1, 1, 15)
    assert tuple(row['src_stride']) == (0, 0, 0, 1)
    assert tuple(row['dst_stride']) == (0, 0, 0, 1)


def test_opt_in_word_paths_preserve_strides_and_tails(monkeypatch):
    cp = pytest.importorskip('cupy')
    from woof.hex import numerics
    from woof.hex.mpasphys.rrfs.glue_plan import CopyPlan

    monkeypatch.setattr(numerics, 'is_strict', lambda: False)
    monkeypatch.setenv('GPUWM_FWD_SPEED', '1')
    rng = np.random.default_rng(183)
    words = rng.integers(0, 2**32, size=(5, 12), dtype=np.uint32)
    words[0, :4] = [0x80000000, 0x7fc01234, 0x7f800001, 0xffffffff]
    sentinel = np.uint32(0x12345678)
    source = cp.asarray(words)
    padded = cp.full((5, 12), sentinel, dtype=cp.uint32)
    unaligned = cp.full((5, 12), sentinel, dtype=cp.uint32)
    flat = cp.full(12, sentinel, dtype=cp.uint32)
    reversed_axes = cp.full((2, 3, 4, 8), sentinel, dtype=cp.uint32)
    volume = rng.integers(0, 2**32, size=(2, 3, 4, 8), dtype=np.uint32)
    device_volume = cp.asarray(volume)
    plan = CopyPlan('opt-in word paths')
    plan.copy(padded[:, :9], source[:, :9])
    plan.copy(unaligned[:, 1:10], source[::-1, 1:10])
    plan.copy(flat[:7], source[0, :7])
    plan.copy(reversed_axes[..., 1::2], device_volume[:, ::-1, :, -1::-2])
    plan.fill(padded[:, 9:11], np.uint32(0x7fc01234))
    assert plan.check_disjoint()
    plan()

    expected = np.full((5, 12), sentinel, dtype=np.uint32)
    expected[:, :9] = words[:, :9]
    expected[:, 9:11] = 0x7fc01234
    np.testing.assert_array_equal(cp.asnumpy(padded), expected)
    expected = np.full((5, 12), sentinel, dtype=np.uint32)
    expected[:, 1:10] = words[::-1, 1:10]
    np.testing.assert_array_equal(cp.asnumpy(unaligned), expected)
    np.testing.assert_array_equal(cp.asnumpy(flat[:7]), words[0, :7])
    np.testing.assert_array_equal(cp.asnumpy(flat[7:]), sentinel)
    expected = np.full(volume.shape, sentinel, dtype=np.uint32)
    expected[..., 1::2] = volume[:, ::-1, :, -1::-2]
    np.testing.assert_array_equal(cp.asnumpy(reversed_axes), expected)
