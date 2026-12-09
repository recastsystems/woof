from datetime import datetime, timedelta
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_regional_v841 as regional
from woof.hex.cuda_regional_forecast_v841 import PaddedRegionalDrivingState
from woof.hex.mpasphys import rrtmg_lw_v842 as longwave
from woof.hex.pinned_array import PinnedDeviceArray


class DeviceArray(np.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)

    def get(self, *, out):
        np.copyto(out, self)


def device(value):
    return np.array(value, copy=True).view(DeviceArray)


@pytest.fixture
def fake_cupy(monkeypatch):
    def upload(value, *, blocking=False):
        assert value.flags.writeable or blocking
        return device(value)

    cp = SimpleNamespace(
        asarray=upload,
        empty_like=np.empty_like,
        concatenate=lambda slabs: device(np.concatenate(slabs)),
        cuda=SimpleNamespace(alloc_pinned_memory=bytearray),
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    return cp


def test_pinned_boundary_array_preserves_raw_words(fake_cupy):
    words = np.array([0x80000000, 0x7FA12345, 1, 0x3F800000], dtype=np.uint32)
    source = device(words.view(np.float32))
    parked = PinnedDeviceArray(source)
    source.fill(0)
    assert parked.nbytes == words.nbytes
    np.testing.assert_array_equal(parked.upload().view(np.uint32), words)


def test_padded_boundary_skips_the_full_edge_template(fake_cupy, monkeypatch):
    cp = fake_cupy
    allocations = []

    def zeros(shape, dtype):
        allocations.append(shape)
        return np.zeros(shape, dtype=dtype)

    cp.where = np.where
    cp.zeros = zeros
    cp.float32 = np.float32
    monkeypatch.setattr(regional, "require_resident_array", lambda _, array, **kwargs: array)
    masks = SimpleNamespace(n_cells=3, n_edges=4)
    fields = dict(cells_on_edge=np.zeros((4, 2), np.int32), zz=np.ones((2, 3), np.float32),
                  n_vert_levels=2, kernels=None)
    padded = PaddedRegionalDrivingState(None, masks, **fields, garbage_cell=2, garbage_edge=3)
    assert allocations == []
    assert padded._rho_edge_zero is None
    regular = regional.DeviceRegionalDrivingState(None, masks, **fields)
    assert allocations == [(2, 4)]
    np.testing.assert_array_equal(regular._rho_edge_zero, np.zeros((2, 4), dtype=np.float32))


def test_longwave_table_restore_uses_current_coefficient_pointers(fake_cupy, monkeypatch):
    bands = {band: ("ka", "absa") for band in range(1, 17)}
    monkeypatch.setattr(longwave._legacy, "GPU_BAND_TABS", bands)
    source = device(np.array([0x80000000, 0x7FA12345, 1], dtype=np.uint32).view(np.float32))
    reduced = {
        f"kg{band:02d}/{name}": source
        for band, names in bands.items() for name in names
    }
    tables = {name: source for name in ("rwgt", "tau_tbl", "exp_tbl", "tfn_tbl")}
    longwave._bind_band_arrays(tables, reduced)
    parked = longwave._ParkedLongwaveTables(tables)
    assert parked.nbytes == source.nbytes
    for _ in range(2):
        restored = parked.upload()
        for band in bands:
            coefficients, pointers = restored["band"][band]
            assert pointers.tolist() == [array.data.ptr for array in coefficients]
            assert pointers[0] == pointers[1]
            assert pointers[0] != source.data.ptr
            assert restored["bandptrs"][band - 1] == pointers.data.ptr
            np.testing.assert_array_equal(coefficients[0].view(np.uint32), source.view(np.uint32))


@pytest.mark.parametrize("offload", [False, True])
def test_cold_fields_rotate_and_remain_queryable(fake_cupy, offload):
    start = datetime(2025, 1, 1)
    clock = SimpleNamespace(interval_end=start)

    def advance(when):
        clock.interval_end = when
        return SimpleNamespace(valid_time=when)

    clock.advance = advance

    def launch(name, count, args):
        _, factor, new, old, out = args
        assert count == out.size
        if name == "regional_lbc_tendency_v841":
            out[...] = (new - old) * factor
        else:
            assert name == "regional_lbc_state_at_v841"
            out[...] = new - old * factor

    driving = object.__new__(PaddedRegionalDrivingState)
    driving._pool = clock
    driving._kernels = SimpleNamespace(launch=launch)
    driving._support = None
    driving._scalar_names = ("lbc_qv",)
    driving._host_fields = offload
    driving._state_scalars = device([[[0.0]]])
    names = regional.DRIVING_FIELD_KIND
    driving._state = {name: device([[0.0]]) for name in names}
    driving._derive = lambda admitted: (
        {name: device([[(admitted.valid_time - start).total_seconds()]]) for name in names},
        device([[[1.0]]]),
    )
    for second in (8, 16):
        end = start + timedelta(seconds=second)
        driving.advance(end)
        for name in names:
            parked = offload and name in driving._cold_fields
            assert isinstance(driving._state[name], PinnedDeviceArray) == parked
            assert isinstance(driving._tend[name], PinnedDeviceArray) == parked
            np.testing.assert_array_equal(driving.tendency(name), [[1.0]])
            np.testing.assert_array_equal(
                driving.state_at(name, end - timedelta(seconds=4), np.float32(2)), [[second - 2]])
