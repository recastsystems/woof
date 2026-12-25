"""The GFS hosts of one card share one aerosol climatology and one scratch buffer (woof.hex.gfs_v17_class_memory)."""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from woof.hex import gfs_v17_class_memory as memory

ENGINE = "woof.core.gfs_radiation_inputs"


def _fake_cp():
    stream = SimpleNamespace(synchronize=lambda: None)
    return SimpleNamespace(
        asarray=np.asarray, empty=np.empty, int32=np.int32, float64=np.float64,
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0), get_current_stream=lambda: stream))


@pytest.fixture
def engine(monkeypatch):
    """The engine's radiation-input module with a counting reader and a CPU index kernel."""
    module = ModuleType(ENGINE)
    module.cp, module.CON_PI = _fake_cp(), np.pi
    module.reads = []

    def read(path):
        module.reads.append(str(path))
        month = float(str(path)[-2:])
        lat, lon = np.linspace(-90.0, 90.0, 4), np.arange(0.0, 360.0, 60.0)
        return (np.full((72, 4, 6), month, np.float32), np.full((15, 72, 4, 6), month, np.float32), lat, lon)

    def setindx(grid, block, args):
        lat, lon, n, d_lat, nlat, d_lon, nlon, j1, j2, wy, i1, i2, wx = args
        j1[...] = np.clip(np.searchsorted(d_lat, lat, side="right"), 1, nlat - 1)
        j2[...] = j1 + 1
        wy[...] = (lat - d_lat[j1 - 1]) / (d_lat[j2 - 1] - d_lat[j1 - 1])
        i1[...] = np.searchsorted(d_lon, lon, side="right")
        i2[...] = i1 % nlon + 1
        wx[...] = 0.0

    class GfsRadiationInputs:
        def __init__(self, lat, lon):
            self.lat, self.lon, self.ncol = np.radians(lat), np.radians(lon), len(lat)
            self.k = {"merra2_setindx": setindx}
            self._months = self._idx = None

        def _merra2_path(self, month):
            return f"m{month:02d}"

        def _load_months(self, n1, n2):
            raise AssertionError("the engine's own loader keeps a copy per host")

    module.read_merra2_month, module.GfsRadiationInputs = read, GfsRadiationInputs
    module._grid = lambda n: ((1,), (int(n),))
    core = sys.modules.get("woof.core") or ModuleType("woof.core")
    if "woof" not in sys.modules:
        package = ModuleType("woof")
        package.__path__ = []
        monkeypatch.setitem(sys.modules, "woof", package)
    monkeypatch.setitem(sys.modules, "woof.core", core)
    monkeypatch.setitem(sys.modules, ENGINE, module)
    monkeypatch.setattr(core, "gfs_radiation_inputs", module, raising=False)
    memory._MONTHS.clear()
    assert memory.share_aerosol_months()
    yield module
    memory._MONTHS.clear()


def test_every_class_reads_one_copy_of_the_climatology(engine):
    hosts = [engine.GfsRadiationInputs(np.array([10.0, 40.0]), np.array([30.0, 200.0])),
             engine.GfsRadiationInputs(np.array([-50.0]), np.array([310.0])),
             engine.GfsRadiationInputs(np.array([70.0, 0.0, 5.0]), np.array([0.0, 90.0, 180.0]))]
    for host in hosts:
        host._load_months(5, 6)
    assert engine.reads == ["m05", "m06"]
    assert all(host.aerin is hosts[0].aerin and host.aer_pres is hosts[0].aer_pres for host in hosts)
    assert hosts[0].aerin.shape == (2, 15, 72, 4, 6) and hosts[0]._months == ((5, 6),)
    # each host keeps the places of its own columns
    assert [index.size for index in hosts[2]._idx] == [3] * 6
    assert hosts[1]._idx[0].tolist() == [1] and hosts[0]._idx[0].tolist() == [2, 3]
    hosts[0]._load_months(5, 6)
    assert engine.reads == ["m05", "m06"]


def test_a_new_month_is_read_once_and_the_old_pair_is_let_go(engine):
    hosts = [engine.GfsRadiationInputs(np.array([10.0]), np.array([30.0])) for _ in range(3)]
    for host in hosts:
        host._load_months(5, 6)
    places = hosts[0]._idx
    for host in hosts:
        host._load_months(6, 7)
    assert engine.reads == ["m05", "m06", "m06", "m07"]
    assert float(hosts[2].aerin[0, 0, 0, 0, 0]) == 6.0 and float(hosts[2].aerin[1, 0, 0, 0, 0]) == 7.0
    assert hosts[0]._idx is places
    gc.collect()
    assert list(memory._MONTHS) == [(0, "m06", "m07")]


class _Arena:
    def __init__(self, cap_bytes=None):
        self.cap_bytes = cap_bytes


def _stacks(monkeypatch, columns, arena=None):
    from woof.hex import moving_gfs_v17

    def build(seam):
        if seam._gfs_host is None:
            seam._gfs_host = SimpleNamespace(binder=SimpleNamespace(_fast_arena=arena))
        return seam._gfs_host

    monkeypatch.setattr(moving_gfs_v17, "build_host", build)
    kernels, pool = ModuleType("woof.core.gfs_v17_fast_kernels"), ModuleType("woof.core.gfs_v17_pool_f32")
    kernels.SharedScratchArena = _Arena
    pool._persistent_fast_arena_cap_bytes = lambda fast, ncol, nlev: 1 << 30 if ncol * nlev > 20_000_000 else None
    core = sys.modules.get("woof.core") or ModuleType("woof.core")
    if "woof" not in sys.modules:
        package = ModuleType("woof")
        package.__path__ = []
        monkeypatch.setitem(sys.modules, "woof", package)
    monkeypatch.setitem(sys.modules, "woof.core", core)
    monkeypatch.setitem(sys.modules, "woof.core.gfs_v17_fast_kernels", kernels)
    monkeypatch.setitem(sys.modules, "woof.core.gfs_v17_pool_f32", pool)
    monkeypatch.setattr(core, "gfs_v17_fast_kernels", kernels, raising=False)
    monkeypatch.setattr(core, "gfs_v17_pool_f32", pool, raising=False)
    stacks = []
    for count in columns:
        seam = SimpleNamespace(_gfs_group=True, _gfs_host=None, _ncol=count, _nz=55, steps=[])
        seam._run_gfs_group = lambda seam=seam, **inputs: seam.steps.append(inputs) or len(seam.steps)
        stacks.append({"backend": SimpleNamespace(_seam=seam)})
    return stacks


def _buffer(stack):
    return stack["backend"]._seam._gfs_host.binder._fast_arena


def test_classes_stepped_by_one_thread_share_one_scratch_buffer(monkeypatch):
    stacks = _stacks(monkeypatch, [900, 400, 100])
    assert memory.share_scratch(stacks) == 3
    for stack in stacks:
        assert stack["backend"]._seam._run_gfs_group(dt=4.0) == 1
    assert _buffer(stacks[0]) is _buffer(stacks[1]) is _buffer(stacks[2])
    assert _buffer(stacks[0]).cap_bytes is None and stacks[1]["backend"]._seam.steps == [{"dt": 4.0}]
    # a restart builds the host anew
    held = _buffer(stacks[0])
    stacks[0]["backend"]._seam._gfs_host = None
    stacks[0]["backend"]._seam._run_gfs_group(dt=4.0)
    assert _buffer(stacks[0]) is held


def test_threads_keep_their_own_buffer_and_the_engine_cap_holds(monkeypatch):
    stacks = _stacks(monkeypatch, [900, 400_000, 100, 200, 50])
    assert memory.share_scratch(stacks, threads=[0, 0, 1, 1, 2]) == 4
    for stack in stacks:
        stack["backend"]._seam._run_gfs_group()
    assert _buffer(stacks[0]) is _buffer(stacks[1]) and _buffer(stacks[2]) is _buffer(stacks[3])
    assert _buffer(stacks[0]) is not _buffer(stacks[2])
    assert stacks[4]["backend"]._seam._gfs_host is None
    assert _buffer(stacks[0]).cap_bytes == 1 << 30 and _buffer(stacks[2]).cap_bytes is None


def test_another_suite_and_the_binary64_host_are_left_alone(monkeypatch):
    stacks = _stacks(monkeypatch, [900, 400])
    for stack in stacks:
        stack["backend"]._seam._gfs_group = False
    run = stacks[0]["backend"]._seam._run_gfs_group
    assert memory.share_scratch(stacks) == 0 and stacks[0]["backend"]._seam._run_gfs_group is run
    stacks = _stacks(monkeypatch, [900, 400])
    from woof.hex import moving_gfs_v17
    monkeypatch.setattr(moving_gfs_v17, "build_host", lambda seam: SimpleNamespace(binder=SimpleNamespace()))
    assert memory.share_scratch(stacks) == 2
    assert stacks[0]["backend"]._seam._run_gfs_group() == 1


def test_both_local_time_stepping_drivers_and_the_rank_driver_share():
    drivers = Path(memory.__file__).parent / "drivers"
    lts = (drivers / "fullstep_lts_forecast_v841.py").read_text(encoding="utf-8")
    assert lts.count("gfs_v17_class_memory.share_scratch(") == 2
    assert "share_aerosol_months()" in (Path(memory.__file__).parent / "gfs_v17_lts.py").read_text(encoding="utf-8")
    assert "share_aerosol_months()" in (drivers / "samehost_rank_group_v841.py").read_text(encoding="utf-8")
