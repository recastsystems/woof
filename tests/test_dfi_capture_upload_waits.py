"""Upload-once caches inside a captured digital-filter pass, on a card.

The breakage these prevent: a digital-filter start with legacy RRTMG
(ra_lw/ra_sw_physics = 4, the HRRR and RRFS suites' radiation) stopped before
its first step with cudaErrorStreamCaptureIsolation ("dependency created on
uncaptured work in another stream") in rrtmg_sw_batched_device, inside
core.dfi_graph.capture_model_pass.  The filter captures each pass on a fresh
stream, and the shortwave engine's first kernel on a new stream waited on its
table-upload event, recorded on another stream outside the capture.  RUC's
constant cache and RRTMGP's fused tables waited the same way.  A finished
upload needs no wait; these caches now skip it, as rrtmg_lw and
device_cache already did.

Red on e-prep 5aaa04b94b: both captures raise the isolation error.
"""

from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
cp = pytest.importorskip("cupy")


def _capture(body):
    """Run ``body`` inside a stream capture on a fresh stream, as the filter does."""
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture()
        try:
            body()
        finally:
            graph = stream.end_capture()
    return graph


def test_the_shortwave_engine_enters_a_capture_after_its_upload():
    from woof.core import rrtmg_sw as sw

    fixture = (Path(__file__).resolve().parents[1] / "tools" / "rrtmg_wrf461_oracle"
               / "sw_fixtures" / "sw_tables.npz")
    with np.load(fixture) as data:
        tab = sw.tables_from_dump(dict(data))
    engine = sw.CudaSW(tab)             # uploads on this thread's stream
    cp.cuda.get_current_stream().synchronize()
    kernels = []
    _capture(lambda: kernels.append(engine._k("rsw_setcoef")))
    assert kernels and len(engine._table_streams) == 1


def test_ruc_constants_enter_a_capture_after_their_upload():
    from woof.core import ruc_gpu

    values = np.arange(11, dtype=np.float64) * 0.25 + 1729.0
    first = ruc_gpu._constant_array(values, dtype=np.float32)
    cp.cuda.get_current_stream().synchronize()
    seen = []
    _capture(lambda: seen.append(ruc_gpu._constant_array(values, dtype=np.float32)))
    assert seen[0] is first


def _busy(queue):
    """Kernels queued on the caller's stream: what follows them there cannot land until they end (a tenth of a second)."""
    for _ in range(150):
        cp.sin(queue, out=queue)


def test_a_single_domain_filter_waits_for_its_own_setup(monkeypatch):
    """initialize_domain builds the filter's arrays on the caller's stream and works on a new one: it waits between.

    Without the wait the new stream copied through pointer tables that had not landed (found by reading, 3.0.16's gate).
    """
    from dataclasses import dataclass
    from types import SimpleNamespace

    from woof.core import dfi_initialization, dfi_model

    queue = cp.ones(60_000_000, dtype=cp.float32)
    seen = []

    class Reached(Exception):
        pass

    class Binding:
        def __init__(self, state, cfg, *, save_hydrometeors):
            _busy(queue)
            self.table = cp.full(4096, cfg.dt, dtype=cp.float32)

        def export(self):                                         # the filter's first work on its own stream
            seen.append(self.table.copy())
            raise Reached

    @dataclass
    class Config:
        dt: float = 20.0
        clock_dt: float = 20.0
        nested: bool = False
        use_adaptive_time_step: bool = False
        sf_ocean_physics: int = 0

    monkeypatch.setattr(dfi_model, "ModelDfiState", Binding)
    cp.full(4096, 1.0, dtype=cp.float32).copy()                   # its kernel compiles here, not behind the queue
    for step in (20.0, 18.0, 15.0):                               # reused memory never holds this round's value
        state = SimpleNamespace(_dfi_physics_initialization=object(), physics=object())
        with pytest.raises(Reached):
            dfi_initialization.initialize_domain(state, Config(dt=step), selector=1, backward_stop=0,
                                                 forward_stop=1800)
        cp.cuda.runtime.deviceSynchronize()
        np.testing.assert_array_equal(cp.asnumpy(seen[-1]), np.full(4096, step, np.float32))


def test_a_calibration_waits_for_the_iterations_parameters_and_gauges(monkeypatch):
    """Every member runs on this iteration's parameters, and every gauge is read at its own node.

    Both are made on the caller's stream and read on the calibration's own, which waits for them first.
    """
    from types import SimpleNamespace

    from woof.hydro import calibrate

    queue = cp.ones(60_000_000, dtype=cp.float32)
    members, columns, nodes, hours = 3, 5, 7, 2
    idle = SimpleNamespace(advance=lambda seconds, stream: None, launch=lambda seconds, stream: None)
    flow = cp.arange(100, 100 + members * nodes, dtype=cp.float32)[None]
    applied = []

    class Gauges:
        """The gauge nodes, with work queued just before the index is built from them."""
        def __init__(self, array):
            self.array = array

        @property
        def size(self):
            _busy(queue)
            return self.array.size

        def __getitem__(self, key):
            return self.array[key]

    monkeypatch.setattr(calibrate, "_apply", lambda cp, ens, table, mult: applied.append(
        {name: value.copy() for name, value in mult.items()}))
    table = {"parameters": [{"name": "by_zone", "scope": "zone"}, {"name": "by_member", "scope": "member"}]}
    zones = cp.asarray([0, 1, 1, 0, 1], dtype=cp.int32)
    gauges = cp.asarray([6, 2], dtype=cp.int32)
    stream = cp.cuda.Stream(non_blocking=True)
    for iteration in range(1, 4):
        ens = SimpleNamespace(M=members, C=columns, N=nodes, reset=lambda: None, noah=None, substeps=1, routing_dt=1.0,
                              router=SimpleNamespace(arrays={"published": flow}, launch=idle.launch,
                                                     seed_segments=lambda stream: None), cfe=idle, runoff=idle,
                              rain=cp.zeros((members, columns)), pet_st=cp.zeros((members, columns)),
                              qinsur=cp.zeros(columns), pet=cp.zeros(columns))
        base = {name: idle for name in ("forcing64", "forcing32", "pet", "noah")}
        cp.cuda.get_current_stream().synchronize()
        _busy(queue)
        U = cp.full((members, 3), 0.25 * iteration)
        got = calibrate._run(cp, ens, base, U, table, zones, 2, hours, Gauges(gauges), stream)
        stream.synchronize()
        cp.cuda.get_current_stream().synchronize()
        for value in applied[-1].values():
            np.testing.assert_array_equal(cp.asnumpy(value), np.exp(np.full(value.shape, 0.25 * iteration)))
        want = [[100 + member * nodes + node for node in (6, 2)] for member in range(members)]
        np.testing.assert_array_equal(cp.asnumpy(got), np.broadcast_to(np.float32(want), (hours, members, 2)))
