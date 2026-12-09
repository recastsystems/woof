"""The Noah-MP CUDA graph under an adaptive time step, against the eager slab.

``_lsm_step_slab`` can capture its single-chunk land solve as a CUDA graph and
replay it (``WOOF_NOAHMP_CUDA_GRAPH``).  A replay runs the kernels exactly as
captured, so anything that changes between calls has to be read from a buffer
the graph owns, and the cache that holds the graph has to hand each caller its
own.  These tests hold the graph path to the eager path bit for bit while the
step changes on every call, which is what an adaptive-dt forecast does, and
pin the four defects that made the graph useless there:

* ``dt`` was baked into the capture and into the cache key, so every changed
  step built a new entry and a new private pool and the graph was almost
  never replayed;
* replaced entries kept their pools resident until the cyclic collector ran;
* the cache was keyed on the card alone, so two ranks sharing a card (or a
  parent and its nest) replaced each other's entry on every call;
* a refused capture (CUDA's stream-capture errors) stopped the forecast,
  although nothing it recorded had run and the step could still be computed.

The write-back kernel's device-step variant is checked against its host-step
spelling on the same inputs, and every identity gate has a companion that
shows the comparison can fail.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from conftest import requires_gpu

cp = pytest.importorskip("cupy")

#: A step that changes on every call, as an adaptive clock's does; the third
#: call is the capture, so every later call replays at a step it was not
#: captured with.
_STEPS = (12.0, 11.0, 10.5, 12.0, 9.75, 11.25, 12.0, 10.0)


def _driver(**kwargs):
    from test_noahmp_runtime import _build
    return _build(nx=6, ny=4, water_columns=1, snow_mm=45.0, snow_depth_m=0.16,
                  **kwargs)


def _written(driver):
    from test_noahmp_runtime import _ALL_WRITTEN
    return {name: cp.asnumpy(driver.fields[name]) for name in _ALL_WRITTEN}


def _assert_same(a, b, label):
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(
            a[name].reshape(-1).view(np.uint8), b[name].reshape(-1).view(np.uint8),
            err_msg=f"{label}: {name}")


def _march(state, cfg, driver, ledger, steps=_STEPS):
    """Step the domain once per entry of ``steps``, Noah-MP at that dt."""
    from woof.core import health_ledger
    from woof.core.dycore import step

    for dt in steps:
        driver.bldt_seconds = float(dt)
        with health_ledger.deferring(ledger):
            step(state, cfg)
        ledger.drain()


class _Counts:
    """Entries built and captures ended on the graph path."""

    def __init__(self, monkeypatch):
        import woof.core.noahmp_runtime as runtime

        self.entries = []
        self.captures = 0
        real_init = runtime._NoahmpSlabGraph.__init__
        counts = self

        def init(graph, *args, **kwargs):
            counts.entries.append(graph)
            real_init(graph, *args, **kwargs)

        monkeypatch.setattr(runtime._NoahmpSlabGraph, "__init__", init)
        real_end = cp.cuda.Stream.end_capture

        def end_capture(stream, *args, **kwargs):
            graph = real_end(stream, *args, **kwargs)
            counts.captures += 1
            return graph

        monkeypatch.setattr(cp.cuda.Stream, "end_capture", end_capture)


def _run(monkeypatch, *, graph, steps=_STEPS):
    from woof.core.health_ledger import HealthLedger

    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1" if graph else "0")
    state, cfg, driver = _driver()
    ledger = HealthLedger(label="noahmp graph test")
    _march(state, cfg, driver, ledger, steps)
    return _written(driver)


@requires_gpu
def test_an_adaptive_step_replays_one_graph_bitwise(monkeypatch):
    """Eight calls at eight steps: one entry, one capture, the eager slab's bits."""
    eager = _run(monkeypatch, graph=False)
    counts = _Counts(monkeypatch)
    replayed = _run(monkeypatch, graph=True)
    _assert_same(replayed, eager, "graph against eager under a changing dt")
    assert len(counts.entries) == 1, (
        f"{len(counts.entries)} graph entries for {len(_STEPS)} calls; a changed "
        "dt must not rebuild the entry")
    assert counts.captures == 1, f"{counts.captures} captures, expected one"


def test_the_switch_reads_the_usual_words_and_refuses_the_rest(monkeypatch):
    """``0``, ``false``, ``off`` and ``no`` turn the graph off (they used to turn it on: only
    ``0`` was read as off); a value that is neither on nor off is refused by name."""
    import woof.core.noahmp_runtime as runtime

    for value in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", value)
        assert runtime.graph_requested() is False, value
    for value in ("1", "true", "On", "yes", ""):
        monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", value)
        assert runtime.graph_requested() is True, value
    monkeypatch.delenv("WOOF_NOAHMP_CUDA_GRAPH")
    assert runtime.graph_requested() is True
    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "disable")
    with pytest.raises(ValueError, match="WOOF_NOAHMP_CUDA_GRAPH"):
        runtime.graph_requested()


def test_the_preflight_prices_the_graph_pool_where_the_graph_can_run(monkeypatch):
    """The graph's private pool is a resident row of the Noah-MP price whenever the graph can
    run, and absent where it cannot (switch off, more columns than GRAPH_COLUMN_LIMIT, an
    option the graph leaves to the eager slab)."""
    import dataclasses
    from woof.config import RunConfig
    import woof.core.noahmp_runtime as runtime
    from woof.core import preflight

    monkeypatch.delenv("WOOF_NOAHMP_CUDA_GRAPH", raising=False)
    cfg = RunConfig(nx=200, ny=160, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=15.0,
                    run_seconds=0.0, sf_surface_physics=4)
    row = preflight.noahmp_lsm_cache_shapes(cfg).get("noahmp_lsm/cuda_graph_pool")
    if row is None:
        pytest.skip("this configuration takes the host Noah-MP route")
    assert row == (32000, runtime.GRAPH_POOL_BYTES_PER_COLUMN)
    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "0")
    assert "noahmp_lsm/cuda_graph_pool" not in preflight.noahmp_lsm_cache_shapes(cfg)
    monkeypatch.delenv("WOOF_NOAHMP_CUDA_GRAPH")
    monkeypatch.setattr(runtime, "GRAPH_COLUMN_LIMIT", 31999)
    assert "noahmp_lsm/cuda_graph_pool" not in preflight.noahmp_lsm_cache_shapes(cfg)
    monkeypatch.setattr(runtime, "GRAPH_COLUMN_LIMIT", 262144)
    urban = dataclasses.replace(cfg, sf_urban_physics=1)
    assert runtime.graph_columns(urban) == 0


@requires_gpu
def test_the_graph_is_the_default_and_zero_turns_it_off(monkeypatch):
    """Unset, the switch takes the graph (one entry, one capture, the eager
    bits); ``WOOF_NOAHMP_CUDA_GRAPH=0`` builds no entry at all."""
    from woof.core.health_ledger import HealthLedger

    counts = _Counts(monkeypatch)
    eager = _run(monkeypatch, graph=False)
    assert counts.entries == [] and counts.captures == 0
    monkeypatch.delenv("WOOF_NOAHMP_CUDA_GRAPH", raising=False)
    state, cfg, driver = _driver()
    _march(state, cfg, driver, HealthLedger(label="default"))
    _assert_same(_written(driver), eager, "the default against WOOF_NOAHMP_CUDA_GRAPH=0")
    assert len(counts.entries) == 1 and counts.captures == 1


@requires_gpu
def test_glacier_columns_beside_the_graph_keep_the_eager_bits(monkeypatch):
    """Glacier columns run eagerly beside the replayed land graph, at each call's dt.

    The glacier driver takes dt as a launch argument, so it stays out of the
    capture; this holds a mixed land / glacier / water domain to the eager
    slab while dt changes, and checks the glacier columns were there.
    """
    from woof.core.health_ledger import HealthLedger
    from test_noahmp_runtime import _ICE

    vegtyp = np.tile([1, 10, _ICE, 1, 10, _ICE], (4, 1))

    def run(graph):
        monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1" if graph else "0")
        state, cfg, driver = _driver(vegtyp=vegtyp)
        _march(state, cfg, driver, HealthLedger(label="glacier"))
        # column 2 of 6 on four rows; column 5 is the water column
        assert int(driver.last_noahmp_census["glacier"]) == 4
        return _written(driver)

    eager = run(False)
    counts = _Counts(monkeypatch)
    replayed = run(True)
    _assert_same(replayed, eager, "graph beside glacier columns")
    assert len(counts.entries) == 1 and counts.captures == 1


@requires_gpu
def test_a_glacier_column_that_appears_after_the_capture_is_solved(monkeypatch):
    """A cell turns from sea ice to glacier after the graph was captured.

    The glacier set follows XICE (sea ice is never glacier), and XICE is
    written in place, so nothing in the cache key moves when a glacier column
    appears.  A glacier count read once when the entry was built (zero here)
    skipped the glacier driver from then on and left the new column unsolved.
    """
    from woof.core.health_ledger import HealthLedger
    from test_noahmp_runtime import _ICE

    vegtyp = np.full((4, 6), 1)
    vegtyp[1, 2] = _ICE
    xice = np.zeros((4, 6))
    xice[1, 2] = 1.0

    def run(graph):
        monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1" if graph else "0")
        state, cfg, driver = _driver(vegtyp=vegtyp, xice=xice)
        # XICE written in place is a surface identity that changes (prognostic
        # sea ice); a static identity would take the compacted layout, which
        # refuses the edit by name (tests/test_noahmp_compact_layout_gpu.py).
        driver.noahmp_params.static_surface_identity = False
        ledger = HealthLedger(label="glacier appears")
        _march(state, cfg, driver, ledger, _STEPS[:4])
        driver.fields["xice"][1, 2] = 0.0  # the ice is now on land: a glacier column
        _march(state, cfg, driver, ledger, _STEPS[4:])
        assert int(driver.last_noahmp_census["glacier"]) == 1
        return _written(driver)

    eager = run(False)
    counts = _Counts(monkeypatch)
    replayed = run(True)
    assert len(counts.entries) == 1 and counts.captures == 1
    _assert_same(replayed, eager, "graph after a glacier column appeared")


@requires_gpu
def test_a_layout_at_new_addresses_replays_the_same_graph(monkeypatch):
    """The surface layout is rebuilt every call; where it lands must not matter.

    Each call's layout is moved to fresh allocations (the old ones kept alive,
    so no address can repeat).  Read in place, every move rebuilt the entry;
    staged into the graph's buffers, one capture serves every call, bit for
    bit.
    """
    import woof.core.noahmp_surface_device as surface

    eager = _run(monkeypatch, graph=False)
    real = surface.layout
    kept = []

    def moved(*args, **kwargs):
        built = real(*args, **kwargs)
        kept.append(built)
        return {key: value.copy() if isinstance(value, cp.ndarray) else value
                for key, value in built.items()}

    monkeypatch.setattr(surface, "layout", moved)
    counts = _Counts(monkeypatch)
    replayed = _run(monkeypatch, graph=True)
    _assert_same(replayed, eager, "graph with a moving layout")
    assert len(counts.entries) == 1, f"{len(counts.entries)} entries for one domain"
    assert counts.captures == 1


@requires_gpu
def test_the_graph_identity_can_see_a_stale_step(monkeypatch):
    """Freeze the staged step at its capture value; the slab must move.

    This is the defect the device step removes: a replay at the step the graph
    was captured with.  Until it is seen to be rejected, the identity above is
    a comparison that has never failed.
    """
    import woof.core.noahmp_runtime as runtime

    eager = _run(monkeypatch, graph=False)
    real = runtime._NoahmpSlabGraph.stage_inputs

    def frozen(graph, *args):
        real(graph, *args)
        if graph.graph is not None:
            with args[-1]:  # the graph's own stream, the last argument
                graph.dt.fill(np.float32(_STEPS[2]))
            graph.last_dt = None

    monkeypatch.setattr(runtime._NoahmpSlabGraph, "stage_inputs", frozen)
    stale = _run(monkeypatch, graph=True)
    assert any(not np.array_equal(stale[name], eager[name]) for name in eager), (
        "replaying at the capture's step left every written field unchanged; "
        "the identity gate cannot see a baked-in dt")


@requires_gpu
def test_the_write_back_reads_a_device_step_as_its_host_step(monkeypatch):
    """The fused write-back with ``dt`` on the device against ``dt`` as an argument."""
    import woof.core.noahmp_runtime as runtime
    from woof.core.dycore import step
    from woof.core.noahmp_slab_libm import write_slab_arithmetic

    saved = []
    real = runtime._write_back_slab

    def keep(fields, j, i, r, *, nsoil, dt, active=None):
        saved.append(({k: v.copy() for k, v in fields.items()}, j.copy(), i.copy(),
                      {k: v.copy() for k, v in r.items()}, nsoil, dt,
                      None if active is None else active.copy()))
        return real(fields, j, i, r, nsoil=nsoil, dt=dt, active=active)

    monkeypatch.setattr(runtime, "_write_back_slab", keep)
    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "0")
    state, cfg, driver = _driver()
    driver.bldt_seconds = 10.5
    step(state, cfg)
    fields, j, i, values, nsoil, dt, active = saved[0]
    assert float(dt) == 10.5
    host = {k: v.copy() for k, v in fields.items()}
    device = {k: v.copy() for k, v in fields.items()}
    assert write_slab_arithmetic(host, j, i, values, nsoil=nsoil, dt=np.float32(dt),
                                 active=active)
    step_buffer = cp.full(int(j.size), np.float32(dt), dtype=cp.float32)
    assert write_slab_arithmetic(device, j, i, values, nsoil=nsoil, dt=step_buffer,
                                 active=active)
    _assert_same({k: cp.asnumpy(v) for k, v in device.items()},
                 {k: cp.asnumpy(v) for k, v in host.items()}, "device dt")
    # And the device step is really read: another value moves ACSNOM.
    other = {k: v.copy() for k, v in fields.items()}
    values = dict(values, qmelt=cp.full_like(values["qmelt"], np.float32(1e-3)))
    assert write_slab_arithmetic(other, j, i, values, nsoil=nsoil,
                                 dt=cp.full(int(j.size), np.float32(3.0), cp.float32),
                                 active=active)
    again = {k: v.copy() for k, v in fields.items()}
    assert write_slab_arithmetic(again, j, i, values, nsoil=nsoil, dt=np.float32(dt),
                                 active=active)
    assert not np.array_equal(cp.asnumpy(other["acsnom"]), cp.asnumpy(again["acsnom"]))


@requires_gpu
def test_a_replaced_entry_gives_its_pool_back(monkeypatch):
    """Rebuild the entry on every call; no replaced pool may keep card memory."""
    import woof.core.noahmp_runtime as runtime

    real_key = runtime._noahmp_graph_key
    calls = iter(range(1000))
    monkeypatch.setattr(runtime, "_noahmp_graph_key",
                        lambda *a, **k: (*real_key(*a, **k), next(calls)))
    counts = _Counts(monkeypatch)
    _run(monkeypatch, graph=True, steps=_STEPS[:6])
    replaced = counts.entries[:-1]
    assert len(replaced) >= 4
    held = [graph.pool.total_bytes() for graph in replaced]
    assert held == [0] * len(replaced), (
        f"replaced Noah-MP graph entries still hold {held} bytes of card memory")


@requires_gpu
def test_two_ledgers_on_one_card_keep_a_graph_each(monkeypatch):
    """Two domains stepped in turn, each in its own step scope: a capture each.

    Two ranks sharing a card, or a parent and its nest, are this shape.  With
    the cache keyed on the card alone each call replaced the other's entry, so
    neither ever replayed and every call built a new pool.
    """
    from woof.core.health_ledger import HealthLedger

    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "0")
    eager = _run(monkeypatch, graph=False)
    counts = _Counts(monkeypatch)
    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1")
    pair = [(*_driver(), HealthLedger(label=f"domain {k}")) for k in (0, 1)]
    for dt in _STEPS:
        for state, cfg, driver, ledger in pair:
            _march(state, cfg, driver, ledger, (dt,))
    for k, (_, _, driver, _) in enumerate(pair):
        _assert_same(_written(driver), eager, f"domain {k}")
    assert len(counts.entries) == 2, f"{len(counts.entries)} entries for two domains"
    assert counts.captures == 2, f"{counts.captures} captures for two domains"


@requires_gpu
def test_two_rank_threads_build_under_the_lock_and_replay_without_it(monkeypatch):
    """Two threads on one card, each on its own non-blocking stream as a rank is.

    The build lock is entered for each entry's warm call and its capture --
    four times for two ranks -- and never on a replay; both ranks keep the
    eager slab's bits.
    """
    import woof.core.noahmp_runtime as runtime
    from woof.core.health_ledger import HealthLedger

    eager = _run(monkeypatch, graph=False)

    class Recording:
        def __init__(self):
            self.lock = threading.Lock()
            self.entered = 0

        def __enter__(self):
            self.lock.acquire()
            self.entered += 1
            return self

        def __exit__(self, *exc):
            self.lock.release()
            return False

    recording = Recording()
    monkeypatch.setattr(runtime, "_NOAHMP_GRAPH_BUILD_LOCK", recording)
    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1")
    counts = _Counts(monkeypatch)
    pair = [(*_driver(), HealthLedger(label=f"rank {k}")) for k in (0, 1)]
    errors = []

    def rank(state, cfg, driver, ledger):
        try:
            with cp.cuda.Stream(non_blocking=True) as stream:
                _march(state, cfg, driver, ledger)
                stream.synchronize()
        except BaseException as exc:  # reported below, on the test thread
            errors.append(exc)

    threads = [threading.Thread(target=rank, args=member) for member in pair]
    cp.cuda.Device().synchronize()  # the builds ran on the legacy stream
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    for k, (_, _, driver, _) in enumerate(pair):
        _assert_same(_written(driver), eager, f"rank {k}")
    assert counts.captures == 2, f"{counts.captures} captures for two ranks"
    assert recording.entered == 4, (
        f"the build lock was entered {recording.entered} times for two ranks' "
        "warm calls and captures; expected 4, and none on a replay")


@requires_gpu
def test_another_threads_default_stream_work_does_not_break_the_capture(monkeypatch):
    """A one-card forecast captures on a stream of its own; a helper thread's
    default-stream copies during that capture must neither fail nor spoil it.

    The forecast thread runs on the legacy default stream, so the graph is
    captured on an auxiliary stream.  Created blocking, that stream is
    implicitly ordered against every thread's legacy-stream work: one
    ``cupy.asnumpy`` from another thread during the one-time capture failed
    that thread's call (cudaErrorStreamCaptureImplicit) and invalidated the
    capture.
    """
    eager = _run(monkeypatch, graph=False)
    counts = _Counts(monkeypatch)
    done = threading.Event()
    errors = []
    copies = [0]

    def helper():
        try:
            probe = cp.arange(4096, dtype=cp.float32)
            while not done.is_set():
                cp.asnumpy(probe)  # the legacy default stream of this thread
                copies[0] += 1
        except BaseException as exc:  # reported below, on the test thread
            errors.append(exc)

    thread = threading.Thread(target=helper)
    thread.start()
    try:
        replayed = _run(monkeypatch, graph=True)
    finally:
        done.set()
        thread.join()
    assert copies[0] > 0
    assert not errors, errors
    _assert_same(replayed, eager, "graph beside a helper thread")
    assert counts.captures == 1
    assert counts.entries[0].refused_captures == 0
    assert counts.entries[0].graph is not None


def _refuse_while_capturing(monkeypatch, times):
    """Make the slab body raise CUDA's capture refusal during the next captures."""
    import woof.core.noahmp_slab_libm as slab_libm

    real = slab_libm.take_slab_rows
    left = [times]

    def refusing(*args, **kwargs):
        if left[0] and cp.cuda.get_current_stream().is_capturing():
            left[0] -= 1
            raise cp.cuda.runtime.CUDARuntimeError(900)  # StreamCaptureUnsupported
        return real(*args, **kwargs)

    monkeypatch.setattr(slab_libm, "take_slab_rows", refusing)
    return left


@requires_gpu
def test_a_refused_capture_runs_the_step_eagerly_and_captures_later(monkeypatch):
    """One refused capture: the call still advances the land, the next call captures."""
    eager = _run(monkeypatch, graph=False)
    left = _refuse_while_capturing(monkeypatch, 1)
    counts = _Counts(monkeypatch)
    replayed = _run(monkeypatch, graph=True)
    assert left == [0]
    _assert_same(replayed, eager, "after one refused capture")
    assert len(counts.entries) == 1
    assert counts.entries[0].refused_captures == 1
    assert counts.entries[0].graph is not None, "no capture after the refused one"


@requires_gpu
def test_a_capture_refused_every_time_stops_trying(monkeypatch, capsys):
    """Refused on every attempt: three tries, then the domain runs without the graph."""
    import woof.core.noahmp_runtime as runtime

    eager = _run(monkeypatch, graph=False)
    _refuse_while_capturing(monkeypatch, 1000)
    counts = _Counts(monkeypatch)
    replayed = _run(monkeypatch, graph=True)
    _assert_same(replayed, eager, "with every capture refused")
    graph = counts.entries[0]
    assert graph.refused_captures == runtime._CAPTURE_ATTEMPTS
    assert graph.graph is None
    assert "runs without the graph" in capsys.readouterr().err


def _run_with_fault(monkeypatch, *, graph, fault):
    """Four calls (the third captures), then ``fault`` written into the fields, then the rest:
    every call after the fault is a replay on the graph path.  Returns the exception the
    march raised, or None."""
    from woof.core.health_ledger import HealthLedger

    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1" if graph else "0")
    state, cfg, driver = _driver()
    ledger = HealthLedger(label="noahmp graph health")
    _march(state, cfg, driver, ledger, _STEPS[:4])
    fault(driver.fields)
    try:
        _march(state, cfg, driver, ledger, _STEPS[4:])
    except Exception as error:      # noqa: BLE001 - compared below
        return error
    return None


@requires_gpu
@pytest.mark.parametrize("fault", ["smois_negative", "swdown_huge"])
def test_a_replayed_step_raises_the_eager_health_refusal(monkeypatch, fault):
    """A land column made unphysical after the capture: the replayed graph stops the step with
    the eager slab's refusal.  The breakage this prevents: a replay that does not restore the
    health ledger's descriptions of its sites, so a flag the graph raised on a replayed step was
    read by no site and dropped (HealthLedger raises only for described sites)."""
    faults = {"smois_negative": lambda f: f["smois"].fill(np.float32(-0.5)),
              "swdown_huge": lambda f: f["swdown"].fill(np.float32(1e6))}
    eager = _run_with_fault(monkeypatch, graph=False, fault=faults[fault])
    counts = _Counts(monkeypatch)
    replayed = _run_with_fault(monkeypatch, graph=True, fault=faults[fault])
    assert counts.captures == 1
    assert eager is not None, f"the eager slab accepted the {fault} column"
    assert type(replayed) is type(eager), (
        f"eager raised {type(eager).__name__}, the replayed graph {type(replayed).__name__}")


@requires_gpu
def test_a_grid_wider_than_one_eager_chunk_takes_the_graph_in_one_chunk(monkeypatch):
    """The graph's bound is its own (GRAPH_COLUMN_LIMIT), not the eager launch bound: with the
    eager slab cut into 7-column launches, the test grid's 20 land columns (24 grid columns, the
    compacted layout steps land only) still capture one graph and replay the eager chunks' words.
    The breakage this prevents: the default-on graph never
    running on a grid or rank wider than WOOF_NOAHMP_SLAB_CHUNK (65,536 by default), 127,000
    to 142,000 columns a rank on a 1130 x 800 grid over eight cards."""
    import woof.core.noahmp_runtime as runtime

    monkeypatch.setattr(runtime, "SLAB_COLUMN_CHUNK", 7)
    eager = _run(monkeypatch, graph=False)
    counts = _Counts(monkeypatch)
    replayed = _run(monkeypatch, graph=True)
    _assert_same(replayed, eager, "one graph chunk against 7-column eager chunks")
    assert len(counts.entries) == 1 and counts.captures == 1
    monkeypatch.setattr(runtime, "GRAPH_COLUMN_LIMIT", 5)
    counts = _Counts(monkeypatch)
    _run(monkeypatch, graph=True)
    assert counts.entries == [], "more columns than GRAPH_COLUMN_LIMIT built a graph"


@requires_gpu
@pytest.mark.parametrize("nx, ny", [(200, 160), (400, 283)])
def test_the_graph_pool_stays_inside_its_price(monkeypatch, nx, ny):
    """The private pool a grid's graph keeps after its capture is within the preflight's
    price, columns x GRAPH_POOL_BYTES_PER_COLUMN.  The breakage this prevents: a pool the
    memory preflight under-prices, so an admitted run runs out of card memory.  400 x 283
    is the worst measured shape (the pool keeps about 6,100 to 6,500 bytes a column there,
    against a demand of 4,608); 200 x 160 is the 3 km case's grid."""
    from woof.core.health_ledger import HealthLedger
    import woof.core.noahmp_runtime as runtime

    monkeypatch.setenv("WOOF_NOAHMP_CUDA_GRAPH", "1")
    from test_noahmp_runtime import _build
    state, cfg, driver = _build(nx=nx, ny=ny, water_columns=20)
    counts = _Counts(monkeypatch)
    _march(state, cfg, driver, HealthLedger(label="noahmp graph price"), _STEPS[:4])
    assert counts.captures == 1
    held = counts.entries[0].pool.total_bytes()
    price = runtime.graph_columns(cfg) * runtime.GRAPH_POOL_BYTES_PER_COLUMN
    print(f"Noah-MP graph pool: {held} bytes held at {cfg.nx * cfg.ny} columns "
          f"({held / (cfg.nx * cfg.ny):.0f} per column); priced {price}")
    assert 0 < held <= price


@requires_gpu
def test_any_other_error_in_the_body_still_stops_the_step(monkeypatch):
    """Only CUDA's capture refusals are retried; a real failure propagates."""
    import woof.core.noahmp_slab_libm as slab_libm

    real = slab_libm.take_slab_rows

    def broken(*args, **kwargs):
        if cp.cuda.get_current_stream().is_capturing():
            raise ValueError("a broken parameter row")
        return real(*args, **kwargs)

    monkeypatch.setattr(slab_libm, "take_slab_rows", broken)
    with pytest.raises(ValueError, match="broken parameter row"):
        _run(monkeypatch, graph=True)
