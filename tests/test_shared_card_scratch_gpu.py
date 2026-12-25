"""Two windows that step on one card at once never share kept scratch.

The tile buffers of a ``[tiles]`` run each have a stream, and two ranks of ``[devices]`` may share a card, each with a
thread and a stream.  WSM6 kept one column workspace per card, the arena of TEMPO, SA-TKE-EDMF, GFS SAS and NSCV was
one per card, and TEMPO kept one runtime for every card.  Their launches overlapped: 24 s into a
3 km 150 x 150 x 49 run with two ranks on one card WSM6 had potential temperature up to 11.9 K off (21 Dec 2026).
"""
import threading

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _busy(stream, seconds_of_work=60):
    """Queue work on ``stream`` so that what follows on it starts late."""
    with stream:
        a = cp.full((3000, 3000), 1e-4, dtype=cp.float32)
        b = a
        for _ in range(seconds_of_work):
            b = b @ a
    return b


def _start_together(streams):
    """Hold ``streams`` until one queued job ends, so that launches queued on them overlap."""
    busy = _busy(streams[0], 150)
    for stream in streams[1:]:
        stream.wait_event(streams[0].record())
    return busy


def _wsm6_state(seed, ny=32, nx=128, nz=49):
    rng = np.random.default_rng(seed)
    z = np.linspace(50.0, 17000.0, nz)[:, None, None]
    p = 1.0e5 * np.exp(-z / 7800.0) * np.ones((nz, ny, nx))
    pii = (p / 1.0e5) ** (287.0 / 1004.5)
    t = np.maximum(300.0 - 6.5e-3 * z, 212.0) + rng.uniform(-2, 2, (nz, ny, nx))
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qv = np.minimum(0.622 * es / np.maximum(p - es, 1.0), 0.02) * rng.uniform(0.8, 1.05, p.shape)
    warm = t > 273.15
    f = {"theta": t / pii, "qv": qv, "qc": np.where(warm, 1e-3, 1e-4) * rng.random(p.shape),
         "qr": np.where(warm, 3e-3, 0.0) * rng.random(p.shape), "qi": np.where(warm, 0.0, 2e-4) * rng.random(p.shape),
         "qs": np.where(warm, 0.0, 2e-3) * rng.random(p.shape), "qg": 2e-3 * rng.random(p.shape),
         "rho": p / (287.0 * t), "pii": pii, "pressure": p, "dz": np.full(p.shape, 350.0)}
    fields = {k: cp.asarray(v, dtype=cp.float32) for k, v in f.items()}
    fields.update({k: cp.zeros((nz, ny, nx), cp.float32) for k in ("effc", "effi", "effs")})
    fields.update({k: cp.zeros((ny, nx), cp.float32) for k in
                   ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr")})
    return fields


_ORDER = ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "rho", "pii", "pressure", "dz",
          "rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr")


@pytest.fixture
def forecast_wsm6(monkeypatch):
    """The form a default ``woof run`` launches: the one that keeps its workspace between calls."""
    from woof import numerics
    from woof.core import regional_speed
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv(regional_speed.FAST_LIBM_ENV, "1")
    assert regional_speed.fast_libm_enabled()


def _step(fields, calls):
    from woof.core.wsm6 import launch_wsm6
    for _ in range(calls):
        launch_wsm6(*(fields[k] for k in _ORDER), dt=12.0,
                    effc=fields["effc"], effi=fields["effi"], effs=fields["effs"])


def _words(fields):
    return {k: cp.asnumpy(v).tobytes() for k, v in fields.items()}


@pytest.mark.gpu
@pytest.mark.parametrize("threads", [False, True], ids=["two tile buffers", "two ranks on one card"])
def test_wsm6_windows_on_one_card_do_not_share_a_workspace(threads, forecast_wsm6):
    calls = 30                               # small windows: both launches fit on the card at once
    alone = []
    for seed in (1, 2):
        fields = _wsm6_state(seed)
        _step(fields, calls)
        alone.append(_words(fields))
    windows = [_wsm6_state(seed) for seed in (1, 2)]
    streams = [cp.cuda.Stream(non_blocking=True) for _ in windows]
    cp.cuda.runtime.deviceSynchronize()
    busy = _start_together(streams)
    if threads:
        gate = threading.Barrier(2)

        def rank(i):
            with cp.cuda.Device(0), streams[i]:
                gate.wait()
                _step(windows[i], calls)
        workers = [threading.Thread(target=rank, args=(i,)) for i in (0, 1)]
        [w.start() for w in workers]
        [w.join() for w in workers]
    else:
        for _ in range(calls):
            for i in (0, 1):
                with streams[i]:
                    _step(windows[i], 1)
    [s.synchronize() for s in streams]
    del busy
    for i in (0, 1):
        got = _words(windows[i])
        assert [k for k in got if got[k] != alone[i][k]] == []


@pytest.mark.gpu
def test_each_rank_on_a_card_has_its_own_wsm6_workspace(forecast_wsm6):
    """The launches above need not overlap on every card and driver; whose workspace each used does not vary."""
    from woof.core import wsm6
    kept = wsm6._WSM6_WS_CACHE
    kept.clear()
    gate = threading.Barrier(2)

    def rank(i):
        with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True) as stream:
            fields = _wsm6_state(i, ny=8, nx=64)
            gate.wait()
            _step(fields, 1)
            gate.wait()                      # both ranks alive: a thread's number is not used twice
            stream.synchronize()
    workers = [threading.Thread(target=rank, args=(i,)) for i in (1, 2)]
    [w.start() for w in workers]
    [w.join() for w in workers]
    assert len({int(block.data.ptr) for block in kept.values()}) == 2
    kept.clear()


@pytest.mark.gpu
def test_the_column_arena_is_one_per_thread_and_ordered_between_streams():
    from woof.core import column_scratch
    column_scratch.release()
    n = 1 << 20
    first, second = (cp.cuda.Stream(non_blocking=True) for _ in range(2))
    busy = _busy(first)
    with first:
        a = column_scratch.borrow(4 * n).view(cp.float32)
        a.fill(1.0)
        kept = a + 0.0                       # reads the arena after the fill, late: the stream is busy
    with second:
        b = column_scratch.borrow(4 * n).view(cp.float32)
        assert b.data.ptr == a.data.ptr      # one thread, one arena
        b.fill(2.0)
    first.synchronize()
    second.synchronize()
    assert busy is not None and float(kept.min()) == float(kept.max()) == 1.0
    other = []
    worker = threading.Thread(target=lambda: other.append(int(column_scratch.borrow(4 * n).data.ptr)))
    worker.start()
    worker.join()
    assert other[0] != int(a.data.ptr)       # another rank's thread has its own
    column_scratch.release()


@pytest.mark.gpu
def test_each_card_has_its_own_tempo_runtime(monkeypatch):
    from types import SimpleNamespace

    from woof.core import tempo, tempo_runtime
    built = []
    monkeypatch.setattr(tempo, "_RUNTIME", {})
    monkeypatch.setenv("WOOF_TEMPO_BLOB", "not-read")
    monkeypatch.setattr(tempo_runtime, "TempoRuntime", lambda *a, **k: built.append(k) or object())
    card = SimpleNamespace(id=0)
    monkeypatch.setattr(tempo, "cp", SimpleNamespace(cuda=SimpleNamespace(Device=lambda: card)))
    cfg = SimpleNamespace()
    on_first = tempo._runtime(cfg, 49)
    assert tempo._runtime(cfg, 49) is on_first
    card.id = 1
    assert tempo._runtime(cfg, 49) is not on_first and len(built) == 2
