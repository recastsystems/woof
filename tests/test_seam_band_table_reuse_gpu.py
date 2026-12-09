"""A seam band table is uploaded once per set of pointers, not once per exchange.

``tilestream.multigpu._BandTable.launch`` built the table on the host, uploaded
it through a pinned slot, recorded an event and, every other launch, waited on
the host for the event of the slot's previous upload -- per table, per
exchange, on the stepping thread -- although the table depends only on the
carrier pointers, the staging pointer and the stream.  It now reuses the table
either device slot already holds for those.

THE BREAKAGES THESE PIN: an exchange that still uploads and waits with nothing
moved (the cost); a reused table after a carrier, the staging buffer or the
stream changed (a halo copied from or into memory the carrier has left, or a
copy that runs before its table landed); and any reuse moving one byte
differently from a table built fresh for every launch.
"""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


class _CountedEvent:
    """An event proxy counting records and host waits (launch reaches both)."""

    def __init__(self, event):
        self.event, self.records, self.waits = event, 0, 0

    def record(self, stream=None):
        self.records += 1
        return self.event.record(stream)

    def synchronize(self):
        self.waits += 1
        return self.event.synchronize()


def _table(arrays, axis="x", cut=2, live_is_source=True):
    from tilestream.multigpu import _Band, _BandTable

    bands, off = [], 0
    for name, a in arrays.items():
        it = a.dtype.itemsize
        rows = int(np.prod(a.shape[:-1]))
        width = cut * it
        pitch = a.shape[-1] * it
        start = (a.shape[-1] - cut - 1) * it
        bands.append(_Band(name=name, variant="t", rows=rows, width=width,
                           src_pitch=pitch, dst_pitch=pitch, src_off=start,
                           dst_off=start, buf_off=off))
        off += rows * width
    widths = [b.width for b in bands]
    table = _BandTable(0, [b.name for b in bands], [b.src_off for b in bands],
                       [b.src_pitch for b in bands], [b.buf_off for b in bands],
                       widths, widths, [b.rows for b in bands],
                       live_is_source=live_is_source)
    table.events = [_CountedEvent(e) for e in table.events]
    return table, off


def _band_bytes(arrays, cut=2):
    return b"".join(np.ascontiguousarray(a.get()[..., -cut - 1:-1]).tobytes()
                    for a in arrays.values())


def _carriers(rng):
    import cupy as cp

    return {"theta": cp.asarray(rng.standard_normal((6, 9, 11)).astype(np.float32)),
            "kpbl": cp.asarray(rng.integers(0, 50, (9, 11)).astype(np.int32)),
            "mask": cp.asarray(rng.integers(0, 255, (9, 11)).astype(np.uint8))}


def test_unchanged_pointers_reuse_the_table_on_the_card():
    """Six exchanges, new values each time, the same carriers: one upload, no
    host wait, and every exchange moves the current bytes.  The 3.0.11 base
    uploaded six times and waited four times."""
    import cupy as cp

    rng = np.random.default_rng(11)
    live = _carriers(rng)
    table, nbytes = _table(live)
    buf = cp.zeros(nbytes, dtype=cp.uint8)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.Device().synchronize()
    for step in range(6):
        with stream:
            for a in live.values():
                a += a.dtype.type(1)  # the step rewrites the carriers in place
        table.launch(live, int(buf.data.ptr), stream)
        stream.synchronize()
        assert buf.get().tobytes() == _band_bytes(live), step
    assert sum(e.records for e in table.events) == 1
    assert sum(e.waits for e in table.events) == 0


def test_a_carrier_that_moves_and_moves_back_is_read_where_it_is():
    """A carrier the driver re-binds every step alternates between two pool
    blocks: both tables stay on the card and each launch picks its own."""
    import cupy as cp

    rng = np.random.default_rng(12)
    live = _carriers(rng)
    other = live["theta"].copy() + 100
    blocks = [live["theta"], other]
    table, nbytes = _table(live)
    buf = cp.zeros(nbytes, dtype=cp.uint8)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.Device().synchronize()
    for step in range(8):
        live = dict(live, theta=blocks[step % 2])
        table.launch(live, int(buf.data.ptr), stream)
        stream.synchronize()
        assert buf.get().tobytes() == _band_bytes(live), step
    assert sum(e.records for e in table.events) == 2


def test_a_new_staging_buffer_or_stream_uploads_again():
    import cupy as cp

    rng = np.random.default_rng(13)
    live = _carriers(rng)
    table, nbytes = _table(live)
    first, second = cp.zeros(nbytes, cp.uint8), cp.zeros(nbytes, cp.uint8)
    s1, s2 = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
    cp.cuda.Device().synchronize()
    table.launch(live, int(first.data.ptr), s1)
    table.launch(live, int(second.data.ptr), s1)
    s1.synchronize()
    table.launch(live, int(second.data.ptr), s2)
    s2.synchronize()
    assert sum(e.records for e in table.events) == 3
    assert first.get().tobytes() == second.get().tobytes() == _band_bytes(live)


@pytest.mark.parametrize("live_is_source", [True, False])
def test_reused_tables_move_the_bytes_of_tables_built_fresh(live_is_source):
    """Against a table built anew for every launch, over re-binds and a
    staging change, with no host wait between launches."""
    import cupy as cp

    rng = np.random.default_rng(14 + live_is_source)
    live = _carriers(rng)
    kept, nbytes = _table(live, live_is_source=live_is_source)
    staging = [cp.zeros(nbytes, cp.uint8), cp.zeros(nbytes, cp.uint8)]
    retained = []
    stream = cp.cuda.Stream(non_blocking=True)
    got, want = [], []
    cp.cuda.Device().synchronize()
    with stream:
        for step in range(10):
            if step in (3, 7):
                live = dict(live, kpbl=live["kpbl"].copy())
                retained.append(live["kpbl"])
            if step == 5:
                staging[0] = cp.zeros(nbytes, cp.uint8)
                retained.append(staging[0])
            values = cp.asarray(rng.integers(0, 255, nbytes).astype(np.uint8))
            retained.append(values)
            fresh, _ = _table(live, live_is_source=live_is_source)
            retained.append(fresh)
            if live_is_source:
                for a in live.values():
                    a += a.dtype.type(3)
                kept.launch(live, int(staging[0].data.ptr), stream)
                fresh.launch(live, int(staging[1].data.ptr), stream)
                got.append(staging[0].copy())
                want.append(staging[1].copy())
            else:
                twin = {k: a.copy() for k, a in live.items()}
                retained.append(twin)
                staging[0][...] = values
                staging[1][...] = values
                kept.launch(live, int(staging[0].data.ptr), stream)
                fresh.launch(twin, int(staging[1].data.ptr), stream)
                got.append(cp.concatenate([a.view(cp.uint8).ravel() for a in live.values()]))
                want.append(cp.concatenate([a.view(cp.uint8).ravel() for a in twin.values()]))
    stream.synchronize()
    for step, (a, b) in enumerate(zip(got, want)):
        assert a.get().tobytes() == b.get().tobytes(), step


def test_a_replaced_inventory_is_read_again_and_reused_when_nothing_moved():
    """The same inventory dict skips the pointer read; a replaced one (every
    refresh that saw a move, and every walk, replaces it) is read again, and
    reuses the slot when its pointers are those already on the card."""
    import cupy as cp

    rng = np.random.default_rng(15)
    live = _carriers(rng)
    table, nbytes = _table(live)
    buf = cp.zeros(nbytes, dtype=cp.uint8)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.Device().synchronize()
    table.launch(live, int(buf.data.ptr), stream)
    table.launch(dict(live), int(buf.data.ptr), stream)  # a walk: same pointers
    assert sum(e.records for e in table.events) == 1
    moved = dict(live, theta=live["theta"] * 2)
    table.launch(moved, int(buf.data.ptr), stream)
    stream.synchronize()
    assert sum(e.records for e in table.events) == 2
    assert buf.get().tobytes() == _band_bytes(moved)
