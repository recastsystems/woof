"""A queued SA-TKE-EDMF launch writes its tendencies to the arrays it was given.

The kernel reads the addresses of its moisture tendency arrays from a table on the card.  The table was one slot,
filled by an asynchronous copy from pinned host memory that the next call overwrote: with the host a call ahead, the
earlier launch wrote its vapour, cloud, rain and ice tendencies into the later call's arrays and left its own as they
were allocated.  A plain one-card run of the suite then stopped with "CCPP TKE-EDMF returned non-finite output"
(21 Dec 2026, 150 x 150 x 49 at 3 km, step 4).
"""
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


@pytest.mark.gpu
def test_a_queued_satmedmf_launch_keeps_the_addresses_it_was_given():
    """The output table was a pinned slot the next call rewrote before the card had copied it."""
    from woof.core import satmedmf
    stream = cp.cuda.Stream(non_blocking=True)
    busy = _busy(stream)
    with stream:
        early = [cp.empty(8, cp.float32) for _ in range(6)]
        late = [cp.empty(8, cp.float32) for _ in range(6)]
        first = satmedmf._pointer_table(early)
        read = first + cp.uint64(0)          # what a launch queued now would read
        satmedmf._pointer_table(late)
    stream.synchronize()
    assert busy is not None and cp.asnumpy(read).tolist() == [a.data.ptr for a in early]
