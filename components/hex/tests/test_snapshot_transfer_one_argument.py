"""The same-host boundary collection's one-argument download works.

THE BREAKAGE THIS PREVENTS (hexhistclose-r2, 27 Nov 2026): collect_owned_deferred calls its ``download`` with the
array alone, and the rank group hands it SnapshotTransfer.download, which required ``cp``: every same-host run
stopped at its first boundary with a TypeError."""
import inspect
from types import SimpleNamespace

import numpy as np

from woof.hex import snapshot_transfer
from woof.hex.drivers import samehost_identity_v841, samehost_rank_group_v841


class _Device:
    id = 0


class FakeCupy:
    """A module with no device arrays: download takes its host branch."""

    class ndarray:  # nothing is an instance
        pass

    cuda = SimpleNamespace(Device=lambda *a: _Device(), get_current_stream=lambda: object())


def test_download_takes_the_array_alone(monkeypatch):
    monkeypatch.setattr("woof.hex.frame_transport.current_lease", lambda: None)
    transfer = snapshot_transfer.SnapshotTransfer(FakeCupy)
    value = np.arange(6, dtype=np.float32).reshape(2, 3)
    host = transfer.download(value)
    assert np.array_equal(host, value) and host is not value
    assert np.array_equal(transfer.download(value, FakeCupy), value)


def test_the_collection_calls_download_with_one_argument_and_the_rank_group_hands_it_the_transfer():
    collect = inspect.getsource(samehost_identity_v841._collect)
    assert "host_of(array)" in collect and "host_of(arrays[path])" in collect
    group = inspect.getsource(samehost_rank_group_v841)
    assert group.count("collect_owned_deferred(ctx.layouts, ctx.rank, ctx.stack, transfer.download)") == 2
