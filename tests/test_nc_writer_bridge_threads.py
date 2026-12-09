"""The Rust history writer loads once even when many threads ask together.

Breakage it prevents: ensemble members stepped in one process (one thread
each, ``woof les-batch`` and the ensemble's concurrent ordinary members)
write their first history frame at the same moment.  Each thread found the
library unloaded, opened its own handle, and the last one replaced the
others, so a member whose schema was already defined failed with
"this schema was defined on a netcdf-writer library that has since been
replaced by a rebuild" and was written off.
"""
import threading
import time

import pytest

from woof.io import nc_writer_bridge as bridge


def test_concurrent_first_load_returns_one_library(monkeypatch):
    if bridge.unavailable_reason() is not None:
        pytest.skip("the Rust NetCDF writer library is not loadable here")
    resolve = bridge.resolve_ncwrite_bridge

    def slow_resolve():
        # Widen the window between the unset check and the assignment so
        # every thread is inside load() before the first one finishes.
        time.sleep(0.05)
        return resolve()

    monkeypatch.setattr(bridge, "resolve_ncwrite_bridge", slow_resolve)
    monkeypatch.setattr(bridge, "_LIBRARY", None)
    threads, barrier, results = 8, threading.Barrier(8), []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        library = bridge.load()
        with lock:
            results.append(library)

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    assert len(results) == threads
    assert len({id(library) for library in results}) == 1
    assert bridge._LIBRARY is results[0]
