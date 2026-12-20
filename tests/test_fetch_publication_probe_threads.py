"""The publication probes' worker threads are joined, never dropped.

A thread released unjoined on another thread while it exits is detached
there, and glibc before 2.40 (BZ #19951, the live image's 2.39) can read
freed memory in that pthread_detach.  On the free-threaded CPython of the
live image, 3 of a run's 156 probe workers were detached by another thread
(a development machine, the 6 Dec 2026 request).  An early answer still does not wait for
the HEADs in flight.
"""

import threading
import time

from woof import fetch


def test_probe_workers_are_kept_and_joined_once_finished(monkeypatch):
    fetch._keep_probe_threads(())
    gate = threading.Event()

    def probe(url):
        if url.endswith("/0"):
            return False          # the first answer decides the rung
        gate.wait(10)
        return True

    urls = [f"https://example.invalid/{i}" for i in range(4)]
    started = time.monotonic()
    found, decided = fetch._rung_answer(urls, probe, workers=4)
    assert (found, decided) == (False, urls[0])
    assert time.monotonic() - started < 5, "an early answer must not wait for the HEADs in flight"
    kept = list(fetch._PROBE_THREADS)
    assert kept, "the workers still running are kept, not dropped"
    gate.set()
    for thread in kept:
        thread.join(10)
    joined = []
    real_join = threading.Thread.join

    def join(self, *args, **kwargs):
        joined.append(self)
        return real_join(self, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "join", join)
    fetch._keep_probe_threads(())
    assert fetch._PROBE_THREADS == []
    assert all(thread in joined for thread in kept)
