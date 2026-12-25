"""Advisory file locks that work on POSIX and on Windows.

THE BREAKAGE THIS PREVENTS (hex 0.4.1 doors, Windows desktop, 2026-10-20):
the asset fetch, physics-resources fetch, init, s2s and cycle doors imported
``fcntl``, which Windows does not have, so ``woof hex fetch-assets`` died with
``ModuleNotFoundError: No module named 'fcntl'`` on every Windows install.
There ``fcntl`` is woof.hex.windows_host's, with shared locks as on Linux.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path


def lock(stream, *, shared: bool = False, blocking: bool = True) -> None:
    """Lock an open file; non-blocking and held elsewhere raises BlockingIOError."""
    import fcntl
    fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if blocking else fcntl.LOCK_NB))


def unlock(stream) -> None:
    import fcntl
    fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def held(path: Path, *, mode: str = "a"):
    """Hold an exclusive lock on ``path`` (created with its parents) for the block."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode) as stream:
        lock(stream)
        try:
            yield stream
        finally:
            unlock(stream)
