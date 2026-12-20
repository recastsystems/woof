"""The Rust scorer (``rw_verify --ensemble-score``, rw-wrfbatch's ens_score.rs), called by subcommand."""
from __future__ import annotations

import functools
import subprocess
from pathlib import Path

#: What ``rw_verify --ensemble-score version`` prints: the commands and file layouts this package writes.
CONTRACT = "gpuwm.ensemble-score.v1"


class NativeMissing(RuntimeError):
    pass


@functools.lru_cache(maxsize=4)
def _checked(path: str) -> str:
    """``path`` when it has the ensemble scorer.

    THE BREAKAGE THIS PREVENTS: an ``rw_verify`` from an older woof passes the engine's own contract check, reads
    ``--ensemble-score`` as an option it does not know and stops the run after every file has been fetched.
    """
    proc = subprocess.run([path, "--ensemble-score", "version"], capture_output=True, text=True)
    if proc.returncode != 0 or proc.stdout.strip() != CONTRACT:
        from woof import bridges
        raise NativeMissing(f"{path} has no ensemble scorer ({CONTRACT}): it was built from an older woof. "
                            f"{bridges.rustwx_build_hint()}")
    return path


def binary() -> Path:
    from woof import rustwx
    return Path(_checked(str(rustwx.verification_binary())))


def run(*args) -> str:
    proc = subprocess.run([str(binary()), "--ensemble-score", *map(str, args)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"rw_verify --ensemble-score {args[0]} failed: {proc.stderr.strip()}")
    return proc.stdout
