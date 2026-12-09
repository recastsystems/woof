"""The table door clears the resume chunks of a staging name it never reuses.

The breakage this holds: rw_fetch asset now keeps the chunks of a stopped
download beside its output (``<output>.rwpart`` and ``.rwpart.json``) so a
later try can resume.  The table door stages each fetch under a name only
that call owns, so those chunks would never be resumed and would pile up
in the tables folder after every interrupted fetch.
"""

import os
import subprocess
import sys

from woof import table_assets
from woof.core.thompson_contract import TableAsset


def test_a_dead_writers_resume_chunks_are_removed_and_a_live_ones_kept(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=10)
    stale = f".lookup.dat.fetch-partial-{dead.pid}-" + "a" * 32
    live = f".lookup.dat.fetch-partial-{os.getpid()}-" + "b" * 32
    paths = [tmp_path / (stale + ".rwpart"), tmp_path / (stale + ".rwpart.json"),
             tmp_path / (live + ".rwpart"), tmp_path / (live + ".rwpart.json")]
    for path in paths:
        path.write_bytes(b"chunks")
    table_assets._cleanup_interrupted(tmp_path, TableAsset("lookup.dat", 0, ""))
    assert not paths[0].exists() and not paths[1].exists()
    assert paths[2].exists() and paths[3].exists()
