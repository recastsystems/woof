"""Cold receipts must observe the page cache, not only request eviction."""
import os
import sys

import pytest

from bench_projected_intermediate import evict


def _filesystem_type(path) -> str:
    """The type of the mount that holds ``path`` (the longest mount point that prefixes it), from /proc/mounts."""
    target, kind = os.path.realpath(path), ""
    best = -1
    with open("/proc/mounts", encoding="utf-8") as mounts:
        for line in mounts:
            parts = line.split()
            if len(parts) < 3:
                continue
            point = parts[1].replace("\\040", " ")
            if (target == point or target.startswith(point.rstrip("/") + "/")) and len(point) > best:
                best, kind = len(point), parts[2]
    return kind


@pytest.mark.skipif(sys.platform != "linux", reason="C3 component measurements run on Linux boxes")
def test_real_input_file_is_nonresident_after_eviction(tmp_path):
    if _filesystem_type(tmp_path) in ("tmpfs", "ramfs"):
        pytest.skip(f"{tmp_path} is on a memory filesystem: its pages are the file and cannot be evicted")
    path = tmp_path / "input.grib2"
    with path.open("wb") as handle:
        handle.write(b"input-cache-residency" * 4096)
        handle.flush()
        os.fsync(handle.fileno())
    assert path.read_bytes().startswith(b"input-cache-residency")
    rows = evict([path])
    assert rows[0]["resident_pages"] == 0
    assert rows[0]["pages"] > 0
    assert rows[0]["bytes"] == path.stat().st_size
