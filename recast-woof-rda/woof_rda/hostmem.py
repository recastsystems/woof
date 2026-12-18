"""Host memory a process may still take, for the adjoint tape's spill to pinned host memory (WOOF-RDA 1.2.8)."""
from __future__ import annotations

from pathlib import Path

#: Host memory kept free while the tape spills to it (the rest of the process tree, the system, the file cache).
HOST_FLOOR_BYTES = 4 << 30
#: The host's memory is read again after this many bytes have gone to it.
HOST_CHECK_EVERY_BYTES = 1 << 30


def _read_int(path: str) -> int | None:
    try:
        txt = Path(path).read_text().strip()
    except OSError:
        return None
    return None if not txt or txt == "max" else int(txt)


def host_bytes_left(meminfo: str = "/proc/meminfo", cgroup: str = "/sys/fs/cgroup",
                    self_cgroup: str = "/proc/self/cgroup") -> int | None:
    """Host memory this process may still take: MemAvailable, and below it its memory cgroup's limit less what the
    group holds beside its page cache (cgroup v2; v1 memory.limit_in_bytes). None when unknown."""
    left = None
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                left = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    try:
        rel = Path(self_cgroup).read_text().splitlines()
        sub = next((ln.split(":", 2)[2] for ln in rel if ln.startswith("0::")), "")
    except OSError:
        sub = ""
    base = Path(cgroup) / sub.lstrip("/")
    limit = _read_int(str(base / "memory.max"))
    if limit is not None:
        cur = _read_int(str(base / "memory.current")) or 0
        file_cache = 0
        try:
            stat = dict(ln.split(None, 1) for ln in (base / "memory.stat").read_text().splitlines() if " " in ln)
            # the group's page cache on the file lists, which the kernel takes back before it ends anything. Not
            # "file": that counts shared memory too (/dev/shm, the ranks' exchange buffers), which cannot be taken
            # back without swap. THE BREAKAGE THIS PREVENTS: counted as free, the ranks' /dev/shm (17 GB of it mapped
            # in the rank the kernel ended) let the 60 km fit in a 40 GiB scope run on to the kernel's kill instead of
            # the named stop (1.2.8 release box, 18 Dec 2026).
            file_cache = int(stat.get("active_file", "0")) + int(stat.get("inactive_file", "0"))
        except (OSError, ValueError):
            pass
        cg_left = limit - cur + file_cache
        left = cg_left if left is None else min(left, cg_left)
    else:
        limit1 = _read_int(str(Path(cgroup) / "memory" / "memory.limit_in_bytes"))
        use1 = _read_int(str(Path(cgroup) / "memory" / "memory.usage_in_bytes"))
        if limit1 is not None and use1 is not None and limit1 < (1 << 60):
            cg_left = limit1 - use1
            left = cg_left if left is None else min(left, cg_left)
    return left


def host_room_problem(left: int | None, nb: int, spilled: int, floor: int = HOST_FLOOR_BYTES) -> str | None:
    """The refusal's words when taking nb more bytes would leave less than the floor, else None."""
    if left is None or left - nb >= floor:
        return None
    g = float(1 << 30)
    return (f"HOST MEMORY: this rank's adjoint tape has sent {spilled / g:.1f} GiB to host memory in this run, and the "
            f"host has {max(left, 0) / g:.1f} GiB left ({floor / g:.0f} GiB kept free); give the tape a folder on "
            f"disk (WOOF_RDA_TAPE_SPILL_DIR=DIR, or the global driver's --tape-spill-dir DIR), or more card budget "
            f"(--max-vram-gib) so less of the tape leaves the card")
