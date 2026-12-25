"""What a run says when the system killed one of its stages.

A process that runs the computer out of memory is ended by Linux with
SIGKILL, which no process can catch, so the stage itself says nothing.  The
run then ended with "FAILED  prepare (exit -9)" or "forecast stopped by
SIGKILL." and no word that memory ran out or what to change.  Linux counts
every such kill, and these words read that count: a kill while the count
moved was memory, a kill while it stood still came from somewhere else.
"""

from __future__ import annotations

from pathlib import Path
import sys

#: SIGKILL as ``subprocess`` reports it and as a shell reports it.
_KILLED = (-9, 137)

#: Windows STATUS_NO_MEMORY and STATUS_COMMITMENT_LIMIT, unsigned and signed.
_WINDOWS_NO_MEMORY = (0xC0000017, 0xC000012D,
                      0xC0000017 - (1 << 32), 0xC000012D - (1 << 32))

#: What lowers a stage's memory, by the first word that names the stage.
_REMEDIES = (
    (("prep", "hierarchy", "authority", "manifest", "analysis"),
     "make the domain smaller or give it fewer levels, or set "
     "WOOF_PREP_FORCING_WORKERS=1 so one forcing time is held at once"),
    (("render", "draw", "compare", "maps"),
     "draw fewer maps at once with --products NAME,NAME"),
    (("fetch", "download", "chem"),
     "close other programs on this computer, or fetch fewer hours"),
    (("",),
     "make the domain smaller or give it fewer levels; where the config sets "
     "[tiles], the domain is held in this computer's memory, and --tiles off "
     "keeps it on the card when it fits there"),
)


def _own_groups(root: Path, membership: str | None):
    """This process's memory cgroups: (folder, whether it is cgroup v2)."""

    if membership is None:
        try:
            membership = Path("/proc/self/cgroup").read_text(encoding="ascii", errors="replace")
        except OSError:
            membership = ""
    groups = []
    for line in membership.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3 or ".." in Path(parts[2]).parts:
            continue
        _, controllers, relative = parts
        if not controllers:
            groups.append((root / relative.lstrip("/"), True))
        elif "memory" in controllers.split(","):
            groups.append((root / "memory" / relative.lstrip("/"), False))
    # A container sees its own group at the root of the mount.
    return groups + [(root, True), (root / "memory", False)]


def _count(path: Path, key: str) -> int | None:
    try:
        for line in path.read_text(encoding="ascii", errors="replace").splitlines():
            words = line.split()
            if len(words) == 2 and words[0] == key:
                return int(words[1])
    except (OSError, ValueError):
        pass
    return None


def oom_kills(*, root=Path("/sys/fs/cgroup"), membership: str | None = None,
              vmstat=Path("/proc/vmstat")) -> int | None:
    """Processes Linux has killed for want of memory, or ``None`` if unread.

    The count of this process's own cgroup, whose stages are its members,
    where there is one; else the whole computer's.
    """

    for folder, v2 in _own_groups(Path(root), membership):
        count = _count(folder / ("memory.events" if v2 else "memory.oom_control"), "oom_kill")
        if count is not None:
            return count
    return _count(Path(vmstat), "oom_kill")


#: The count when this process started, which is before any stage of its run.
_AT_START = oom_kills() if sys.platform.startswith("linux") else None


def _largest_child_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(peak) * (1 if sys.platform == "darwin" else 1024) or None


def _memory_ceiling_bytes() -> int | None:
    """This computer's memory, or the limit its cgroup sets when that is less."""

    sizes = []
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemTotal:"):
                sizes.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    for folder, v2 in _own_groups(Path("/sys/fs/cgroup"), None):
        while True:
            try:
                sizes.append(int((folder / ("memory.max" if v2 else "memory.limit_in_bytes"))
                                 .read_text(encoding="ascii")))
            except (OSError, ValueError):
                pass
            if folder == folder.parent or folder == Path("/sys/fs/cgroup"):
                break
            folder = folder.parent
    return min((size for size in sizes if size > 0), default=None)


def _remedy(stage: str) -> str:
    name = stage.lower()
    for starts, remedy in _REMEDIES:
        if any(name.startswith(start) or (start and f" {start}" in name) for start in starts):
            return remedy
    return _REMEDIES[-1][1]


def killed_words(stage: str, code: int | None, *, before: int | None = None) -> str | None:
    """Why ``stage`` was killed and what to change, or ``None`` if it was not.

    ``before`` is :func:`oom_kills` from before the stage began; without it
    the count this process started with is used.
    """

    if code in _WINDOWS_NO_MEMORY:
        return (f"The computer ran out of memory during {stage}, so Windows ended it. "
                f"Next: {_remedy(stage)}.")
    if code not in _KILLED or sys.platform == "win32":
        return None
    before = _AT_START if before is None else before
    now = oom_kills()
    if before is not None and now is not None and now <= before:
        return (f"Something else on this computer ended {stage} with SIGKILL: Linux counted "
                "no kill for want of memory while it ran. Look for a job scheduler's time or "
                "memory limit, a memory watchdog, or a kill typed by hand, then start it again.")
    gib = 1024.0 ** 3
    peak, ceiling = _largest_child_bytes(), _memory_ceiling_bytes()
    held = ("" if peak is None else
            f" The largest process of this run held {peak / gib:.1f} GiB"
            + ("." if ceiling is None else f" of the {ceiling / gib:.1f} GiB it may use."))
    said = ("The computer ran out of memory during" if now is not None and before is not None
            else "The computer most likely ran out of memory during")
    return f"{said} {stage}, so the system ended it.{held} Next: {_remedy(stage)}."
