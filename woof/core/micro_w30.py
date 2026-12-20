"""WOOF_MICRO_W30=1: the wave-30 microphysics rewrite (experimental, opt-in, off by default).

What it changes, in one process, for TEMPO v3.2.5 (mp_physics=900) and classic Thompson (mp 8):

* TEMPO: every collection and source network limits all of its mass sinks together (one factor
  per process, shared by its mass and number rates), in place of the per-process caps and the
  default closed limiter (Thompson has this by default in fast numerics:
  woof.core.thompson_closed, which this switch includes);
* explicit sedimentation becomes an inventory-limited upwind flux (TEMPO and Thompson), and
  TEMPO's semi-Lagrangian sedimentation a slope-limited exact-overlap remap;
* the trace floors (``R1`` deletions, ``min_qv`` floors) are removed;
* TEMPO's first call gives cloud ice that arrives with no number the number WRF's real.exe
  make_IceNumber gives Thompson (aerosol-aware runs only), and keeps density current after
  the aerosol update.

* TEMPO's falls and phase changes use one density for the whole call, the one it starts with (the
  model's own dry mass per layer), where the ordinary column recomputes it as temperature moves.  On
  1,000 heavy-rain columns of a 3 km case one binary64 call closes each column's water to 1e-6 kg m-2
  in that density, and the ordinary closed column to 1e-3 (0.013 percent of the rain); the ordinary
  column closes to 1e-6 in its own end-of-call density.

The ordinary kernel files are not edited: the change is a set of unified diffs in
``woof/core/kernels/w30/`` applied in memory when the switch is on, each hunk at its own line
with its old text checked exactly, so a later edit to an ordinary file refuses the composition
by name instead of applying half of it.  With the switch off the sources are the ordinary
bytes and every forecast is unchanged.

Thompson 28 and 38 have no such rewrite: with the closed limiter they run by default the switch
changes no bit of their forecast, and the run says so once.

Refused under strict numerics and WRF-exact: those runs are the WRF word-for-word ports.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
from pathlib import Path

ENV = "WOOF_MICRO_W30"
_DIR = Path(__file__).with_name("kernels") / "w30"
#: ordinary file name -> its diff in kernels/w30/
#: (thompson.cu's applies on top of its closed form, woof.core.thompson_closed)
DIFF_UNITS = {
    "tempo_column.cuh": "tempo_column.cuh.diff",
    "tempo_processes.cuh": "tempo_processes.cuh.diff",
    "thompson.cu": "thompson.cu.diff",
}
#: kernels/ headers the TEMPO units include by "../" (tempo_common.cuh, tempo_runtime.py,
#: tempo_fast.py and tempo_mixed.py)
SHARED_HEADERS = ("glibc_flt32.cuh", "glibc_flt64.cuh")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def enabled() -> bool:
    """True when ``WOOF_MICRO_W30=1``; refused under strict numerics and WRF-exact."""
    raw = os.environ.get(ENV, "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    from woof.wrf_exact import ENABLED
    from woof import numerics
    if ENABLED or numerics.peek() == "strict":
        raise ValueError(f"{ENV}=1 is refused under strict numerics and WRF-exact: "
                         "those runs are the WRF word-for-word microphysics")
    return True


def apply_unified_diff(source: str, diff: str, *, label: str, directory: str = "w30",
                       switch: str = ENV) -> str:
    """``source`` with every hunk of ``diff`` applied at its own old line, old text checked."""
    lines = source.splitlines(keepends=True)
    hunks = []
    cur = None
    for line in diff.splitlines(keepends=True):
        m = _HUNK.match(line)
        if m:
            cur = (int(m.group(1)), [], [])
            hunks.append(cur)
            continue
        if cur is None or line.startswith(("--- ", "+++ ")) and not cur[1] and not cur[2]:
            continue
        tag, body = line[:1], line[1:]
        if tag == " ":
            cur[1].append(body)
            cur[2].append(body)
        elif tag == "-":
            cur[1].append(body)
        elif tag == "+":
            cur[2].append(body)
        else:
            raise ValueError(f"{label}: not a unified diff line: {line[:60]!r}")
    out = []
    pos = 0
    for n, (start, old, new) in enumerate(hunks, 1):
        at = start - 1 if old else start
        if at < pos or lines[at:at + len(old)] != old:
            raise RuntimeError(f"{switch}: hunk {n} of {label} does not match the ordinary file at "
                               f"line {start}; regenerate woof/core/kernels/{directory}/{label}.diff")
        out.extend(lines[pos:at])
        out.extend(new)
        pos = at + len(old)
    out.extend(lines[pos:])
    return "".join(out)


def patched(file_name: str, source: str) -> str:
    """The w30 form of ordinary ``file_name`` (``source`` unchanged for a file with no diff)."""
    diff_name = DIFF_UNITS.get(file_name)
    if diff_name is None:
        return source
    return apply_unified_diff(source, (_DIR / diff_name).read_text(encoding="utf-8"), label=file_name)


@contextlib.contextmanager
def tempo_headers(version: str):
    """A v3.2.5 TempoRuntime built inside this context compiles the w30 headers; yields whether.

    The runtime keeps the directory it was built from, so only its construction sits inside.  Nothing
    changes with the switch off or for TEMPO v3.0.3, which has no rewrite (said once by name).
    """
    if not enabled():
        yield False
        return
    if version != "v3.2.5":
        from woof.core.regional_speed import note_not_read
        note_not_read(ENV, f"TEMPO {version} has no wave-30 rewrite")
        yield False
        return
    from woof.core import tempo_runtime
    ordinary = tempo_runtime._KERNEL_DIRS[version]
    tempo_runtime._KERNEL_DIRS[version] = tempo_directory(ordinary)
    try:
        yield True
    finally:
        tempo_runtime._KERNEL_DIRS[version] = ordinary


def tempo_directory(directory: Path) -> Path:
    """A header directory holding directory's TEMPO headers in their w30 form.

    Written once per content under the user cache and reused, beside copies of the two parent
    headers the binary64, binary32 and mixed units include by "../" (:data:`SHARED_HEADERS`); the TEMPO runtime
    compiles with -I on it, and its source fingerprint binds the compiled cache to the
    patched bytes.
    """
    directory = Path(directory)
    shared = SHARED_HEADERS
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    for name in shared:
        digest.update(name.encode())
        digest.update((directory.parent / name).read_bytes())
    for name in sorted(DIFF_UNITS):
        digest.update((_DIR / DIFF_UNITS[name]).read_bytes())
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "woof" / "micro_w30"
    target = root / digest.hexdigest()[:16]
    if (target / directory.name).is_dir():
        return target / directory.name
    staging = root / f".{target.name}.{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    (staging / directory.name).mkdir(parents=True)
    for name in shared:
        (staging / name).write_bytes((directory.parent / name).read_bytes())
    for path in sorted(directory.iterdir()):
        if path.is_file():
            text = path.read_bytes()
            if path.name in DIFF_UNITS:
                text = patched(path.name, text.decode("utf-8")).encode("utf-8")
            (staging / directory.name / path.name).write_bytes(text)
    try:
        staging.rename(target)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if not (target / directory.name).is_dir():
            raise
    return target / directory.name
