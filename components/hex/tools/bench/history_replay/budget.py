"""The history replay bench as a regression check with a time budget (hex history speed T9).

WHAT IT PREVENTS, by name:

* **The deflate store collapse coming back.** On the 16-card 15 km L127 run (26 Nov 2026) the parallel deflate
  store filled with chunks nobody asked for and HDF5 compressed 450 to 554 of 707 chunks on one thread: five minutes
  a frame. Any precomputed chunk that HDF5 compressed itself (``chunks - hits``) or left unclaimed (``unused``)
  fails the case.
* **The writer getting slow again.** The writer span over the case's budget fails it: the 60 km stand-in on the RTX 5070 Ti host
  (writer span), and the real 15 km L127 frame on the RTX 5090 host (handover to durable, T1 default and T2 deflate-fast).

Budgets are the fold's measured numbers x 1.5, never above the plan's targets (60 s default, 30 s deflate-fast at
15 km). ``budgets.json`` beside this file holds them; until the fold writes ``measured``, the build's own
``provisional`` number is used, and with neither only the cap.

Each case runs only where its data is: the host named, the cache (and for 15 km the frame, size and SHA-256
checked) present. Anything missing is a skip with a plain reason, never a pass. The 15 km cases hold 37.8 GB of
frame map in /dev/shm for minutes, so they also need ``WOOF_HEX_BENCH_15KM=1``: a routine test run on the shared
the RTX 5090 host must not take that memory by surprise.

    python budget.py --case standin60            # one case; exit 1 on a failure, 2 on a skip
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BUDGETS = HERE / "budgets.json"
# Where each case's data and budget live is named by the host that runs it (the shipped tree names no machine and
# no home folder): unset, the case is skipped by name.
def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


FRAME15 = _env_path("WOOF_HEX_BENCH_FRAME15")
FRAME15_BYTES = 13_533_734_550
FRAME15_SHA256 = "529e1137f80ad40949aa0cbe605ab9a02372a2ada99819da5ae862b94585bf3f"
CACHE15 = _env_path("WOOF_HEX_BENCH_CACHE15")
CACHE60 = _env_path("WOOF_HEX_BENCH_CACHE60")
HOST15 = os.environ.get("WOOF_HEX_BENCH_HOST15", "").strip() or None
HOST60 = os.environ.get("WOOF_HEX_BENCH_HOST60", "").strip() or None

CASES = {
    "standin60": {"host": HOST60, "cache": CACHE60, "codec": "deflate",
                        "metric": "writer_span_seconds"},
    "real15-deflate": {"host": HOST15, "cache": CACHE15, "frame": FRAME15, "codec": "deflate",
                             "metric": "handover_to_durable_seconds", "heavy": True},
    "real15-deflate-fast": {"host": HOST15, "cache": CACHE15, "frame": FRAME15,
                                  "codec": "deflate-fast", "metric": "handover_to_durable_seconds", "heavy": True},
}


def budgets() -> dict:
    return json.loads(BUDGETS.read_text(encoding="utf-8"))


def budget_seconds(case: str, table: dict | None = None) -> float | None:
    """min(measured x 1.5, cap); the build's provisional number stands in until the fold measures."""
    row = (table or budgets())[case]
    base = row.get("measured") if row.get("measured") is not None else row.get("provisional")
    cap = row.get("cap")
    if base is None:
        return cap
    value = float(base) * float(row.get("factor", 1.5))
    return min(value, float(cap)) if cap is not None else value


def codec_built(codec: str) -> bool:
    if codec == "deflate":
        return True
    try:
        from woof.hex import history_compression
    except ImportError:
        return False
    for name in ("available_history_codecs", "history_codecs"):
        listed = getattr(history_compression, name, None)
        if callable(listed):
            return codec in tuple(listed())
    listed = getattr(history_compression, "HISTORY_CODECS", None)
    return bool(listed) and codec in listed


def skip_reason(case: str) -> str | None:
    """Why this case cannot run here, in one plain line; None when it can."""
    spec = CASES[case]
    host = socket.gethostname()
    if spec["host"] is None or spec["cache"] is None or ("frame" in spec and spec["frame"] is None):
        size = "60" if case.startswith("standin60") else "15"
        return (f"{case}: set GPUWM_HEX_BENCH_HOST{size} (the host whose budget this is) and "
                f"GPUWM_HEX_BENCH_CACHE{size}" + ("" if size == "60" else " and WOOF_HEX_BENCH_FRAME15"))
    if host != spec["host"]:
        return f"{case} runs on {spec['host']} (its data and its budget are that host's); this is {host}"
    if not (Path(spec["cache"]) / "manifest.json").is_file():
        return f"{case}: the raw-word cache {spec['cache']} is missing (tools/bench/history_replay/frame_cache.py)"
    if spec.get("heavy") and os.environ.get("WOOF_HEX_BENCH_15KM") != "1":
        return (f"{case} holds 37.8 GB of frame map for minutes on a shared host: set WOOF_HEX_BENCH_15KM=1 to run "
                "it")
    frame = spec.get("frame")
    if frame is not None:
        if not Path(frame).is_file():
            return f"{case}: the real frame {frame} is missing"
        if Path(frame).stat().st_size != FRAME15_BYTES:
            return f"{case}: {frame} is {Path(frame).stat().st_size} bytes, not {FRAME15_BYTES} (a partial copy)"
    if not codec_built(spec["codec"]):
        return f"{case}: this build has no {spec['codec']} history codec"
    return None


def run_case(case: str, *, python: str = sys.executable, work: Path | None = None, repeats: int = 1) -> dict:
    """One replay of the case through the forecast's own writer path; the bench's own row (the last repeat)."""
    spec = CASES[case]
    if spec.get("frame") is not None:
        from woof.hex.file_digest import sha256_file
        digest = sha256_file(Path(spec["frame"]))
        if digest != FRAME15_SHA256:
            raise SystemExit(f"{case}: {spec['frame']} has SHA-256 {digest[:12]}..., not {FRAME15_SHA256[:12]}...")
    owned = work is None
    work = Path(tempfile.mkdtemp(prefix=f"hexhist-budget-{case}-")) if owned else Path(work)
    results = work / "results.jsonl"
    env = dict(os.environ, WOOF_HEX_HISTORY_CODEC=spec["codec"])
    command = [python, str(HERE / "replay.py"), "--cache", str(spec["cache"]), "--ranks", "1",
               "--repeats", str(repeats), "--work", str(work), "--results", str(results)]
    if spec.get("heavy"):
        command.append("--mapped")
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"{case}: the replay exited {done.returncode}: {done.stderr[-2000:]}")
        rows = [json.loads(line) for line in results.read_text().splitlines()]
        return rows[-1]
    finally:
        if owned:
            import shutil
            shutil.rmtree(work, ignore_errors=True)


def verdict(case: str, row: dict, table: dict | None = None) -> list[str]:
    """Every failure of one bench row against its case, in plain words; empty when it passes."""
    failures = []
    deflate = row.get("deflate") or {}
    chunks, hits, unused = deflate.get("chunks"), deflate.get("hits"), deflate.get("unused")
    if not deflate.get("engaged"):
        failures.append(f"{case}: the parallel deflate was not engaged ({deflate.get('why_not') or deflate.get('fault')})")
    elif chunks is None or hits is None:
        failures.append(f"{case}: the row has no deflate counters")
    else:
        if hits < chunks:
            failures.append(f"{case}: {chunks - hits} of {chunks} chunks missed the parallel deflate (HDF5 compressed "
                            "them on one thread: the store collapse)")
        if unused:
            failures.append(f"{case}: {unused} precomputed chunks were never claimed (orphans in the deflate store)")
    check = row.get("check") or {}
    if check.get("values_identical") is False or check.get("sha256_equals_first_repeat") is False:
        failures.append(f"{case}: the written values differ from the frame's ({check})")
    metric = CASES[case]["metric"]
    seconds = row.get(metric)
    limit = budget_seconds(case, table)
    if seconds is None:
        failures.append(f"{case}: the row has no {metric}")
    elif limit is not None and float(seconds) > limit:
        failures.append(f"{case}: {metric} {seconds:.2f} s is over its budget {limit:.2f} s")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    why = skip_reason(args.case)
    if why is not None:
        print(f"SKIP {why}")
        return 2
    row = run_case(args.case, python=args.python, repeats=args.repeats)
    failures = verdict(args.case, row)
    metric = CASES[args.case]["metric"]
    print(json.dumps({"case": args.case, metric: row.get(metric), "budget_seconds": budget_seconds(args.case),
                      "deflate": {k: (row.get("deflate") or {}).get(k) for k in ("chunks", "hits", "misses", "unused")},
                      "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
