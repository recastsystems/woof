# SPDX-License-Identifier: Apache-2.0
"""Capture the SA-TKE-EDMF kernels' arguments from a real hex forecast, through the engine's launch observer.

Runs the forecast door's own ``woof hex forecast`` command in this process with
``woof.ad.observer`` attached (the engine's one launch-observer slot; nothing is patched), copies the
arguments of the first ``satmedmf_exner`` and ``satmedmf_column`` launches -- the first model step, on the
state the forecast starts from -- and stops the run there.  The forecast code is not changed: with nothing
attached the slot is empty and every launch is the plain one.

    python -m woof.hex.ad.livetape.capture --plan RUN/global-plan.json --out capture.npz
    python -m woof.hex.ad.livetape.capture --out capture.npz -- forecast --mesh ... --physics-suite=tempo_edmf

The capture holds the packed column inputs, the engine's output of that launch, the saturation table, the
pressure inputs of the Exner kernel, and a JSON ``meta`` record (launch shapes, dt, the command, the launch
tally up to the stop).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


class _Captured(BaseException):
    """Raised from the observer once both launches are copied, to end the forecast there."""


class _Grab:
    def __init__(self):
        self.counts: dict[str, int] = {}
        self.data: dict[str, np.ndarray] = {}
        self.meta: dict = {}
        self._pending = None

    def __call__(self, phase, kernel, args, kwargs):
        name = kernel.name
        kargs = tuple(args[2] if len(args) > 2 else kwargs.get("args", ()))
        if phase == "before":
            n = self.counts.get(name, 0)
            self.counts[name] = n + 1
            if name == "satmedmf_exner" and n == 0:
                self.data["exner_p"] = kargs[0].get()
                self.data["exner_pi"] = kargs[1].get()
                self.meta["exner_launch"] = {"grid": list(args[0]), "block": list(args[1])}
            if name == "satmedmf_column" and n == 0:
                nc, km, ntrac, dt = (int(kargs[0]), int(kargs[1]), int(kargs[2]), float(kargs[3]))
                self.data["column_packed"] = kargs[4].get()
                self.data["column_table"] = kargs[8].get()
                self.meta.update(nc=nc, km=km, ntrac=ntrac, dt=dt,
                                 column_launch={"grid": list(args[0]), "block": list(args[1])})
                self._pending = kargs
        elif phase == "after" and name == "satmedmf_column" and self._pending is not None:
            self.data["column_out"] = self._pending[5].get()
            self.data["column_kpbl"] = self._pending[6].get()
            self._pending = None
            raise _Captured()


def _rewrite(argv: list[str], scratch: Path) -> list[str]:
    out = list(argv)
    for flag, value in (("--out", scratch / "forecast"), ("--scratch", scratch / "scratch"), ("--hours", "1")):
        if flag in out:
            out[out.index(flag) + 1] = str(value)
    return out


#: SA-TKE-EDMF option words of the engine the live-tape kernels are NOT generated from (the kernels are of the default
#: "hr4" column source, satmedmf_column.cuh).
OTHER_SATMEDMF_WORDS = ("satmedmf_options=",)


def refuse_other_suite(argv: list[str]) -> None:
    """Refuse, before anything runs, a capture of a forecast that is not tempo_edmf with its default SA-TKE-EDMF.

    THE BREAKAGE THIS PREVENTS: the capture takes the first satmedmf_column launch of whatever forecast it is given.
    gfs_v17 (opt-in, 1 Dec 2026) runs SA-TKE-EDMF from another column source (satmedmf_column_gfsv17.cuh, compiled with
    SM_GFS_V17: dspheat on, other diffusivity floors and downdraft fraction); its launch would be checked against the
    derivative of the default source, which says nothing about the kernel that ran."""
    from ..backends import LIVETAPE_SUITE
    words = []
    for word in argv:
        words.extend(word.split("=", 1)[1:] if word.startswith("--forecast-arg=") else [word])
    for i, word in enumerate(words):
        suite = None
        if word.startswith("--physics-suite="):
            suite = word.split("=", 1)[1]
        elif word == "--physics-suite" and i + 1 < len(words):
            suite = words[i + 1]
        supported_suites = (LIVETAPE_SUITE, "gfs_v17")
        if suite is not None and suite not in supported_suites:
            raise RuntimeError(f"--physics-suite {suite}: the live tape differentiates SA-TKE-EDMF of "
                               f"{', '.join(supported_suites)} only; {suite} has no live-tape derivative")
        if any(w in word for w in OTHER_SATMEDMF_WORDS):
            if not (word.endswith("satmedmf_options=hr4") or word.endswith("satmedmf_options=gfs_v17")):
                raise RuntimeError(f"{word}: the live-tape kernels are of SA-TKE-EDMF's supported options "
                                   "(hr4, gfs_v17); another option set has no live-tape derivative")


def satmedmf_unit_for_argv(argv: list[str]) -> str:
    """Return the generated live-tape SA-TKE-EDMF unit matching ``argv`` (``satmedmf_gfsv17_tempo`` for gfs_v17,
    never ``hr4``; ``satmedmf_hr4`` for ``tempo_edmf``)."""
    words = []
    for word in argv:
        words.extend(word.split("=", 1)[1:] if word.startswith("--forecast-arg=") else [word])
    for i, word in enumerate(words):
        suite = None
        if word.startswith("--physics-suite="):
            suite = word.split("=", 1)[1]
        elif word == "--physics-suite" and i + 1 < len(words):
            suite = words[i + 1]
        if suite == "gfs_v17" or word.endswith("satmedmf_options=gfs_v17"):
            return "satmedmf_gfsv17_tempo"
    return "satmedmf_hr4"


def capture(argv: list[str], out: Path, keep_scratch: bool = False, mesh_rows: str | None = None) -> dict:
    """Run ``woof hex <argv>`` here up to the first SA-TKE-EDMF column launch and save its arguments to ``out``.

    ``mesh_rows`` is the mesh-row file a generated mesh is registered in (the global door's plan names it); it joins
    WOOF_HEX_MESH_ROWS for this run, as the global door's own forecast stage does."""
    refuse_other_suite(argv)
    from woof.ad import observer
    from woof.hex import cli
    if mesh_rows:
        os.environ["WOOF_HEX_MESH_ROWS"] = os.pathsep.join(
            filter(None, [str(mesh_rows), os.environ.get("WOOF_HEX_MESH_ROWS")]))
    scratch = Path(tempfile.mkdtemp(prefix="livetape-capture-"))
    run_argv = _rewrite(argv, scratch)
    grab = _Grab()
    grab.meta["unit"] = satmedmf_unit_for_argv(argv)
    stopped = False
    try:
        with observer.observing(grab):
            try:
                cli.main(run_argv)
            except _Captured:
                stopped = True
            except SystemExit:
                pass
    finally:
        if not keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    if not stopped or "column_packed" not in grab.data:
        seen = ", ".join(f"{k} x{v}" for k, v in sorted(grab.counts.items())[:40])
        raise RuntimeError("the forecast ended before a satmedmf_column launch was seen through the launch observer "
                           f"(is the suite tempo_edmf?); launches seen: {seen or 'none'}")
    meta = dict(grab.meta, command=["woof hex", *run_argv], launches_before_stop=grab.counts)
    try:
        import woof, woof.hex
        meta.update(woof=woof.__version__, gpuwm_hex=getattr(hexcore, "__version__", None))
    except Exception:
        pass
    np.savez(out, meta=np.array(json.dumps(meta)), **grab.data)
    return meta


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--"); argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="python -m woof.hex.ad.livetape.capture")
    ap.add_argument("--plan", type=Path, default=None, help="a global-plan.json whose forecast command is run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-scratch", action="store_true")
    a = ap.parse_args(argv)
    rows = None
    if a.plan is not None:
        plan = json.loads(a.plan.read_text(encoding="utf-8"))
        rest = [str(x) for x in plan["commands"]["forecast"]]
        rows = (plan.get("paths") or {}).get("mesh_rows")
    if not rest:
        ap.error("give --plan or a forecast command after --")
    meta = capture(rest, a.out, keep_scratch=a.keep_scratch, mesh_rows=rows)
    print(f"captured satmedmf_column: {meta['nc']} columns x {meta['km']} levels, {meta['ntrac']} tracers, dt {meta['dt']} s "
          f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
